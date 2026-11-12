import time
from typing import Type

import grpc
from grpc import RpcError

from elements.utils.logger import Logger

# Status codes a well-behaved server uses to say "I heard you, the channel is
# fine, but I'm declining this specific request" -- most commonly
# FAILED_PRECONDITION, e.g. "no active dataset yet". None of these indicate a
# connectivity problem, so reconnecting in response to one is both wasted
# work and produces a misleading "Connected to gRPC server successfully" log
# line for something that was never actually disconnected.
_NON_CONNECTIVITY_STATUS_CODES = frozenset(
    {
        grpc.StatusCode.FAILED_PRECONDITION,
        grpc.StatusCode.NOT_FOUND,
        grpc.StatusCode.INVALID_ARGUMENT,
        grpc.StatusCode.OUT_OF_RANGE,
        grpc.StatusCode.ALREADY_EXISTS,
        grpc.StatusCode.PERMISSION_DENIED,
        grpc.StatusCode.UNAUTHENTICATED,
        grpc.StatusCode.UNIMPLEMENTED,
    }
)


class ClientBase:
    """
    Base class for gRPC clients used by simulator components.

    The class owns common connection and retry logic. Subclasses provide the
    target address and gRPC stub class, then use `self.stub` to make component-
    specific requests.
    """
    def __init__(
        self,
        ip_address: str,
        stub_class: Type,
        max_retries: int = 50,
        retry_delay: int = 1,
    ) -> None:
        """
        Initialize the gRPC client and connect to the target server.

        :param ip_address: Server address, for example `"127.0.0.1:50051"`.
        :param stub_class: Generated gRPC stub class used for this service.
        :param max_retries: Maximum number of connection attempts.
        :param retry_delay: Delay between failed connection attempts in seconds.
        """
        self.ip_address = ip_address
        self.stub_class = stub_class
        self.max_retries = max_retries
        self.retry_delay = retry_delay

        self.channel = None
        self.stub = None
        self.logger = Logger.setup_logger()

        self._last_connect_attempt: float | None = None
        # Minimum time between reconnect *attempts* once a channel already
        # exists (see the docstring below) -- deliberately not configurable
        # via __init__ like max_retries/retry_delay, since this isn't about
        # how persistently to keep trying to reach the server; it's a sanity
        # cap on churn once already connected.
        self._min_reconnect_interval_seconds = 1.0

        # Messages already logged for a FAILED_PRECONDITION (see `_log_rpc_error`).
        self._logged_precondition_messages: set[str] = set()

        self._connect_to_server()

    def _log_rpc_error(self, message: str, error: RpcError) -> None:
        """
        Log a failed call as a warning, except for FAILED_PRECONDITION (e.g. "no
        active dataset yet"), which is expected while idle and is polled many
        times per second -- that is logged once per message instead of flooding the log.
        """
        try:
            code = error.code()
        except Exception:
            code = None

        if code == grpc.StatusCode.FAILED_PRECONDITION:
            if message not in self._logged_precondition_messages:
                self._logged_precondition_messages.add(message)
                self.logger.info(f"{message}: {error.details()} (further occurrences are not logged)")
            return

        self.logger.warning(f"{message}: {error}")

    def _connect_to_server(self, error: RpcError | None = None) -> None:
        """
        Connect to the gRPC server, or do nothing if the error that triggered
        this call isn't actually a connectivity problem, or the channel was
        reconnected too recently to bother trying again already.

        A new insecure gRPC channel is created with large send/receive message
        limits for high-resolution image payloads. The method blocks until the
        channel becomes ready or the configured retry limit is reached.

        :param error: The `RpcError` that triggered this call, if any.
        :raises ConnectionError: If the server cannot be reached after all retries.
        :return: None.
        """
        if error is not None:
            try:
                if error.code() in _NON_CONNECTIVITY_STATUS_CODES:
                    return
            except Exception:
                pass

        if self.channel is not None and self._last_connect_attempt is not None:
            elapsed = time.monotonic() - self._last_connect_attempt
            if elapsed < self._min_reconnect_interval_seconds:
                return

        self._last_connect_attempt = time.monotonic()

        attempts = 0

        while attempts < self.max_retries:
            try:
                self.channel = grpc.insecure_channel(
                    self.ip_address,
                    options=[
                        ("grpc.initial_reconnect_backoff_ms", 1000),
                        ("grpc.max_reconnect_backoff_ms", 1000),
                        ("grpc.min_reconnect_backoff_ms", 1000),
                        ("grpc.max_send_message_length", 1024 * 1024 * 1024),
                        ("grpc.max_receive_message_length", 1024 * 1024 * 1024),
                    ],
                )

                self.stub = self.stub_class(self.channel)

                grpc.channel_ready_future(self.channel).result(timeout=5)

                self.logger.info(f"Connected to gRPC server successfully: {self.ip_address}", )
                return

            except Exception as e:
                attempts += 1

                self.logger.warning(f"Connection attempt {attempts} failed for "
                                    f"{self.ip_address}: {e}", )

                if attempts < self.max_retries:
                    self.logger.info(f"Retrying in {self.retry_delay} seconds...", )
                    time.sleep(self.retry_delay)
                else:
                    raise ConnectionError(f"Failed to connect to gRPC server at "
                                          f"{self.ip_address} after {self.max_retries} attempts "
                                          f"({self.max_retries * self.retry_delay}s total). "
                                          f"That server is either not running or failed during "
                                          f"its own startup -- check its log file.", )

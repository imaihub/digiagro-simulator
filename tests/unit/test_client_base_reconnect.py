"""
Unit tests for `elements.client_base.ClientBase._connect_to_server`'s
reconnect-avoidance logic.

Regression coverage for two bugs fixed in the same session:

1. Every request wrapper across the codebase catches `RpcError` broadly and
   calls `_connect_to_server()`, including for well-formed application-level
   errors (most commonly `FAILED_PRECONDITION`, e.g. "no active dataset
   yet") that have nothing to do with connectivity. Reconnecting for one of
   those is wasted work and produces a misleading "Connected to gRPC server
   successfully" log line for a channel that was never actually down. Fixed
   by having `_connect_to_server` inspect the passed-through error's status
   code and skip reconnecting entirely for a set of "non-connectivity"
   codes.
2. Without any throttling, a caller polling in a tight loop against a
   genuinely unreachable server would rebuild the entire gRPC channel from
   scratch on every single failed call -- expensive enough to starve the
   rest of the process. Fixed with a time-based throttle: reconnect at most
   once per `_min_reconnect_interval_seconds`.

These tests construct a bare `ClientBase` instance without running its real
`__init__` (which would try to open a real gRPC connection), so they can
exercise `_connect_to_server` in isolation.
"""

from unittest.mock import MagicMock

import grpc
import pytest

from elements.client_base import ClientBase, _NON_CONNECTIVITY_STATUS_CODES

pytestmark = pytest.mark.unit


def make_bare_client(min_reconnect_interval: float = 1.0) -> ClientBase:
    """
    Construct a `ClientBase` instance without invoking the real `__init__`
    (which would try to open a real gRPC connection to `ip_address`).

    :param min_reconnect_interval: Value to use for `_min_reconnect_interval_seconds`.
    :return: A `ClientBase` instance with a pre-existing fake channel, ready
        to exercise `_connect_to_server` directly.
    """
    client = object.__new__(ClientBase)
    client.ip_address = "127.0.0.1:1"  # Deliberately unreachable if ever dialed for real.
    client.stub_class = MagicMock()
    client.max_retries = 1
    client.retry_delay = 0
    client.channel = MagicMock(name="fake_channel")
    client.stub = MagicMock(name="fake_stub")
    client.logger = MagicMock()
    client._last_connect_attempt = None
    client._min_reconnect_interval_seconds = min_reconnect_interval
    return client


def make_rpc_error(code: grpc.StatusCode) -> grpc.RpcError:
    """
    Build a minimal object satisfying the small part of the `RpcError`
    interface this code uses.

    Not `MagicMock(spec=grpc.RpcError)`: `RpcError` itself is just a thin
    marker base class (real errors like `_InactiveRpcError` mix in `.code()`
    from `grpc.Call` separately), so a spec built from it doesn't include
    `code` and every access below would raise `AttributeError`.
    """
    error = MagicMock()
    error.code.return_value = code
    return error


class TestNonConnectivityStatusCodes:
    def test_failed_precondition_is_a_non_connectivity_code(self):
        # The specific status DatasetProvider/Controller/etc. return for "no
        # active dataset yet" -- the case this whole fix exists for.
        assert grpc.StatusCode.FAILED_PRECONDITION in _NON_CONNECTIVITY_STATUS_CODES

    def test_unavailable_is_not_a_non_connectivity_code(self):
        # A real connectivity problem must still trigger a reconnect.
        assert grpc.StatusCode.UNAVAILABLE not in _NON_CONNECTIVITY_STATUS_CODES

    def test_deadline_exceeded_is_not_a_non_connectivity_code(self):
        assert grpc.StatusCode.DEADLINE_EXCEEDED not in _NON_CONNECTIVITY_STATUS_CODES


class TestConnectToServerSkipsNonConnectivityErrors:
    def test_failed_precondition_does_not_reconnect(self):
        client = make_bare_client()
        error = make_rpc_error(grpc.StatusCode.FAILED_PRECONDITION)

        client._connect_to_server(error)

        assert client._last_connect_attempt is None
        client.logger.info.assert_not_called()

    def test_error_with_unreadable_code_falls_through_to_normal_handling(self, monkeypatch):
        # If `.code()` itself raises, that's not something to trust as "safe
        # to ignore" -- fall back to the normal (throttled) reconnect path
        # rather than silently swallowing an error we couldn't classify.
        client = make_bare_client()
        error = MagicMock()
        error.code.side_effect = RuntimeError("no code available")

        monkeypatch.setattr(grpc, "insecure_channel", lambda *_a, **_k: MagicMock(name="new_fake_channel"))
        monkeypatch.setattr(grpc, "channel_ready_future", lambda *_a, **_k: MagicMock(result=lambda timeout: None))

        client._connect_to_server(error)

        # Falling through means the throttle path runs, which sets this.
        assert client._last_connect_attempt is not None


class TestConnectToServerThrottlesRealReconnectAttempts:
    def test_reconnecting_twice_quickly_only_dials_once(self, monkeypatch):
        client = make_bare_client(min_reconnect_interval=60.0)
        error = make_rpc_error(grpc.StatusCode.UNAVAILABLE)

        dial_count = 0

        def fake_insecure_channel(*_args, **_kwargs):
            nonlocal dial_count
            dial_count += 1
            return MagicMock(name="new_fake_channel")

        monkeypatch.setattr(grpc, "insecure_channel", fake_insecure_channel)
        monkeypatch.setattr(grpc, "channel_ready_future", lambda *_a, **_k: MagicMock(result=lambda timeout: None))

        client._connect_to_server(error)
        client._connect_to_server(error)

        assert dial_count == 1

    def test_first_ever_connect_is_not_throttled(self, monkeypatch):
        # __init__'s first call has no existing channel yet, so it must
        # never be skipped regardless of timing.
        client = make_bare_client()
        client.channel = None

        dial_count = 0

        def fake_insecure_channel(*_args, **_kwargs):
            nonlocal dial_count
            dial_count += 1
            return MagicMock(name="new_fake_channel")

        monkeypatch.setattr(grpc, "insecure_channel", fake_insecure_channel)
        monkeypatch.setattr(grpc, "channel_ready_future", lambda *_a, **_k: MagicMock(result=lambda timeout: None))

        client._connect_to_server()

        assert dial_count == 1

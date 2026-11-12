import argparse
import os
import sys
from concurrent import futures

import grpc

sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from analyzer.interfaces.servicer import AnalyzerServerServicer
from analyzer.proto import analyzer_pb2_grpc
from elements.ports import PortConfig
from elements.utils.logger import Logger

logger = Logger.setup_logger()


def serve(args: argparse.Namespace) -> None:
    """
    Start the Analyzer gRPC server.

    The server exposes the Analyzer service, which can perform segmentation or
    object detection depending on the selected model configuration. The selected
    model key must exist in the analyzer `config.yaml`.

    Large send and receive limits are configured to support high-resolution
    image payloads.

    :param args: Parsed command-line arguments.
    :return: None. This function blocks until the server is terminated.
    """
    server = grpc.server(
        futures.ThreadPoolExecutor(max_workers=1),
        options=[
            ("grpc.max_send_message_length", 1024 * 1024 * 1024),
            ("grpc.max_receive_message_length", 1024 * 1024 * 1024),
        ],
    )

    try:
        servicer = AnalyzerServerServicer(model_key=args.model)
    except Exception:
        # Reaching here means config.yaml itself is unreadable/invalid --
        # AnalyzerServerServicer tolerates "no models configured" on its own.
        logger.critical(
            "Analyzer failed to start: could not read/parse "
            "analyzer/config/config.yaml. Underlying error follows:",
            exc_info=True,
        )
        sys.exit(1)

    analyzer_pb2_grpc.add_AnalyzerServerServicer_to_server(
        servicer,
        server,
    )

    server.add_insecure_port(f"[::]:{PortConfig.PORT_ANALYZER}")

    logger.info(
        f"Analyzer gRPC server started on port {PortConfig.PORT_ANALYZER} "
        f"with model '{servicer.config_loader.model_key if servicer.handler else 'none'}'"
    )

    server.start()
    server.wait_for_termination()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Run the Analyzer gRPC server for segmentation or object detection.",
    )

    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Model to start with, a key from analyzer/config/config.yaml. Default: "
             "ALVQ-Plants-CUDA when the GPU works, otherwise the first model that can run.",
    )

    args = parser.parse_args()
    serve(args)
import grpc
import logging
from concurrent.futures import ThreadPoolExecutor

from servicer import ParameterServerServicer
from generated import parameter_server_pb2_grpc as ps_pb2_grpc

logger = logging.getLogger(__name__)

class ServerNode:
    def __init__(
            self,
            host: str,
            port: int,
            node_id: int,
            width : int,
            learning_rate: float = 0.01,
            key_range: range | None = None,
            thread_workers: int = 16,
            grpc_workers: int = 10,
        ):
        self.node_id = node_id # TODO: This could be assigned from the coordinator later on
        self.servicer = ParameterServerServicer(
            node_id,
            width=width,
            learning_rate=learning_rate,
            key_range=key_range,
            max_workers=thread_workers
        ) # TODO: Review extra parameters when having a coordinator
        self.server = grpc.server(ThreadPoolExecutor(max_workers=grpc_workers))
        ps_pb2_grpc.add_ParameterServerServiceServicer_to_server(self.servicer, self.server)

        bound_port = self.server.add_insecure_port(f"{host}:{port}")
        actual_port = bound_port if port == 0 and bound_port > 0 else port
        self.address = f"{host}:{actual_port}"

        # logging.basicConfig(format="%(asctime)s %(name)-12s %(levelname)-8s %(message)s", level=logging.DEBUG)

    def start(self):
        self.server.start()
        logger.info("ServerNode #%s listening on %s", self.node_id, self.address)

    def register_update_rule(self, rule_fn):
        self.servicer._set_update_rule(rule_fn)

    def stop(self, grace: float = 0):
        self.server.stop(grace)
        self.servicer.executor.shutdown(wait=True)

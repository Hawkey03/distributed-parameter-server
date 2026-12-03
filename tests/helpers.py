import unittest

from worker import WorkerNode
from server import ServerNode


class NodeTestCase(unittest.TestCase):
    learning_rate: float = 1.0
    worker_id: int = 100
    server_id: int = 1

    def setUp(self):
        super().setUp()
        self.server_node = ServerNode(
            host="127.0.0.1",
            port=0,
            node_id=self.server_id,
            width=1,
            learning_rate=self.learning_rate,
            key_range=range(0, 100),
            thread_workers=16,
            grpc_workers=10,
        )
        self.server_node.start()
        self.worker_node = WorkerNode(self.server_node.address, worker_id=self.worker_id)

    def tearDown(self):
        self.worker_node.close()
        self.server_node.stop(grace=0)
        super().tearDown()

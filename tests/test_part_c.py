"""Two servers each own a key range. The client splits one pull and one push."""

from typing import Any


from concurrent.futures import ThreadPoolExecutor

import grpc
import pytest

import parameter_server_pb2 as ps_pb2
import parameter_server_pb2_grpc as pb2_grpc
from cluster import Cluster
from parameter_server.client import ParameterServerClient
from parameter_server.manager import Manager
from parameter_server.server import ParameterServer


def test_client_splits_a_push_across_two_ranges():
    manager = Manager(num_keys=4, servers=2)
    manager_server = grpc.server(ThreadPoolExecutor(max_workers=2))
    pb2_grpc.add_ManagerServicer_to_server(manager, manager_server)
    manager_port = manager_server.add_insecure_port("127.0.0.1:0")
    manager_server.start()
    servers = []
    client = None
    try:
        for server_id in range(2):
            servicer = ParameterServer(learning_rate=0.1, width=1)
            server = grpc.server(ThreadPoolExecutor(max_workers=2))
            pb2_grpc.add_ParameterServerServicer_to_server(servicer, server)
            port = server.add_insecure_port("127.0.0.1:0")
            address = f"127.0.0.1:{port}"
            response = manager._register(ps_pb2.RegisterRequest(server_id=server_id, address=address))
            servicer.adopt(response.begin, response.end)
            server.start()
            servers.append((servicer, server))

        client = ParameterServerClient(manager=f"127.0.0.1:{manager_port}", worker_id=3)
        client.push([1.0, 2.0, 3.0, 4.0], keys=[0, 1, 2, 3], width=1).wait()
        weights, width = client.pull(begin=0, end=4).wait()
        assert width == 1
        assert weights == pytest.approx([-0.1, -0.2, -0.3, -0.4])
        assert list[Any](servers[0][0].weights) == [0, 1]
        assert list(servers[1][0].weights) == [2, 3]
        # A push of the whole owned range does not split the clock.
        assert servers[0][0].clock_count() == 1
        assert servers[1][0].clock_count() == 1

        client.push([1.0], keys=[0], width=1).wait()
        assert servers[0][0].clock_count() == 2
    finally:
        if client is not None:
            client.close()
        for _servicer, server in servers:
            server.stop(0)
        manager_server.stop(0)


def test_cluster_routes_to_both_servers():
    cluster = Cluster(learning_rate=0.01, width=1, num_keys=4)
    client = None
    try:
        cluster.start(2)
        client = ParameterServerClient(manager=cluster.manager_address(), worker_id=1)
        client.push([1.0, 1.0, 1.0, 1.0], keys=[0, 1, 2, 3], width=1).wait()
        weights, width = client.pull(begin=0, end=4).wait()
        assert width == 1
        assert weights == pytest.approx([-0.01, -0.01, -0.01, -0.01])
        owners = {server_id for (_range, server_id) in cluster.ownership_map()}
        assert owners == {0, 1}
    finally:
        if client is not None:
            client.close()
        cluster.stop()

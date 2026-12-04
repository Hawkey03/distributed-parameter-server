"""Observer distance, metrics files, and cluster kill/delay/drop."""

import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import grpc
import pytest

import parameter_server_pb2_grpc as pb2_grpc
from cluster import Cluster
from driver import make_workload, run
from metrics import euclidean
from parameter_server.client import ParameterServerClient
from parameter_server.server import ParameterServer
from worker import Worker


@pytest.fixture
def running_server():
    servicer = ParameterServer(learning_rate=0.05, width=1)
    server = grpc.server(ThreadPoolExecutor(max_workers=4))
    pb2_grpc.add_ParameterServerServicer_to_server(servicer, server)
    port = server.add_insecure_port("127.0.0.1:0")
    server.start()
    yield servicer, f"127.0.0.1:{port}"
    server.stop(0)


def test_synced_rounds_match_the_convergence_formula(running_server, tmp_path):
    _servicer, target = running_server
    cfg = {
        "seed": 1,
        "sync_rounds": True,
        "model": {
            "num_keys": 4,
            "value_width": 1,
            "learning_rate": 0.05,
            "target": {"mean": 0.0, "std": 1.0},
        },
        "workers": {
            "count": 2,
            "iterations": 3,
            "compute_ms": {"median": 0.01, "sigma": 1e-6},
        },
        "access": {"mode": "dense", "range_size": 4},
        "gradient": {"type": "target_diff", "noise_std": 0.0},
    }
    barrier = threading.Barrier(2)
    workers = []
    for worker_id in range(2):
        workload = make_workload(cfg, worker_id)
        workers.append(
            Worker(
                worker_id,
                target=target,
                iterations=3,
                width=1,
                workload=workload,
                barrier=barrier,
                sync_rounds=True,
            )
        )
    threads = [threading.Thread(target=worker.run) for worker in workers]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    for worker in workers:
        assert not any("Iteration" in line and "Error" in line for line in worker.log), worker.log

    reference = make_workload(cfg, 0)
    distance = euclidean(_pull(target), reference.hidden_target())
    from driver import _oracle_expected

    expected = _oracle_expected(cfg, reference.hidden_target())
    assert expected is not None
    assert distance == pytest.approx(expected, rel=1e-6, abs=1e-8)


def _pull(target):
    client = ParameterServerClient(target=target, worker_id=99)
    try:
        weights, _width = client.pull(begin=0, end=4).wait()
        return list(weights)
    finally:
        client.close()


def test_driver_writes_metrics(tmp_path):
    cfg = {
        "seed": 3,
        "sync_rounds": True,
        "rpc_timeout_s": 5,
        "cluster": {"servers": 1},
        "model": {
            "num_keys": 4,
            "value_width": 1,
            "learning_rate": 0.05,
            "target": {"mean": 0.0, "std": 1.0},
        },
        "workers": {
            "count": 2,
            "iterations": 2,
            "compute_ms": {"median": 0.01, "sigma": 1e-6},
        },
        "access": {"mode": "dense", "range_size": 4},
        "gradient": {"type": "target_diff", "noise_std": 0.0},
        "scenario": [{"at": {"iteration": 1}, "action": "delay_link", "a": 0, "b": 0, "ms": 0, "jitter_ms": 0}],
        "output": {"dir": str(tmp_path), "observer_every": 0},
    }
    summary = run(cfg)
    for name in ("ops.csv", "iterations.csv", "convergence.csv", "events.csv", "summary.json"):
        assert (tmp_path / name).exists()
    ops = (tmp_path / "ops.csv").read_text().splitlines()
    assert ops[0].split(",")[:4] == ["ts_ns", "worker", "iteration", "op"]
    assert "push" in (tmp_path / "ops.csv").read_text()
    saved = json.loads((tmp_path / "summary.json").read_text())
    assert saved["oracle_abs_error"] == pytest.approx(0.0, abs=1e-6)
    assert summary["final_distance"] == pytest.approx(saved["oracle_expected"], rel=1e-6)


def test_cluster_delay_drop_and_kill():
    cluster = Cluster(learning_rate=0.01, width=1, num_keys=4)
    try:
        cluster.start(1)
        client = ParameterServerClient(target=cluster.address(0), worker_id=1)
        cluster.link(0, 0, delay_ms=200, jitter_ms=0, drop_p=0.0)
        started = time.perf_counter()
        weights, width = client.pull(keys=[0]).wait(timeout=3)
        assert width == 1 and weights == [0.0]
        assert time.perf_counter() - started >= 0.15

        cluster.link(0, 0, drop_p=1.0)
        with pytest.raises((grpc.RpcError, TimeoutError)):
            client.pull(keys=[0]).wait(timeout=2)

        cluster.link(0, 0, drop_p=0.0, delay_ms=0)
        node_id = cluster.add_server()
        assert node_id == 1
        assert len(cluster.ownership_map()) == 2

        cluster.kill(0)
        with pytest.raises((grpc.RpcError, TimeoutError)):
            client.pull(keys=[0]).wait(timeout=2)
        client.close()
    finally:
        cluster.stop()

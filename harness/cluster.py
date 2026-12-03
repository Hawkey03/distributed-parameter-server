"""Local server processes and a TCP proxy in front of each one.

Workers connect to the proxy in front of whichever server owns the key.
delay_link and drop_link change that proxy. add_server asks the manager
for a range. kill is SIGKILL of the server process.
"""

from __future__ import annotations

import os
import random
import signal
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

import grpc

_SRC = Path(__file__).resolve().parents[1] / "src"
_GENERATED = _SRC / "generated"
for _path in (_SRC, _GENERATED):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

import parameter_server_pb2 as ps_pb2
import parameter_server_pb2_grpc as ps_pb2_grpc


def _free_port() -> int:
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()
    return port


def _wait_until_open(port: int, timeout: float = 5.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            conn = socket.create_connection(("127.0.0.1", port), 0.2)
        except OSError:
            time.sleep(0.05)
            continue
        conn.close()
        return
    raise TimeoutError(f"port {port} did not accept a connection")


class _Proxy:
    def __init__(self, backend_port: int):
        self.backend_port = backend_port
        self.delay_s = 0.0
        self.jitter_s = 0.0
        self.drop_p = 0.0
        self._lock = threading.Lock()
        self._stop = False
        self._sock = socket.socket()
        self._sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._sock.bind(("127.0.0.1", 0))
        self._sock.listen(64)
        self.port = self._sock.getsockname()[1]
        self._thread = threading.Thread(target=self._accept, daemon=True)
        self._thread.start()

    def address(self) -> str:
        return f"127.0.0.1:{self.port}"

    def set_link(self, delay_ms: float | None = None, jitter_ms: float | None = None, drop_p: float | None = None):
        with self._lock:
            if delay_ms is not None:
                self.delay_s = max(0.0, delay_ms) / 1000.0
            if jitter_ms is not None:
                self.jitter_s = max(0.0, jitter_ms) / 1000.0
            if drop_p is not None:
                self.drop_p = min(1.0, max(0.0, drop_p))

    def _dropped(self) -> bool:
        with self._lock:
            drop_p = self.drop_p
        return drop_p > 0.0 and random.random() < drop_p

    def snapshot(self) -> tuple[float, float, float]:
        with self._lock:
            return self.delay_s, self.jitter_s, self.drop_p

    def restore(self, values: tuple[float, float, float]):
        delay_s, jitter_s, drop_p = values
        with self._lock:
            self.delay_s = delay_s
            self.jitter_s = jitter_s
            self.drop_p = drop_p

    def stop(self):
        self._stop = True
        try:
            self._sock.close()
        except OSError:
            pass

    def _accept(self):
        while not self._stop:
            try:
                self._sock.settimeout(0.2)
                client, _addr = self._sock.accept()
            except OSError:
                continue
            threading.Thread(target=self._handle, args=(client,), daemon=True).start()

    def _handle(self, client: socket.socket):
        with self._lock:
            delay_s, jitter_s, drop_p = self.delay_s, self.jitter_s, self.drop_p
        try:
            if drop_p > 0.0 and random.random() < drop_p:
                return
            extra = random.uniform(-jitter_s, jitter_s) if jitter_s else 0.0
            time.sleep(max(0.0, delay_s + extra))
            remote = socket.create_connection(("127.0.0.1", self.backend_port), 2.0)
        except OSError:
            client.close()
            return
        def pump(src, dst, check_drop: bool):
            try:
                while True:
                    data = src.recv(65536)
                    if not data:
                        break
                    # Drop is checked on bytes already in flight so an existing
                    # gRPC connection sees the new probability, not only new ones.
                    if check_drop and self._dropped():
                        break
                    dst.sendall(data)
            except OSError:
                pass
            try:
                dst.shutdown(socket.SHUT_WR)
            except OSError:
                pass
        left = threading.Thread(target=pump, args=(client, remote, True), daemon=True)
        right = threading.Thread(target=pump, args=(remote, client, False), daemon=True)
        left.start()
        right.start()
        left.join()
        right.join()
        client.close()
        remote.close()


def _popen(module: str, env: dict) -> subprocess.Popen:
    return subprocess.Popen(
        [sys.executable, "-m", module],
        cwd=str(_SRC),
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )


def _base_env() -> dict:
    env = os.environ.copy()
    env["PYTHONPATH"] = str(_SRC) + os.pathsep + env.get("PYTHONPATH", "")
    return env


class ManagerNode:
    def __init__(self, num_keys: int, servers: int):
        self.port = _free_port()
        env = _base_env()
        env["PS_PORT"] = str(self.port)
        env["PS_NUM_KEYS"] = str(num_keys)
        env["PS_SERVERS"] = str(servers)
        self.process = _popen("parameter_server.manager", env)
        try:
            _wait_until_open(self.port)
        except TimeoutError:
            err = self.process.stderr.read().decode() if self.process.stderr else ""
            self.process.kill()
            raise TimeoutError(err or "manager did not start") from None

    def address(self) -> str:
        return f"127.0.0.1:{self.port}"

    def stop(self):
        if self.process.poll() is None:
            self.process.send_signal(signal.SIGKILL)
            self.process.wait(timeout=2)


class ServerNode:
    def __init__(self, node_id: int, learning_rate: float, width: int, manager: str):
        self.node_id = node_id
        self.port = _free_port()
        self.proxy = _Proxy(self.port)
        env = _base_env()
        env["PS_PORT"] = str(self.port)
        env["PS_LEARNING_RATE"] = str(learning_rate)
        env["PS_WIDTH"] = str(width)
        env["PS_MANAGER"] = manager
        env["PS_SERVER_ID"] = str(node_id)
        env["PS_ADVERTISE"] = self.proxy.address()
        self.process = _popen("parameter_server.server", env)
        try:
            _wait_until_open(self.port)
        except TimeoutError:
            err = self.process.stderr.read().decode() if self.process.stderr else ""
            self.process.kill()
            raise TimeoutError(err or f"server {node_id} did not start") from None

    def address(self) -> str:
        return self.proxy.address()

    def kill(self):
        if self.process.poll() is None:
            self.process.send_signal(signal.SIGKILL)
            self.process.wait(timeout=2)
        self.proxy.stop()

    def remove(self):
        if self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait(timeout=2)
        self.proxy.stop()


class Cluster:
    def __init__(self, learning_rate: float = 0.01, width: int = 1, num_keys: int = 1):
        self.learning_rate = learning_rate
        self.width = width
        self.num_keys = num_keys
        self.nodes: dict[int, ServerNode] = {}
        self._next_id = 0
        self.manager: ManagerNode | None = None

    def start(self, servers: int = 1) -> Cluster:
        self.manager = ManagerNode(self.num_keys, servers)
        for _ in range(servers):
            self.add_server()
        return self

    def add_server(self) -> int:
        if self.manager is None:
            raise RuntimeError("start the cluster before adding a server")
        node_id = self._next_id
        self._next_id += 1
        self.nodes[node_id] = ServerNode(node_id, self.learning_rate, self.width, self.manager.address())
        self._wait_for_map(len(self.nodes))
        return node_id

    def manager_address(self) -> str:
        if self.manager is None:
            raise RuntimeError("cluster has no manager")
        return self.manager.address()

    def address(self, node_id: int = 0) -> str:
        return self.nodes[node_id].address()

    def _wait_for_map(self, expected: int):
        channel = grpc.insecure_channel(self.manager_address())
        try:
            stub = ps_pb2_grpc.ManagerStub(channel)
            deadline = time.monotonic() + 5
            while time.monotonic() < deadline:
                response = stub.GetMap(ps_pb2.GetMapRequest())
                if len(response.ranges) >= expected:
                    return
                time.sleep(0.05)
        finally:
            channel.close()
        raise TimeoutError("ownership map was not published")

    def kill(self, node_id: int):
        node = self.nodes.get(node_id)
        if node is None:
            raise KeyError(node_id)
        node.kill()

    def remove_server(self, node_id: int):
        node = self.nodes.get(node_id)
        if node is None:
            raise KeyError(node_id)
        node.remove()

    def link(self, a: int, b: int, delay_ms: float = 0.0, jitter_ms: float = 0.0, drop_p: float | None = None):
        touched = False
        for node_id in (a, b):
            node = self.nodes.get(node_id)
            if node is None:
                continue
            node.proxy.set_link(delay_ms=delay_ms, jitter_ms=jitter_ms, drop_p=drop_p)
            touched = True
        if not touched:
            raise KeyError((a, b))

    def partition(self, duration_s: float):
        saved = {node_id: node.proxy.snapshot() for node_id, node in self.nodes.items()}
        for node in self.nodes.values():
            node.proxy.set_link(drop_p=1.0)
        time.sleep(max(0.0, duration_s))
        for node_id, values in saved.items():
            node = self.nodes.get(node_id)
            if node is not None:
                node.proxy.restore(values)

    def ownership_map(self) -> list[tuple]:
        """Ranges the manager has published, as (begin, end, server_id)."""
        channel = grpc.insecure_channel(self.manager_address())
        try:
            response = ps_pb2_grpc.ManagerStub(channel).GetMap(ps_pb2.GetMapRequest())
        finally:
            channel.close()
        return [((item.begin, item.end), item.server_id) for item in response.ranges]

    def stop(self):
        for node in list(self.nodes.values()):
            if node.process.poll() is None:
                node.kill()
            else:
                node.proxy.stop()
        if self.manager is not None:
            self.manager.stop()

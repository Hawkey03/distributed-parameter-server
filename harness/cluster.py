"""In-process servers. A TCP proxy in front of each one applies delay and drop."""

from __future__ import annotations

import random
import socket
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import grpc

import parameter_server_pb2 as ps_pb2
import parameter_server_pb2_grpc as ps_pb2_grpc
from parameter_server.manager import Manager
from parameter_server.server import ParameterServer


def _listen(servicer, add):
    server = grpc.server(ThreadPoolExecutor(max_workers=8))
    add(servicer, server)
    port = server.add_insecure_port("127.0.0.1:0")
    server.start()
    return server, port


class _Proxy:
    """Sleeps on a new connection and closes an existing one with probability drop_p."""

    def __init__(self, backend_port: int):
        self.backend_port = backend_port
        self.delay_s = self.jitter_s = self.drop_p = 0.0
        self._lock = threading.Lock()
        self._stop = False
        sock = socket.socket()
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind(("127.0.0.1", 0))
        sock.listen(64)
        self._sock = sock
        self.port = sock.getsockname()[1]
        threading.Thread(target=self._accept, daemon=True).start()

    def address(self) -> str:
        return f"127.0.0.1:{self.port}"

    def set_link(self, delay_ms=None, jitter_ms=None, drop_p=None):
        with self._lock:
            if delay_ms is not None:
                self.delay_s = max(0.0, delay_ms) / 1000
            if jitter_ms is not None:
                self.jitter_s = max(0.0, jitter_ms) / 1000
            if drop_p is not None:
                self.drop_p = min(1.0, max(0.0, drop_p))

    def snapshot(self):
        with self._lock:
            return self.delay_s, self.jitter_s, self.drop_p

    def restore(self, values):
        with self._lock:
            self.delay_s, self.jitter_s, self.drop_p = values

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

    def _handle(self, client):
        delay_s, jitter_s, drop_p = self.snapshot()
        remote = None
        try:
            if not (drop_p and random.random() < drop_p):
                extra = random.uniform(-jitter_s, jitter_s) if jitter_s else 0.0
                time.sleep(max(0.0, delay_s + extra))
                remote = socket.create_connection(("127.0.0.1", self.backend_port), 2)
                pair = (
                    threading.Thread(target=self._pump, args=(client, remote, True), daemon=True),
                    threading.Thread(target=self._pump, args=(remote, client, False), daemon=True),
                )
                for thread in pair:
                    thread.start()
                for thread in pair:
                    thread.join()
        except OSError:
            pass
        finally:
            for sock in (client, remote):
                if sock is not None:
                    try:
                        sock.close()
                    except OSError:
                        pass

    def _pump(self, src, dst, check_drop: bool):
        try:
            while data := src.recv(65536):
                if check_drop and self._dropped():
                    break
                dst.sendall(data)
        except OSError:
            pass
        for sock in (src, dst):
            try:
                sock.close()
            except OSError:
                pass

    def _dropped(self) -> bool:
        with self._lock:
            return self.drop_p > 0 and random.random() < self.drop_p


class _Context:
    def set_code(self, code):
        self.code = code

    def set_details(self, details):
        self.details = details


class Cluster:
    def __init__(self, learning_rate: float = 0.01, width: int = 1, num_keys: int = 1):
        self.learning_rate = learning_rate
        self.width = width
        self.num_keys = num_keys
        self.nodes: dict[int, tuple] = {}
        self._servicers: dict[int, ParameterServer] = {}
        self._next_id = 0
        self._manager: Manager | None = None
        self._manager_rpc = None

    def start(self, servers: int = 1) -> Cluster:
        self._manager = Manager(self.num_keys, servers)
        self._manager_rpc, port = _listen(self._manager, ps_pb2_grpc.add_ManagerServicer_to_server)
        self._manager_address = f"127.0.0.1:{port}"
        for _ in range(servers):
            self.add_server()
        return self

    def add_server(self) -> int:
        if self._manager is None:
            raise RuntimeError("start the cluster before adding a server")
        node_id = self._next_id
        self._next_id += 1
        servicer = ParameterServer(self.learning_rate, self.width)
        rpc, port = _listen(servicer, ps_pb2_grpc.add_ParameterServerServicer_to_server)
        proxy = _Proxy(port)
        begin, end, flat = self._range_for(node_id)
        servicer.adopt(begin, end, flat, self.width)
        with self._manager._lock:
            self._manager.assignments[node_id] = (begin, end, proxy.address())
            self._manager.version += 1
        self.nodes[node_id] = (rpc, proxy)
        self._servicers[node_id] = servicer
        self._wait_for_map(len(self.nodes))
        return node_id

    def _range_for(self, node_id: int):
        if node_id < self._manager.initial:
            begin, end = self._manager.planned[node_id]
            return begin, end, None
        with self._manager._lock:
            server_id, (begin, end, address) = max(
                self._manager.assignments.items(), key=lambda item: item[1][1] - item[1][0]
            )
            if end - begin < 2:
                return 0, 0, None
            mid = (begin + end) // 2
            self._manager.assignments[server_id] = (begin, mid, address)
        tensor = self._servicers[server_id].HandOff(ps_pb2.KeyRange(begin=mid, end=end), _Context())
        return mid, end, list(tensor.data) or None

    def manager_address(self) -> str:
        if self._manager is None:
            raise RuntimeError("cluster has no manager")
        return self._manager_address

    def address(self, node_id: int = 0) -> str:
        return self.nodes[node_id][1].address()

    def kill(self, node_id: int):
        rpc, proxy = self._node(node_id)
        rpc.stop(0)
        proxy.stop()

    def remove_server(self, node_id: int):
        rpc, proxy = self._node(node_id)
        rpc.stop(1)
        proxy.stop()

    def link(self, a: int, b: int, delay_ms: float = 0.0, jitter_ms: float = 0.0, drop_p: float | None = None):
        proxies = [self.nodes[node_id][1] for node_id in (a, b) if node_id in self.nodes]
        if not proxies:
            raise KeyError((a, b))
        for proxy in proxies:
            proxy.set_link(delay_ms=delay_ms, jitter_ms=jitter_ms, drop_p=drop_p)

    def partition(self, duration_s: float):
        saved = {node_id: proxy.snapshot() for node_id, (_rpc, proxy) in self.nodes.items()}
        for _rpc, proxy in self.nodes.values():
            proxy.set_link(drop_p=1.0)
        time.sleep(max(0.0, duration_s))
        for node_id, values in saved.items():
            node = self.nodes.get(node_id)
            if node is not None:
                node[1].restore(values)

    def ownership_map(self) -> list[tuple]:
        response = self._call(lambda stub: stub.GetMap(ps_pb2.GetMapRequest()))
        return [((item.begin, item.end), item.server_id) for item in response.ranges]

    def stop(self):
        for rpc, proxy in self.nodes.values():
            rpc.stop(0)
            proxy.stop()
        if self._manager_rpc is not None:
            self._manager_rpc.stop(0)

    def _node(self, node_id: int):
        node = self.nodes.get(node_id)
        if node is None:
            raise KeyError(node_id)
        return node

    def _wait_for_map(self, expected: int):
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            if len(self.ownership_map()) >= expected:
                return
            time.sleep(0.05)
        raise TimeoutError("ownership map was not published")

    def _call(self, method):
        channel = grpc.insecure_channel(self.manager_address())
        try:
            return method(ps_pb2_grpc.ManagerStub(channel))
        finally:
            channel.close()

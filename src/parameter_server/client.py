import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import grpc

# The generated grpc file imports `parameter_server_pb2` as a top-level module.
_GENERATED = Path(__file__).resolve().parents[1] / "generated"
if str(_GENERATED) not in sys.path:
    sys.path.insert(0, str(_GENERATED))

import parameter_server_pb2 as ps_pb2
import parameter_server_pb2_grpc as ps_pb2_grpc


class Task:
    """Handle returned immediately by pull and push. wait() blocks on the RPC."""

    def __init__(self, future, task_id):
        self._future = future
        self.task_id = task_id

    def wait(self, timeout=None):
        return self._future.result(timeout=timeout)

    def done(self) -> bool:
        return self._future.done()


class _StaleMap(Exception):
    pass


class ParameterServerClient:
    """Worker-facing client. With a manager, pull and push are split by key range."""

    def __init__(self, target: str | None = None, worker_id: int = 0, manager: str | None = None):
        if target is None and manager is None:
            raise ValueError("pass target or manager")
        self.worker_id = worker_id
        self._seq = 0
        self._seq_lock = threading.Lock()
        self._pool = ThreadPoolExecutor(max_workers=4)
        self._channels = []
        self._stubs = {}
        self._ranges = []
        self.channel = None
        self.stub = None
        self._manager = None
        if manager:
            channel = grpc.insecure_channel(manager)
            self._channels.append(channel)
            self._manager = ps_pb2_grpc.ManagerStub(channel)
            self._refresh()
        else:
            self.channel = grpc.insecure_channel(target)
            self._channels.append(self.channel)
            self.stub = ps_pb2_grpc.ParameterServerStub(self.channel)

    def close(self):
        self._pool.shutdown(wait=False)
        for channel in self._channels:
            channel.close()

    def _next_task_id(self) -> ps_pb2.TaskId:
        with self._seq_lock:
            self._seq += 1
            seq = self._seq
        return ps_pb2.TaskId(worker_id=self.worker_id, seq=seq)

    def _selector(self, keys, begin, end):
        selector = ps_pb2.KeySelector()
        if keys is not None:
            selector.sparse.keys.extend(keys)
            return selector, len(list(keys))
        if begin is not None and end is not None:
            if end < begin:
                raise ValueError("dense range end is before begin")
            selector.dense.begin = begin
            selector.dense.end = end
            return selector, end - begin
        raise ValueError("pass keys, or begin and end")

    def pull(self, keys=None, begin=None, end=None, deps=None) -> Task:
        """Return a task whose result is (flat weights, width), in request order."""
        task_id = self._next_task_id()

        def _call():
            if self._manager is None:
                data, width, _keys = self._rpc_pull(self.stub, keys, begin, end, task_id, deps)
                return data, width
            return self._routed_pull(keys, begin, end, task_id, deps)

        return Task(self._pool.submit(_call), task_id)

    def push(self, gradients, keys=None, begin=None, end=None, width: int = 1, deps=None) -> Task:
        """Return a task whose result is the server's TaskId once SGD has been applied."""
        selector, n_keys = self._selector(keys, begin, end)
        values = list(gradients)
        if width < 1:
            raise ValueError("width must be >= 1")
        if len(values) != n_keys * width:
            raise ValueError(f"expected {n_keys * width} gradient values, got {len(values)}")

        task_id = self._next_task_id()

        def _call():
            if self._manager is None:
                self._rpc_push(self.stub, values, keys, begin, end, width, task_id, deps)
                return task_id
            self._routed_push(values, keys, begin, end, width, task_id, deps)
            return task_id

        return Task(self._pool.submit(_call), task_id)

    def _rpc_pull(self, stub, keys, begin, end, task_id, deps):
        selector, _ = self._selector(keys, begin, end)
        request = ps_pb2.PullRequest(target=selector, task_id=task_id)
        for dep in deps or []:
            request.deps.add().CopyFrom(dep.task_id)
        response = self._call_rpc(lambda: stub.Pull(request))
        return list(response.weights.data), response.weights.width, list(response.keys)

    def _rpc_push(self, stub, values, keys, begin, end, width, task_id, deps):
        selector, _ = self._selector(keys, begin, end)
        request = ps_pb2.PushRequest(
            target=selector,
            gradients=ps_pb2.Tensor(width=width, data=values),
            task_id=task_id,
        )
        for dep in deps or []:
            request.deps.add().CopyFrom(dep.task_id)
        self._call_rpc(lambda: stub.Push(request))

    def _call_rpc(self, send):
        last = None
        for _ in range(3):
            try:
                return send()
            except grpc.RpcError as exc:
                last = exc
                if exc.code() == grpc.StatusCode.FAILED_PRECONDITION and exc.details() == "NOT_OWNER":
                    raise _StaleMap from exc
                if exc.code() != grpc.StatusCode.UNAVAILABLE:
                    raise
                time.sleep(0.05)
        raise last

    def _stub(self, address: str):
        stub = self._stubs.get(address)
        if stub is None:
            channel = grpc.insecure_channel(address)
            self._channels.append(channel)
            stub = ps_pb2_grpc.ParameterServerStub(channel)
            self._stubs[address] = stub
        return stub

    def _refresh(self):
        response = self._manager.GetMap(ps_pb2.GetMapRequest())
        self._ranges = list(response.ranges)

    def _owner(self, key: int) -> str:
        for assignment in self._ranges:
            if assignment.begin <= key < assignment.end:
                return assignment.address
        raise _StaleMap

    def _routed_pull(self, keys, begin, end, task_id, deps):
        for _ in range(2):
            try:
                return self._pull_pieces(keys, begin, end, task_id, deps)
            except _StaleMap:
                self._refresh()
        raise RuntimeError("ownership map does not cover the request")

    def _pull_pieces(self, keys, begin, end, task_id, deps):
        if keys is not None:
            grouped: dict[str, list[int]] = {}
            order = list(keys)
            for key in order:
                grouped.setdefault(self._owner(key), []).append(key)
            found = {}
            width = 1
            for address, group in grouped.items():
                data, width, echoed = self._rpc_pull(self._stub(address), group, None, None, task_id, deps)
                labels = echoed or group
                for index, key in enumerate(labels):
                    found[key] = data[index * width : (index + 1) * width]
            flat = [value for key in order for value in found[key]]
            return flat, width
        pieces = self._dense_pieces(begin, end)
        flat = []
        width = 1
        for address, lo, hi in pieces:
            data, width, _ = self._rpc_pull(self._stub(address), None, lo, hi, task_id, deps)
            flat.extend(data)
        return flat, width

    def _routed_push(self, values, keys, begin, end, width, task_id, deps):
        for _ in range(2):
            try:
                self._push_pieces(values, keys, begin, end, width, task_id, deps)
                return
            except _StaleMap:
                self._refresh()
        raise RuntimeError("ownership map does not cover the request")

    def _push_pieces(self, values, keys, begin, end, width, task_id, deps):
        if keys is not None:
            grouped: dict[str, list[tuple[int, int]]] = {}
            for index, key in enumerate(keys):
                grouped.setdefault(self._owner(key), []).append((index, key))
            for address, group in grouped.items():
                piece = []
                subkeys = []
                for index, key in group:
                    start = index * width
                    piece.extend(values[start : start + width])
                    subkeys.append(key)
                self._rpc_push(self._stub(address), piece, subkeys, None, None, width, task_id, deps)
            return
        for address, lo, hi in self._dense_pieces(begin, end):
            start = (lo - begin) * width
            stop = (hi - begin) * width
            self._rpc_push(self._stub(address), values[start:stop], None, lo, hi, width, task_id, deps)

    def _dense_pieces(self, begin: int, end: int):
        pieces = []
        cursor = begin
        for assignment in sorted(self._ranges, key=lambda item: item.begin):
            if assignment.end <= cursor or assignment.begin >= end:
                continue
            lo = max(cursor, assignment.begin)
            hi = min(end, assignment.end)
            if lo > cursor:
                raise _StaleMap
            if lo < hi:
                pieces.append((assignment.address, lo, hi))
                cursor = hi
        if cursor != end:
            raise _StaleMap
        return pieces

import logging
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import grpc

# The generated grpc file imports `parameter_server_pb2` as a top-level module.
_GENERATED = Path(__file__).resolve().parents[1] / "generated"
if str(_GENERATED) not in sys.path:
    sys.path.insert(0, str(_GENERATED))

import parameter_server_pb2 as ps_pb2
import parameter_server_pb2_grpc as ps_pb2_grpc


def _reject(context, details: str, code=grpc.StatusCode.INVALID_ARGUMENT):
    context.set_code(code)
    context.set_details(details)


def _keys_for(request):
    """Return (keys, error). Dense ranges are half-open [begin, end)."""
    kind = request.target.WhichOneof("target")
    if kind == "sparse":
        return list(request.target.sparse.keys), None
    if kind == "dense":
        begin = request.target.dense.begin
        end = request.target.dense.end
        if end < begin:
            return None, "dense range end is before begin"
        return range(begin, end), None
    return None, "request is missing a sparse key list or a dense range"


class ParameterServer(ps_pb2_grpc.ParameterServerServicer):
    """SGD weight store. own_all serves every key; adopt() limits it to assigned ranges."""

    def __init__(self, learning_rate: float = 0.01, width: int = 1):
        self.weights = {}
        self.width = width
        self.learning_rate = learning_rate
        self.lock = threading.Lock()
        self.own_all = True
        self.owned: list[tuple[int, int]] = []
        # [begin, end, {worker_id: seq}]
        self.segments: list[list] = [[0, 2**62, {}]]
        self.done: set[tuple[int, int]] = set()

    def adopt(self, begin: int, end: int, flat: list[float] | None = None, width: int | None = None):
        with self.lock:
            self.own_all = False
            self.owned = [(begin, end)] if end > begin else []
            self.segments = [[begin, end, {}]] if end > begin else []
            if width:
                self.width = width
            if not flat:
                return
            for index, key in enumerate(range(begin, end)):
                start = index * self.width
                self.weights[key] = list(flat[start : start + self.width])

    def clock_count(self) -> int:
        with self.lock:
            return len(self.segments)

    def _vector(self, key: int):
        value = self.weights.get(key)
        if value is None or len(value) != self.width:
            return [0.0] * self.width
        return value

    def _owns_all(self, keys) -> bool:
        if self.own_all:
            return True
        return all(any(begin <= key < end for begin, end in self.owned) for key in keys)

    def _deps_ready(self, request, context) -> bool:
        for dep in request.deps:
            if (dep.worker_id, dep.seq) not in self.done:
                _reject(context, "DEPENDENCY_FAILED", grpc.StatusCode.FAILED_PRECONDITION)
                return False
        return True

    def _remember(self, task_id):
        if task_id.seq:
            self.done.add((task_id.worker_id, task_id.seq))

    def _touch(self, keys, worker_id: int, seq: int):
        if not seq:
            return
        run_begin = None
        previous = None
        for key in keys:
            if run_begin is None:
                run_begin = previous = key
            elif key == previous + 1:
                previous = key
            else:
                self._touch_range(run_begin, previous + 1, worker_id, seq)
                run_begin = previous = key
        if run_begin is not None:
            self._touch_range(run_begin, previous + 1, worker_id, seq)
        self._coalesce()

    def _touch_range(self, begin: int, end: int, worker_id: int, seq: int):
        self._split_at(begin)
        self._split_at(end)
        for segment in self.segments:
            if begin <= segment[0] and segment[1] <= end:
                segment[2][worker_id] = max(segment[2].get(worker_id, 0), seq)

    def _split_at(self, point: int):
        split = []
        for begin, end, clock in self.segments:
            if begin < point < end:
                split.append([begin, point, dict(clock)])
                split.append([point, end, dict(clock)])
            else:
                split.append([begin, end, clock])
        self.segments = split

    def _coalesce(self):
        if not self.segments:
            return
        merged = [self.segments[0]]
        for segment in self.segments[1:]:
            previous = merged[-1]
            if previous[1] == segment[0] and previous[2] == segment[2]:
                previous[1] = segment[1]
            else:
                merged.append(segment)
        self.segments = merged

    def _drop_interval(self, begin: int, end: int):
        kept = []
        for left, right in self.owned:
            if right <= begin or left >= end:
                kept.append((left, right))
            else:
                if left < begin:
                    kept.append((left, begin))
                if right > end:
                    kept.append((end, right))
        self.owned = kept
        self.own_all = False
        remaining = []
        for left, right, clock in self.segments:
            if right <= begin or left >= end:
                remaining.append([left, right, clock])
            else:
                if left < begin:
                    remaining.append([left, begin, dict(clock)])
                if right > end:
                    remaining.append([end, right, dict(clock)])
        self.segments = remaining

    def _fill_clock(self, clock, keys):
        if not keys:
            return
        first, last = min(keys), max(keys) + 1
        for begin, end, ticks in self.segments:
            if end <= first or begin >= last:
                continue
            for worker_id, seq in ticks.items():
                clock.tick[worker_id] = max(clock.tick.get(worker_id, 0), seq)

    def Pull(self, request, context):
        keys, error = _keys_for(request)
        if error:
            _reject(context, error)
            return ps_pb2.PullResponse()
        response = ps_pb2.PullResponse()
        with self.lock:
            if not self._deps_ready(request, context):
                return ps_pb2.PullResponse()
            if not self._owns_all(keys):
                _reject(context, "NOT_OWNER", grpc.StatusCode.FAILED_PRECONDITION)
                return ps_pb2.PullResponse()
            response.weights.width = self.width
            for key in keys:
                response.weights.data.extend(self._vector(key))
                if request.target.WhichOneof("target") == "sparse":
                    response.keys.append(key)
            self._remember(request.task_id)
            self._fill_clock(response.clock, keys)
        return response

    def Push(self, request, context):
        keys, error = _keys_for(request)
        if error:
            _reject(context, error)
            return ps_pb2.PushResponse()

        width = request.gradients.width
        data = list(request.gradients.data)
        n_keys = len(keys)
        if width < 1:
            _reject(context, "gradient width must be >= 1")
            return ps_pb2.PushResponse()

        if len(data) != n_keys * width:
            _reject(
                context,
                f"expected {n_keys * width} gradient values, got {len(data)}",
            )
            return ps_pb2.PushResponse()

        response = ps_pb2.PushResponse()
        response.task_id.CopyFrom(request.task_id)
        with self.lock:
            if not self._deps_ready(request, context):
                return ps_pb2.PushResponse()
            if (request.task_id.worker_id, request.task_id.seq) in self.done:
                self._fill_clock(response.clock, keys)
                return response
            if not self._owns_all(keys):
                _reject(context, "NOT_OWNER", grpc.StatusCode.FAILED_PRECONDITION)
                return ps_pb2.PushResponse()
            if self.weights and width != self.width:
                _reject(context, f"gradient width {width} does not match stored width {self.width}")
                return ps_pb2.PushResponse()
            self.width = width
            for i, key in enumerate(keys):
                start = i * width
                current = self._vector(key)
                self.weights[key] = [
                    current[j] - self.learning_rate * data[start + j] for j in range(width)
                ]
            self._touch(sorted(keys), request.task_id.worker_id, request.task_id.seq)
            self._remember(request.task_id)
            self._fill_clock(response.clock, keys)
        return response

    def HandOff(self, request, context):
        begin, end = request.begin, request.end
        if end < begin:
            _reject(context, "dense range end is before begin")
            return ps_pb2.Tensor()
        flat = []
        with self.lock:
            keys = list(range(begin, end))
            if not self._owns_all(keys):
                _reject(context, "NOT_OWNER", grpc.StatusCode.FAILED_PRECONDITION)
                return ps_pb2.Tensor()
            for key in keys:
                flat.extend(self._vector(key))
                self.weights.pop(key, None)
            self._drop_interval(begin, end)
        return ps_pb2.Tensor(width=self.width, data=flat)


def serve(port: int, servicer: ParameterServer):
    server = grpc.server(ThreadPoolExecutor(max_workers=10))
    ps_pb2_grpc.add_ParameterServerServicer_to_server(servicer, server)
    server.add_insecure_port(f"[::]:{port}")
    server.start()
    server.wait_for_termination()


def main(port: int | None = None, learning_rate: float | None = None, width: int | None = None):
    """PS_MANAGER assigns this process a key range. PS_ADVERTISE is what clients dial."""
    import os

    if port is None:
        port = int(os.environ.get("PS_PORT", "50051"))
    if learning_rate is None:
        learning_rate = float(os.environ.get("PS_LEARNING_RATE", "0.01"))
    if width is None:
        width = int(os.environ.get("PS_WIDTH", "1"))
    servicer = ParameterServer(learning_rate=learning_rate, width=width)
    manager = os.environ.get("PS_MANAGER")
    if manager:
        channel = grpc.insecure_channel(manager)
        stub = ps_pb2_grpc.ManagerStub(channel)
        response = stub.Register(ps_pb2.RegisterRequest(
            server_id=int(os.environ.get("PS_SERVER_ID", "0")),
            address=os.environ.get("PS_ADVERTISE", f"127.0.0.1:{port}"),
        ))
        channel.close()
        flat = list(response.weights.data)
        servicer.adopt(response.begin, response.end, flat, response.weights.width or width)
    logging.basicConfig(level=logging.INFO)
    logging.info("Starting parameter server on port %s", port)
    serve(port, servicer)


if __name__ == "__main__":
    main()

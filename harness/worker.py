import sys
from pathlib import Path
import threading
import grpc
import time

# harness/ is not a package. The client lives under src/.
_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))
_HARNESS = Path(__file__).resolve().parent
if str(_HARNESS) not in sys.path:
    sys.path.insert(0, str(_HARNESS))

from parameter_server.client import ParameterServerClient
from metrics import traffic
from workload import Workload


# One thread or process per emulated worker. It talks to the server only
# through ParameterServerClient. Do not construct a ParameterServer here.


class Worker:
    """Emulated training worker.

    Own: worker_id, one client, an iteration counter, and the push handles
    that are still outstanding.

    Do not own: the server, the learning rate, or how keys and gradients are
    sampled. Those come from the server process and the workload generator.
    """

    def __init__(
        self,
        worker_id: int,
        target: str = "localhost:50051",
        iterations: int = 1,
        width: int = 1,
        *,
        workload: Workload | None = None,
        metrics=None,
        barrier: threading.Barrier | None = None,
        sync_rounds: bool = False,
        tau: int = 0,
        rpc_timeout_s: float | None = None,
    ):
        self.worker_id = worker_id
        self.client = ParameterServerClient(target=target, worker_id=worker_id)
        self.iterations = iterations
        self.width = width
        self.workload = workload or Workload(iterations=iterations, width=width, worker_id=worker_id)
        self.tau = tau
        self.metrics = metrics
        self.barrier = barrier
        self.sync_rounds = sync_rounds
        self.rpc_timeout_s = rpc_timeout_s
        self.pushes = {}
        self.log = []
        self.baseline = False
        self.iteration = 0
        self.stop = threading.Event()

    def run(self):
        """Run iterations 1..T, then wait for any push still outstanding.

        Close the client when the worker stops, including when a call fails.
        """
        try:
            for t in range(1, self.iterations + 1):
                if self.stop.is_set():
                    break
                try:
                    self._iteration(t)
                except (grpc.RpcError, TimeoutError, threading.BrokenBarrierError) as e:
                    self.log.append(f"Iteration {t}: {e}")
                    break
            self._drain()
        finally:
            self.client.close()

    def _iteration(self, t: int):
        """One pull-compute-push cycle.

        sync_rounds waits until every worker is ready to pull, then waits
        until every push from this round has been applied. That is the
        shared snapshot the convergence formula assumes.
        """
        t_start = time.time_ns()
        self.iteration = t
        step = self.workload.selection(t)
        n_keys = len(step.keys) if step.keys is not None else step.end - step.begin
        dense = step.keys is None
        self._wait_for_iteration(t - self.tau - 1)
        if self.sync_rounds and self.barrier is not None:
            self.barrier.wait()

        pull_out, pull_in = traffic("pull", n_keys, self.width, dense)
        pull_started = time.perf_counter()
        pull = self.client.pull(keys=step.keys, begin=step.begin, end=step.end)
        self.log.append(f"Iteration {t}: pull submitted")
        try:
            weights, width = pull.wait(timeout=self.rpc_timeout_s)
        except (grpc.RpcError, TimeoutError) as exc:
            self._record_op("pull", t, n_keys, pull_out, pull_in, pull_started, _status(exc))
            raise
        self._record_op("pull", t, n_keys, pull_out, pull_in, pull_started, "OK")
        self.log.append(f"Iteration {t}: pull completed")

        time.sleep(self.workload.compute_delay_s(t))
        gradients = self.workload.gradients(t, step, weights)
        push_out, push_in = traffic("push", n_keys, width, dense)
        push = self.client.push(
            gradients,
            keys=step.keys,
            begin=step.begin,
            end=step.end,
            width=width,
            deps=[pull],
        )
        self.pushes[t] = {
            "task": push,
            "n_keys": n_keys,
            "bytes_out": push_out,
            "bytes_in": push_in,
            "started": time.perf_counter(),
        }
        self.log.append(f"Iteration {t}: push submitted")
        if self.baseline or self.sync_rounds:
            self._wait_for_iteration(t)
            if self.sync_rounds and self.barrier is not None:
                self.barrier.wait()
        if self.metrics is not None:
            self.metrics.record_iteration(self.worker_id, t, t_start, time.time_ns(), self.tau)

    def _wait_for_iteration(self, j: int):
        """If j >= 1, wait for the push recorded for iteration j.

        A second wait on a task that already finished should not record
        completion twice.
        """
        if j < 1:
            return
        meta = self.pushes.get(j)
        if meta is None:
            return
        try:
            meta["task"].wait(timeout=self.rpc_timeout_s)
        except (grpc.RpcError, TimeoutError) as exc:
            self._record_op(
                "push", j, meta["n_keys"], meta["bytes_out"], meta["bytes_in"], meta["started"], _status(exc)
            )
            del self.pushes[j]
            raise
        self._record_op("push", j, meta["n_keys"], meta["bytes_out"], meta["bytes_in"], meta["started"], "OK")
        self.log.append(f"Iteration {j}: push completed")
        del self.pushes[j]

    def _drain(self):
        """Wait for every push that has been submitted but not completed."""
        for j in list(self.pushes):
            self._wait_for_iteration(j)

    def _record_op(self, op, iteration, n_keys, bytes_out, bytes_in, started, status):
        if self.metrics is None:
            return
        latency_ms = (time.perf_counter() - started) * 1000.0
        self.metrics.record_op(
            self.worker_id, iteration, op, n_keys, bytes_out, bytes_in, latency_ms, status
        )


def _status(exc) -> str:
    code = getattr(exc, "code", None)
    if callable(code):
        return code().name
    return type(exc).__name__

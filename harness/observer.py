"""Read-only client. Pulls the whole model and records distance to w*.

Uses its own ParameterServerClient, so it does not share a worker's task
counter. Pulls are not training pushes and are not written to ops.csv.
"""

from __future__ import annotations

import threading

from metrics import Metrics, euclidean
from parameter_server.client import ParameterServerClient
from workload import Workload

# uint32, far from worker ids the driver assigns.
OBSERVER_ID = 2**32 - 1


class Observer:
    def __init__(self, target: str, workload: Workload, metrics: Metrics, slowest_iteration, manager: str | None = None):
        self.client = ParameterServerClient(target=target, worker_id=OBSERVER_ID, manager=manager)
        self.workload = workload
        self.metrics = metrics
        self.slowest_iteration = slowest_iteration
        self._last = None

    def sample(self, timeout: float | None = 5.0) -> float:
        """Euclidean distance between the server weights and hidden_target()."""
        weights, _width = self.client.pull(begin=0, end=self.workload.num_keys).wait(timeout=timeout)
        distance = euclidean(list(weights), self.workload.hidden_target())
        iteration = self.slowest_iteration()
        self.metrics.record_convergence(iteration, distance)
        self._last = distance
        return distance

    def run(self, every_s: float, stop: threading.Event):
        while not stop.wait(every_s):
            try:
                self.sample()
            except Exception as exc:
                self.metrics.record_event("observer", {}, f"error: {exc}")

    def close(self):
        self.client.close()

"""Fires timed or iteration-triggered events against the cluster.

An iteration trigger uses the slowest worker: min of each worker's current
iteration. Time triggers are seconds since start.

Actions: kill_server, kill_worker, add_server, add_worker, remove_server,
delay_link, drop_link, partition.
"""

from __future__ import annotations

import threading
import time


class Scenario:
    def __init__(self, events: list[dict], cluster, workers: list, metrics, hooks: dict | None = None):
        self.events = list(events)
        self.cluster = cluster
        self.workers = workers
        self.metrics = metrics
        self.hooks = hooks or {}
        self._stop = threading.Event()

    def stop(self):
        self._stop.set()

    def slowest_iteration(self) -> int:
        if not self.workers:
            return 0
        return min(getattr(worker, "iteration", 0) for worker in self.workers)

    def run(self, start: float | None = None):
        start = time.monotonic() if start is None else start
        pending = list(self.events)
        while pending and not self._stop.is_set():
            due = [event for event in pending if self._ready(event, start)]
            if not due:
                self._stop.wait(0.01)
                continue
            for event in due:
                pending.remove(event)
                self._fire(event)

    def _ready(self, event: dict, start: float) -> bool:
        at = event.get("at") or {}
        if "time_s" in at:
            return time.monotonic() - start >= float(at["time_s"])
        if "iteration" in at:
            return self.slowest_iteration() >= int(at["iteration"])
        return True

    def _fire(self, event: dict):
        action = event["action"]
        try:
            outcome = self._dispatch(action, event)
        except Exception as exc:
            outcome = f"error: {exc}"
        args = {key: value for key, value in event.items() if key != "action"}
        self.metrics.record_event(action, args, outcome)

    def _dispatch(self, action: str, event: dict) -> str:
        if action == "kill_server":
            self.cluster.kill(int(event["target"]))
            return "killed"
        if action == "remove_server":
            self.cluster.remove_server(int(event["target"]))
            return "removed"
        if action == "add_server":
            node_id = self.cluster.add_server()
            return f"node {node_id}"
        if action == "kill_worker":
            worker = self._worker(int(event["target"]))
            worker.stop.set()
            return "stopped"
        if action == "add_worker":
            hook = self.hooks.get("add_worker")
            if hook is None:
                return "no add_worker hook"
            return hook(int(event.get("count", 1)))
        if action == "delay_link":
            self.cluster.link(
                int(event["a"]),
                int(event["b"]),
                delay_ms=float(event.get("ms", 0)),
                jitter_ms=float(event.get("jitter_ms", 0)),
            )
            return "delay set"
        if action == "drop_link":
            self.cluster.link(
                int(event["a"]),
                int(event["b"]),
                drop_p=float(event["p"]),
            )
            return "drop set"
        if action == "partition":
            self.cluster.partition(float(event.get("duration_s", 0)))
            return "healed"
        return f"unknown action {action}"

    def _worker(self, worker_id: int):
        for worker in self.workers:
            if worker.worker_id == worker_id:
                return worker
        raise KeyError(worker_id)

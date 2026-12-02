"""CSV and JSON records from Section 5.7.

ops.csv           one row per completed pull or push
iterations.csv    one row per finished worker iteration
convergence.csv   observer samples
events.csv        scenario actions
summary.json      latency, bytes, throughput, final distance, recovery

Staleness in iterations.csv is the delay bound the worker enforced (tau).
The server does not yet report the iteration that produced a pulled value.
"""

from __future__ import annotations

import csv
import json
import math
import threading
import time
from pathlib import Path


OPS_FIELDS = [
    "ts_ns",
    "worker",
    "iteration",
    "op",
    "n_keys",
    "bytes_out",
    "bytes_in",
    "latency_ms",
    "status",
    "retries",
]
ITERATION_FIELDS = ["worker", "iteration", "t_start", "t_end", "staleness"]
CONVERGENCE_FIELDS = ["ts_ns", "iteration", "dist_to_target"]
EVENT_FIELDS = ["ts_ns", "action", "args", "outcome"]


def traffic(op: str, n_keys: int, width: int, dense: bool) -> tuple[int, int]:
    """Byte estimate. Keys are 8 bytes, each float is 8 bytes."""
    key_bytes = 16 if dense else 8 * n_keys
    value_bytes = 8 * n_keys * width
    if op == "pull":
        return key_bytes, value_bytes
    return key_bytes + value_bytes, 16


def euclidean(left: list[float], right: list[float]) -> float:
    if len(left) != len(right):
        raise ValueError(f"distance length {len(left)} != {len(right)}")
    return math.sqrt(sum((a - b) ** 2 for a, b in zip(left, right)))


def _percentile(values: list[float], p: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    k = (len(ordered) - 1) * p
    lo = int(k)
    hi = min(lo + 1, len(ordered) - 1)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (k - lo)


class Metrics:
    def __init__(self):
        self._lock = threading.Lock()
        self.ops: list[dict] = []
        self.iterations: list[dict] = []
        self.convergence: list[dict] = []
        self.events: list[dict] = []

    def record_op(
        self,
        worker: int,
        iteration: int,
        op: str,
        n_keys: int,
        bytes_out: int,
        bytes_in: int,
        latency_ms: float,
        status: str,
        retries: int = 0,
        ts_ns: int | None = None,
    ):
        row = {
            "ts_ns": time.time_ns() if ts_ns is None else ts_ns,
            "worker": worker,
            "iteration": iteration,
            "op": op,
            "n_keys": n_keys,
            "bytes_out": bytes_out,
            "bytes_in": bytes_in,
            "latency_ms": latency_ms,
            "status": status,
            "retries": retries,
        }
        with self._lock:
            self.ops.append(row)

    def record_iteration(self, worker: int, iteration: int, t_start: int, t_end: int, staleness: int):
        row = {
            "worker": worker,
            "iteration": iteration,
            "t_start": t_start,
            "t_end": t_end,
            "staleness": staleness,
        }
        with self._lock:
            self.iterations.append(row)

    def record_convergence(self, iteration: int, dist_to_target: float, ts_ns: int | None = None):
        row = {
            "ts_ns": time.time_ns() if ts_ns is None else ts_ns,
            "iteration": iteration,
            "dist_to_target": dist_to_target,
        }
        with self._lock:
            self.convergence.append(row)

    def record_event(self, action: str, args: dict, outcome: str, ts_ns: int | None = None):
        row = {
            "ts_ns": time.time_ns() if ts_ns is None else ts_ns,
            "action": action,
            "args": json.dumps(args, sort_keys=True),
            "outcome": outcome,
        }
        with self._lock:
            self.events.append(row)

    def write(self, directory: str | Path) -> dict:
        path = Path(directory)
        path.mkdir(parents=True, exist_ok=True)
        with self._lock:
            _write_csv(path / "ops.csv", OPS_FIELDS, self.ops)
            _write_csv(path / "iterations.csv", ITERATION_FIELDS, self.iterations)
            _write_csv(path / "convergence.csv", CONVERGENCE_FIELDS, self.convergence)
            _write_csv(path / "events.csv", EVENT_FIELDS, self.events)
            summary = self._summary_locked()
        (path / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        return summary

    def summary(self) -> dict:
        with self._lock:
            return self._summary_locked()

    def _summary_locked(self) -> dict:
        pulls = [row for row in self.ops if row["op"] == "pull" and row["status"] == "OK"]
        pushes = [row for row in self.ops if row["op"] == "push" and row["status"] == "OK"]
        pull_ms = [row["latency_ms"] for row in pulls]
        push_ms = [row["latency_ms"] for row in pushes]
        total_bytes = sum(row["bytes_out"] + row["bytes_in"] for row in self.ops)
        final = self.convergence[-1]["dist_to_target"] if self.convergence else None
        elapsed_s = _span_seconds(pushes)
        throughput = (len(pushes) / elapsed_s) if elapsed_s else 0.0
        return {
            "throughput": throughput,
            "p50_pull_ms": _percentile(pull_ms, 0.50),
            "p99_pull_ms": _percentile(pull_ms, 0.99),
            "p50_push_ms": _percentile(push_ms, 0.50),
            "p99_push_ms": _percentile(push_ms, 0.99),
            "total_bytes": total_bytes,
            "final_distance": final,
            "recovery_times": _recovery_times(pushes, self.events),
        }


def _write_csv(path: Path, fields: list[str], rows: list[dict]):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _span_seconds(pushes: list[dict]) -> float:
    if len(pushes) < 2:
        return 0.0
    stamps = [row["ts_ns"] for row in pushes]
    return (max(stamps) - min(stamps)) / 1e9


def _recovery_times(pushes: list[dict], events: list[dict]) -> list[dict]:
    """Trec from Section 5.7, for kill/add/remove events.

    Throughput at time t is the number of pushes completed in (t - 1s, t].
    The pre-fault level is the median of those 1s windows over the 5s before
    the event. Recovery is the first later time whose window is at least
    90 percent of that level.
    """
    fault_actions = {"kill_server", "kill_worker", "add_server", "add_worker", "remove_server"}
    out = []
    for event in events:
        if event["action"] not in fault_actions:
            continue
        tf = event["ts_ns"] / 1e9
        pre = []
        t = tf - 5.0
        while t < tf:
            t += 1.0
            if t > tf:
                break
            pre.append(_window_count(pushes, t))
        pre = [count for count in pre if count is not None]
        if not pre:
            out.append({"action": event["action"], "ts_ns": event["ts_ns"], "trec_s": None})
            continue
        pre.sort()
        theta_pre = pre[len(pre) // 2]
        goal = 0.9 * theta_pre
        trec = None
        if theta_pre > 0:
            stamps = sorted(row["ts_ns"] / 1e9 for row in pushes if row["ts_ns"] / 1e9 > tf)
            for stamp in stamps:
                if _window_count(pushes, stamp) >= goal:
                    trec = stamp - tf
                    break
        out.append({"action": event["action"], "ts_ns": event["ts_ns"], "trec_s": trec})
    return out


def _window_count(pushes: list[dict], t: float) -> int:
    return sum(1 for row in pushes if t - 1.0 < row["ts_ns"] / 1e9 <= t)

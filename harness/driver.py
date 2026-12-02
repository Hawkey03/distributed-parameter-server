"""Read an experiment file, launch the cluster, run workers, scenario, and observer.

The file is JSON. The fields follow Section 5.3. sync_rounds true makes
every worker pull a round before any of them pushes, and waits for every
push before the next round. That is the setup the Section 5.5 formula needs.
"""

from __future__ import annotations

import json
import math
import sys
import threading
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
_SRC = _ROOT / "src"
_HARNESS = Path(__file__).resolve().parent
for _path in (_SRC, _SRC / "generated", _HARNESS):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from cluster import Cluster
from metrics import Metrics, euclidean
from observer import Observer
from scenario import Scenario
from worker import Worker
from workload import Workload


def load_config(path: str | Path) -> dict:
    return json.loads(Path(path).read_text())


def make_workload(cfg: dict, worker_id: int, worker_count: int | None = None) -> Workload:
    model = cfg.get("model", {})
    workers = cfg.get("workers", {})
    access = cfg.get("access", {})
    gradient = cfg.get("gradient", {})
    compute = workers.get("compute_ms", {})
    stragglers = workers.get("stragglers", {})
    target = model.get("target", {})
    count = workers.get("count", 1) if worker_count is None else worker_count
    return Workload(
        iterations=workers.get("iterations", 1),
        width=model.get("value_width", 1),
        worker_id=worker_id,
        worker_count=count,
        seed=cfg.get("seed", 0),
        num_keys=model.get("num_keys", 8),
        access_mode=access.get("mode", "sparse"),
        keys_per_iter=access.get("keys_per_iter", 4),
        zipf_s=access.get("zipf_s", 1.1),
        scatter=access.get("scatter", True),
        range_size=access.get("range_size"),
        compute_median_ms=compute.get("median", 20.0),
        compute_sigma=compute.get("sigma", 0.4),
        straggler_fraction=stragglers.get("fraction", 0.0),
        straggler_slowdown=stragglers.get("slowdown", 1.0),
        gradient_type=gradient.get("type", "fixed"),
        noise_std=gradient.get("noise_std", 0.0),
        target_mean=target.get("mean", 0.0),
        target_std=target.get("std", 1.0),
    )


def _tau(cfg: dict, iterations: int) -> int:
    consistency = cfg.get("consistency", {})
    mode = consistency.get("mode", "sequential")
    if mode == "eventual":
        return iterations
    if mode == "bounded":
        return int(consistency.get("tau", 0))
    return int(consistency.get("tau", 0))


def _oracle_expected(cfg: dict, target: list[float]) -> float | None:
    """Closed form when every key is updated by every worker from one snapshot."""
    if not cfg.get("sync_rounds"):
        return None
    gradient = cfg.get("gradient", {})
    if gradient.get("type") != "target_diff" or gradient.get("noise_std", 0.0) != 0.0:
        return None
    access = cfg.get("access", {})
    num_keys = cfg.get("model", {}).get("num_keys", 8)
    if access.get("mode") != "dense":
        return None
    if access.get("range_size") not in (None, num_keys):
        return None
    eta = cfg.get("model", {}).get("learning_rate", 0.01)
    m = cfg.get("workers", {}).get("count", 1)
    iterations = cfg.get("workers", {}).get("iterations", 1)
    initial = math.sqrt(sum(value * value for value in target))
    return abs(1.0 - eta * m) ** iterations * initial


def run(cfg: dict) -> dict:
    model = cfg.get("model", {})
    workers_cfg = cfg.get("workers", {})
    learning_rate = model.get("learning_rate", 0.01)
    width = model.get("value_width", 1)
    num_keys = model.get("num_keys", 8)
    count = workers_cfg.get("count", 1)
    iterations = workers_cfg.get("iterations", 1)
    sync_rounds = bool(cfg.get("sync_rounds", False))
    rpc_timeout_s = cfg.get("rpc_timeout_s", 10)

    cluster = Cluster(learning_rate=learning_rate, width=width, num_keys=num_keys)
    metrics = Metrics()
    threads: list[threading.Thread] = []
    workers: list[Worker] = []
    observer = None
    scenario = None
    stop_observer = threading.Event()
    try:
        cluster.start(cfg.get("cluster", {}).get("servers", 1))
        target = cluster.address(0)
        barrier = threading.Barrier(count) if sync_rounds else None

        def add_worker(n: int = 1) -> str:
            if sync_rounds:
                return "not added: sync_rounds keeps a fixed worker set"
            started = []
            for _ in range(n):
                worker_id = len(workers)
                worker = _new_worker(
                    cfg, worker_id, count + n, target, metrics, barrier, sync_rounds, rpc_timeout_s, iterations
                )
                workers.append(worker)
                thread = threading.Thread(target=worker.run, daemon=True)
                threads.append(thread)
                thread.start()
                started.append(worker_id)
            return f"workers {started}"

        for worker_id in range(count):
            workers.append(
                _new_worker(cfg, worker_id, count, target, metrics, barrier, sync_rounds, rpc_timeout_s, iterations)
            )

        reference = make_workload(cfg, worker_id=0, worker_count=count)
        observer = Observer(target, reference, metrics, lambda: min(w.iteration for w in workers))
        output = cfg.get("output", {})
        every = output.get("observer_every", 0)
        if every:
            threading.Thread(
                target=observer.run, args=(float(every), stop_observer), daemon=True
            ).start()

        scenario = Scenario(cfg.get("scenario", []), cluster, workers, metrics, hooks={"add_worker": add_worker})
        scenario_thread = threading.Thread(target=scenario.run, daemon=True)
        scenario_thread.start()

        for worker in workers:
            thread = threading.Thread(target=worker.run, daemon=True)
            threads.append(thread)
            thread.start()
        for thread in threads:
            thread.join()
        scenario.stop()
        scenario_thread.join(timeout=2)

        try:
            distance = observer.sample(timeout=rpc_timeout_s)
        except Exception as exc:
            distance = None
            metrics.record_event("observer", {}, f"final sample failed: {exc}")

        summary = metrics.summary()
        expected = _oracle_expected(cfg, reference.hidden_target())
        if expected is not None and distance is not None:
            summary["oracle_expected"] = expected
            summary["oracle_measured"] = distance
            summary["oracle_abs_error"] = abs(distance - expected)
        directory = output.get("dir")
        if directory:
            # write() rebuilds the summary; keep the oracle fields.
            written = metrics.write(directory)
            written.update({key: summary[key] for key in summary if key.startswith("oracle_")})
            Path(directory, "summary.json").write_text(json.dumps(written, indent=2) + "\n")
            summary = written
        return summary
    finally:
        stop_observer.set()
        if observer is not None:
            observer.close()
        for worker in workers:
            worker.stop.set()
        cluster.stop()


def _new_worker(cfg, worker_id, worker_count, target, metrics, barrier, sync_rounds, rpc_timeout_s, iterations):
    workload = make_workload(cfg, worker_id, worker_count)
    return Worker(
        worker_id,
        target=target,
        iterations=workload.iterations,
        width=workload.width,
        workload=workload,
        metrics=metrics,
        barrier=barrier,
        sync_rounds=sync_rounds,
        tau=_tau(cfg, iterations),
        rpc_timeout_s=rpc_timeout_s,
    )


def main(argv: list[str] | None = None):
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 1:
        print("usage: python harness/driver.py experiment.json", file=sys.stderr)
        return 2
    summary = run(load_config(argv[0]))
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

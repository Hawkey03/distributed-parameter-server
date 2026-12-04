"""Read a JSON experiment and run the cluster, workers, scenario, and observer."""

from __future__ import annotations

import json
import math
import sys
import threading
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
for _path in (_ROOT / "src", _ROOT / "src" / "generated", Path(__file__).resolve().parent):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from cluster import Cluster
from metrics import Metrics
from observer import Observer
from scenario import Scenario
from worker import Worker
from workload import Workload


def load_config(path: str | Path) -> dict:
    return json.loads(Path(path).read_text())


def make_workload(cfg: dict, worker_id: int, worker_count: int | None = None) -> Workload:
    model, workers, access = cfg.get("model", {}), cfg.get("workers", {}), cfg.get("access", {})
    gradient, compute = cfg.get("gradient", {}), workers.get("compute_ms", {})
    stragglers, target = workers.get("stragglers", {}), model.get("target", {})
    return Workload(
        iterations=workers.get("iterations", 1),
        width=model.get("value_width", 1),
        worker_id=worker_id,
        worker_count=workers.get("count", 1) if worker_count is None else worker_count,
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
    if consistency.get("mode") == "eventual":
        return iterations
    return int(consistency.get("tau", 0))


def _oracle_expected(cfg: dict, target: list[float]) -> float | None:
    """Closed form when every key is updated by every worker from one snapshot."""
    access, model = cfg.get("access", {}), cfg.get("model", {})
    gradient, workers = cfg.get("gradient", {}), cfg.get("workers", {})
    num_keys = model.get("num_keys", 8)
    if not cfg.get("sync_rounds") or gradient.get("type") != "target_diff" or gradient.get("noise_std", 0):
        return None
    if access.get("mode") != "dense" or access.get("range_size") not in (None, num_keys):
        return None
    initial = math.sqrt(sum(value * value for value in target))
    factor = 1.0 - model.get("learning_rate", 0.01) * workers.get("count", 1)
    return abs(factor) ** workers.get("iterations", 1) * initial


def run(cfg: dict) -> dict:
    model, workers_cfg = cfg.get("model", {}), cfg.get("workers", {})
    count, iterations = workers_cfg.get("count", 1), workers_cfg.get("iterations", 1)
    sync, timeout = bool(cfg.get("sync_rounds", False)), cfg.get("rpc_timeout_s", 10)
    cluster = Cluster(model.get("learning_rate", 0.01), model.get("value_width", 1), model.get("num_keys", 8))
    metrics, workers, threads = Metrics(), [], []
    stop, observer = threading.Event(), None
    try:
        cluster.start(cfg.get("cluster", {}).get("servers", 1))
        address = cluster.manager_address()
        barrier = threading.Barrier(count) if sync else None

        def spawn(worker_id, worker_count, start: bool):
            workload = make_workload(cfg, worker_id, worker_count)
            worker = Worker(
                worker_id,
                target=address,
                manager=address,
                iterations=workload.iterations,
                width=workload.width,
                workload=workload,
                metrics=metrics,
                barrier=barrier,
                sync_rounds=sync,
                tau=_tau(cfg, iterations),
                rpc_timeout_s=timeout,
            )
            workers.append(worker)
            thread = threading.Thread(target=worker.run, daemon=True)
            threads.append(thread)
            if start:
                thread.start()

        for worker_id in range(count):
            spawn(worker_id, count, start=False)

        def add_worker(n: int = 1) -> str:
            if sync:
                return "not added: sync_rounds keeps a fixed worker set"
            started = []
            for _ in range(n):
                started.append(len(workers))
                spawn(started[-1], count + n, start=True)
            return f"workers {started}"

        reference = make_workload(cfg, 0, count)
        observer = Observer(address, reference, metrics, lambda: min(w.iteration for w in workers), manager=address)
        output = cfg.get("output", {})
        if output.get("observer_every"):
            threading.Thread(target=observer.run, args=(float(output["observer_every"]), stop), daemon=True).start()
        scenario = Scenario(cfg.get("scenario", []), cluster, workers, metrics, hooks={"add_worker": add_worker})
        scenario_thread = threading.Thread(target=scenario.run, daemon=True)
        scenario_thread.start()
        for thread in list(threads):
            thread.start()
        while any(thread.is_alive() for thread in threads):
            for thread in list(threads):
                thread.join()
        scenario.stop()
        scenario_thread.join(timeout=2)

        try:
            distance = observer.sample(timeout=timeout)
        except Exception as exc:
            distance = None
            metrics.record_event("observer", {}, f"final sample failed: {exc}")
        summary = metrics.summary()
        expected = _oracle_expected(cfg, reference.hidden_target())
        if expected is not None and distance is not None:
            summary.update(
                oracle_expected=expected,
                oracle_measured=distance,
                oracle_abs_error=abs(distance - expected),
            )
        if output.get("dir"):
            written = metrics.write(output["dir"])
            written.update({key: summary[key] for key in summary if key.startswith("oracle_")})
            Path(output["dir"], "summary.json").write_text(json.dumps(written, indent=2) + "\n")
            summary = written
        return summary
    finally:
        stop.set()
        if observer is not None:
            observer.close()
        for worker in workers:
            worker.stop.set()
        cluster.stop()


def main(argv: list[str] | None = None):
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 1:
        print("usage: python harness/driver.py experiment.json", file=sys.stderr)
        return 2
    print(json.dumps(run(load_config(argv[0])), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

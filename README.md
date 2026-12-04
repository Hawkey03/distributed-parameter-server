# distributed-parameter-server

This is our parameter server through Part C. One process holds the manager, the servers, and the workers. The servers are still separate gRPC listeners on localhost, and the client is the only thing a worker uses to talk to them.

## Layout

`src/parameter_server/` is the system.

- `server.py` stores the weights and applies SGD, `w ← w − ηg`. Missing keys read as zeros. Each server owns one key range. A push that covers only part of that range splits the vector clock at the push boundaries. A retried push with the same task id is not applied twice.
- `manager.py` splits `[0, num_keys)` across the servers it was started with and serves the ownership map. A server added later takes the upper half of the widest range.
- `client.py` is the API a training loop calls. `pull` and `push` return a handle immediately. `wait()` blocks. If you pass the manager address, the client looks up who owns which keys, splits the call, and merges the results. You do not pick a server yourself.
- `proto/parameter_server.proto` is the RPC contract. The generated stubs are in `src/generated/`.

`harness/` is the experiment runner, not the server.

- `driver.py` reads a JSON config and runs the whole thing.
- `worker.py` is the pull, sleep, push loop from the spec. One thread per worker.
- `workload.py` picks the keys, the fake compute time, and the gradients. It does not touch the network.
- `cluster.py` starts the manager and the servers, and puts a small TCP proxy in front of each server so `delay_link` and `drop_link` have a connection to slow down or close.
- `scenario.py`, `observer.py`, and `metrics.py` fire faults, sample distance to the hidden target, and write the CSV files.

## What works

Parts A through C.

- One server or several, range partitioning, sparse keys and dense ranges.
- The client routes a range that crosses servers and refreshes the map on `NOT_OWNER`.
- Sequential, bounded, and eventual consistency. Bounded delay waits for this worker's own push from iteration `t − τ − 1`. Eventual does not wait.
- The Part B harness: Zipf keys, stragglers, the convergence check, kill, add, delay, and drop.

We have not done Part D compression, Part E live transfer, or Part F replication. Adding a server copies the range and then publishes the new map. It does not keep serving that range on the old server during the copy.

One practical limit: do not start more servers than keys. An empty range is not published, and startup waits until every server shows up in the map.

## Setup

From this directory:

```bash
make setup-env
```

That installs the locked dependencies with `uv`. After that, `uv run ...` is enough. You do not have to activate the venv.

## Check that it runs

```bash
uv run pytest tests/ -q
```

Seven tests. They cover a single server, the oracle convergence check, delay, drop, and kill, and a push split across two servers.

The harness experiment is:

```bash
uv run python harness/driver.py configs/part_b_oracle.json
```

That config is two workers, one server, dense updates, and the closed-form distance check. Results land in `results/oracle/`. `configs/part_b_faults.json` is the delay, drop, and kill run.

## Your own training loop

You choose the server count. The loop does not.

`num_keys` has to be at least `servers`. The import path has to include `src`, `src/generated`, and `harness`, because the generated gRPC file imports `parameter_server_pb2` by its bare name.

Save this as `train.py` in the repo root and run `uv run python train.py`. Change `servers` to whatever you want.

```python
import sys
from pathlib import Path

root = Path(__file__).resolve().parent
sys.path[:0] = [str(root / "src"), str(root / "src" / "generated"), str(root / "harness")]

from cluster import Cluster
from parameter_server.client import ParameterServerClient

servers = 2
keys = 4
cluster = Cluster(learning_rate=0.1, width=1, num_keys=keys).start(servers)
client = ParameterServerClient(manager=cluster.manager_address(), worker_id=0)
try:
    for _ in range(3):
        weights, width = client.pull(begin=0, end=keys).wait()
        grads = [w - 1.0 for w in weights]  # gradient toward 1
        client.push(grads, begin=0, end=keys, width=width).wait()
    print(client.pull(begin=0, end=keys).wait())
    print(cluster.ownership_map())
finally:
    client.close()
    cluster.stop()
```

`pull.wait()` gives back `(weights, width)`. `push.wait()` gives back the task id. With `servers = 2` and `keys = 4`, the map comes back as `[0, 2)` on server 0 and `[2, 4)` on server 1, and the weights still move. Three steps from zero with learning rate `0.1` land on about `0.271`.

Sparse access is the same call with `keys=[0, 3]` instead of `begin` and `end`. Pass `deps=[pull_handle]` if the push has to wait for a pull that you have not already `wait()`ed on.

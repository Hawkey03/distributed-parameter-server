# from harness.cluster import Cluster
# from src.parameter_server.client import ParameterServerClient

import sys
from pathlib import Path

root = Path(__file__).resolve().parent
sys.path[:0] = [str(root / "src"), str(root / "src" / "generated"), str(root / "harness")]

from cluster import Cluster
from parameter_server.client import ParameterServerClient

servers = 5
keys = 100
iterations = 100
cluster = Cluster(learning_rate=0.01, width=1, num_keys=keys).start(servers)
client = ParameterServerClient(manager=cluster.manager_address(), worker_id=0)

for i in range(iterations):
    weights, width = client.pull(begin=0, end=keys).wait()
    grads = [w - 1.0 for w in weights]
    client.push(grads, begin=0, end=keys, width=width).wait()

print(client.pull(begin=0, end=keys).wait())
client.close()
cluster.stop()
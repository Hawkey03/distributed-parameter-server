"""Assigns contiguous key ranges and publishes the ownership map.

Initial servers receive an even split of [0, num_keys). A server that
registers after that takes the upper half of the widest range. The weights
move in one HandOff before the new map is published.
"""

from __future__ import annotations

import threading

import grpc

import parameter_server_pb2 as ps_pb2
import parameter_server_pb2_grpc as ps_pb2_grpc


def split_ranges(num_keys: int, servers: int) -> list[tuple[int, int]]:
    base, extra = divmod(num_keys, servers)
    ranges = []
    begin = 0
    for i in range(servers):
        length = base + (1 if i < extra else 0)
        ranges.append((begin, begin + length))
        begin += length
    return ranges


class Manager(ps_pb2_grpc.ManagerServicer):
    def __init__(self, num_keys: int, servers: int):
        self.num_keys = num_keys
        self.initial = servers
        self.version = 0
        self.planned = split_ranges(num_keys, servers)
        # server_id -> (begin, end, address)
        self.assignments: dict[int, tuple[int, int, str]] = {}
        self._lock = threading.Lock()

    def GetMap(self, request, context):
        with self._lock:
            return self._map()

    def _map(self):
        response = ps_pb2.GetMapResponse(version=self.version)
        for server_id, (begin, end, address) in sorted(self.assignments.items()):
            if end > begin:
                response.ranges.add(begin=begin, end=end, address=address, server_id=server_id)
        return response

    def Register(self, request, context):
        with self._lock:
            return self._register(request)

    def _register(self, request):
        server_id = request.server_id
        address = request.address
        weights = None
        if server_id < self.initial:
            begin, end = self.planned[server_id]
        else:
            taken = self._take_half()
            if taken is None:
                begin, end = 0, 0
            else:
                begin, end, weights = taken
        self.assignments[server_id] = (begin, end, address)
        self.version += 1
        response = ps_pb2.RegisterResponse(begin=begin, end=end)
        if weights is not None:
            response.weights.CopyFrom(weights)
        return response

    def _take_half(self):
        """Hand the upper half of the widest range to the new server."""
        if not self.assignments:
            return None
        server_id, (begin, end, address) = max(
            self.assignments.items(), key=lambda item: item[1][1] - item[1][0]
        )
        if end - begin < 2:
            return None
        mid = (begin + end) // 2
        channel = grpc.insecure_channel(address)
        try:
            stub = ps_pb2_grpc.ParameterServerStub(channel)
            weights = stub.HandOff(ps_pb2.KeyRange(begin=mid, end=end))
        finally:
            channel.close()
        self.assignments[server_id] = (begin, mid, address)
        return mid, end, weights

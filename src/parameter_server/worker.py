import logging
import grpc
from dataclasses import dataclass, field

from generated import parameter_server_pb2_grpc as ps_pb2_grpc
from generated import parameter_server_pb2 as ps_pb2
from exceptions import Unavailable
from types_ps import TaskTuple
from task import Task

logger = logging.getLogger(__name__)

class WorkerNode():
    def __init__(self, server_addr: str, worker_id: int):
        self.server_addr = server_addr
        self.uid = worker_id
        self.channel = grpc.insecure_channel(server_addr)
        self.stub = ps_pb2_grpc.ParameterServerServiceStub(self.channel)
        self._sequence_counter = 0

    def _get_next_task(self) -> TaskTuple:
        self._sequence_counter += 1
        return (int(self.uid), int(self._sequence_counter))

    def _get_target_from_input(self, input) -> ps_pb2.Target:
        if isinstance(input, tuple):
            return ps_pb2.Target(
                key_range=ps_pb2.KeyRange(
                    begin=ps_pb2.Key(value=input[0]),
                    end=ps_pb2.Key(value=input[1])
                )
            )
        elif isinstance(input, list):
            keys = [ps_pb2.Key(value=k) for k in input]
            return ps_pb2.Target(
                key_list=ps_pb2.KeyList(keys=keys)
            )
        else:
            raise ValueError("Target must be a range or list of keys.")

    # Push
    def push(self, raw_target, values: list = [], opts: ps_pb2.CallOptions | None = None) -> Task:
        target = self._get_target_from_input(raw_target)
        task_id = self._get_next_task()

        push_request = ps_pb2.PushRequest(
            task_id=ps_pb2.TaskId(
                worker_id=ps_pb2.WorkerId(uid=self.uid),
                uid=task_id[1]
            ),
            target=target,
            values=values,
            opts=opts
        )

        try:
            response = self.stub.Push(push_request) # TODO: Check if this works, probs add a success flag
        except grpc.RpcError as e:
            logger.exception(
                "Push RPC failed for task <%s> and target %s",
                task_id,
                raw_target,
            )
            raise Unavailable(str(e)) from e

        return Task(self.stub, Task.get_task_tuple(response.task_id))

    # Pull
    def pull(self, raw_target, opts: ps_pb2.CallOptions | None = None) -> Task:
        target = self._get_target_from_input(raw_target)
        task_id = self._get_next_task()

        pull_request = ps_pb2.PullRequest(
            target=target,
            task_id=ps_pb2.TaskId(
                worker_id=ps_pb2.WorkerId(uid=self.uid),
                uid=task_id[1]
            ),
            opts=opts
        )

        try:
            response = self.stub.Pull(pull_request) # TODO: Check if this works, probs add a success flag
        except grpc.RpcError as e:
            logger.exception(
                "Pull RPC failed for task <%s> and target %s",
                task_id,
                raw_target,
            )
            raise Unavailable(str(e)) from e

        return Task(self.stub, Task.get_task_tuple(response.task_id))

    def close(self):
        self.channel.close()

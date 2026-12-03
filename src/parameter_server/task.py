import grpc
import logging

from generated import parameter_server_pb2_grpc as ps_pb2_grpc
from generated import parameter_server_pb2 as ps_pb2
from exceptions import Unavailable
from types_ps import TaskTuple, Values

logger = logging.getLogger(__name__)

class Task:
    @staticmethod
    def get_task_tuple(task: ps_pb2.TaskId) -> TaskTuple:
        return (int(task.worker_id.uid), int(task.uid))

    def task_tuple(self) -> TaskTuple:
        return self.get_task_tuple(self.task_id)

    def __init__(self, stub, task_id: TaskTuple):
        self.stub = stub
        worker_uid, task_uid = task_id
        self.task_id = ps_pb2.TaskId(
            worker_id=ps_pb2.WorkerId(uid=worker_uid),
            uid=task_uid
        )

    def wait(self, timeout_ms: int = 0):
        request = ps_pb2.WaitRequest(
            task_id=self.task_id,
            timeout_ms=timeout_ms,
        )
        task_tuple = self.task_tuple()

        try:
            response = self.stub.Wait(request)
        except grpc.RpcError as e:
            logger.exception("Wait RPC failed for task <%s, %s>", task_tuple)
            raise Unavailable(str(e)) from e

        if not response.success:
            logger.error("Task <%s> failed on server: %s", task_tuple, response.error)
            raise RuntimeError(response.error or f"Task <{task_tuple}> failed")

        result_kind = response.WhichOneof("result")
        if result_kind == "values":
            values = response.values
            return Values(
                keys=list(values.keys),
                data=list(values.data),
                width=values.width
            )
        elif result_kind == "ack":
            return {
                "clock": {
                    int(c.worker_id.uid): int(c.value)
                    for c in response.ack.clock
                }
            }

        return {}

    def done(self) -> bool:
        request = ps_pb2.WaitRequest(
            task_id=self.task_id,
            timeout_ms=1,
        )
        try:
            response = self.stub.Wait(request)
            return bool(response.success)
        except grpc.RpcError as e:
            code = e.code()
            if code == grpc.StatusCode.DEADLINE_EXCEEDED:
                return False
            logger.exception("Task.done() RPC failed for task <%s>", self.task_tuple())
            raise Unavailable(str(e)) from e

import time
import grpc
import logging
import concurrent.futures
import threading
import numpy as np
from dataclasses import dataclass, field

from generated import parameter_server_pb2_grpc as ps_pb2_grpc
from generated import parameter_server_pb2 as ps_pb2
from exceptions import ParameterServerError, DependencyFailed, InvalidArgument, NotOwner
from types_ps import TaskTuple
from task import Task


@dataclass
class ServerTask:
    is_push: bool = False
    event: threading.Event = field(default_factory=threading.Event)
    done: bool = False
    error: ps_pb2.Error | None = None
    keys: list[int] = field(default_factory=list)
    weights: list[float] = field(default_factory=list)
    dependencies: set[TaskTuple] = field(default_factory=set)

logger = logging.getLogger(__name__)

class ParameterServerServicer(ps_pb2_grpc.ParameterServerServiceServicer):
    def __init__(
            self,
            uid: int,
            width: int = 1,
            learning_rate: float = 1.0,
            key_range: range | None = None,
            max_workers: int = 16
        ):
        if width < 1:
            raise ValueError("The width must be >= 1.")

        self.uid = uid

        # Model Store
        self.weights = {}
        self.width = width
        self.key_range = key_range
        self.lock = threading.Lock()

        # Tasks Store
        self.tasks = {} # (WorkerId, uint64) : ServerTask
        self.task_lock = threading.Lock()

        self.update_rule = lambda w, g: w - learning_rate * g
        self.executor = concurrent.futures.ThreadPoolExecutor(max_workers)

    # Update Rule
    def _set_update_rule(self, rule):
        with self.lock:
            self.update_rule = rule

    # Update Owned Keys
    def _set_owned_keys(self, key_range: range | None):
        with self.lock:
            self.key_range = key_range

    def _get_target_keys(self, target: ps_pb2.Target) -> list[int]:
        if target.HasField("key_range"):
            return list(range(int(target.key_range.begin.value), int(target.key_range.end.value)))
        elif target.HasField("key_list"):
            return [int(k.value) for k in target.key_list.keys]
        else:
            raise InvalidArgument("Invalid target in request.")

    def _check_keys_ownership(self, keys: list[int]):
        key_range = self.key_range
        if key_range is None:
            return

        if any(key not in key_range for key in keys):
            raise NotOwner(key_range)

    def _register_task(self, task_id: TaskTuple, is_push: bool = False) -> tuple[ServerTask, bool]:
        with self.task_lock:
            if existing_task := self.tasks.get(task_id):
                return existing_task, False

            task = ServerTask(is_push)
            self.tasks[task_id] = task
            return task, True

    def _process_dependencies(
            self,
            parent_task: ServerTask,
            parent_task_id: TaskTuple,
            opts: ps_pb2.CallOptions
        ):
            if not opts:
                return

            dependencies = opts.dependencies

            if not dependencies:
                return

            for dependency in dependencies:
                task_id = Task.get_task_tuple(dependency)

                with self.task_lock:
                    dep_task = self.tasks.get(task_id)

                if not dep_task:
                    raise DependencyFailed(parent_task_id, task_id, missing=True)

                parent_task.dependencies.add(task_id)
                dep_task.event.wait()

                with self.task_lock:
                    if dep_task.error:
                        raise DependencyFailed(parent_task_id, task_id)

    # Push
    def _execute_push(self, request: ps_pb2.PushRequest, task_id: TaskTuple, task: ServerTask):
        try:
            self._process_dependencies(task, task_id, request.opts)
            keys = self._get_target_keys(request.target)
            self._check_keys_ownership(keys)

            width = self.width
            values = np.array(request.values, dtype=np.float64)

            target_length = len(keys) * width
            values_length = len(values)
            if values_length != target_length:
                raise InvalidArgument(f"Invalid values length {values_length}; expected {target_length}.")

            with self.lock:
                for idx, key in enumerate(keys):
                    gradient = values[idx * width : (idx + 1) * width]

                    if key not in self.weights:
                        self.weights[key] = np.zeros(width, dtype=np.float64)

                    self.weights[key] = self.update_rule(self.weights[key], gradient)

            with self.task_lock:
                task.keys = keys
                task.done = True
                task.event.set()
        except ParameterServerError as pse:
            logger.exception("Push failed for task_id <%s>", task_id)
            with self.task_lock:
                task.error = ps_pb2.Error(code=pse.code, msg=pse.message)
                task.done = True
                task.event.set()
        except Exception as e:
            logger.exception("Push failed for task_id <%s>", task_id)
            with self.task_lock:
                task.error = ps_pb2.Error(code="UNHANDLED", msg=str(e))
                task.done = True
                task.event.set()

    def Push(self, request: ps_pb2.PushRequest, context) -> ps_pb2.TaskHandle:
        task_id = Task.get_task_tuple(request.task_id)
        task, is_new_task = self._register_task(task_id, is_push=True)

        if is_new_task:
            self.executor.submit(self._execute_push, request, task_id, task)

        return ps_pb2.TaskHandle(task_id=request.task_id)

    # Pull
    def _execute_pull(self, request: ps_pb2.PullRequest, task_id: TaskTuple, task: ServerTask):
        try:
            self._process_dependencies(task, task_id, request.opts)
            keys = self._get_target_keys(request.target)

            pulled_data = []

            with self.lock:
                for key in keys:
                    value = self.weights.get(key)
                    if value is not None:
                        weight = value
                    else:
                        weight = np.zeros(self.width, dtype=np.float64)

                    pulled_data.extend(weight.tolist())

            with self.task_lock:
                task.keys = keys
                task.weights = [float(x) for x in pulled_data]
                task.done = True
                task.event.set()

        except ParameterServerError as pse:
            logger.exception("Pull failed for task_id <%s>", task_id)
            with self.task_lock:
                task.error = ps_pb2.Error(code=pse.code, msg=pse.message)
                task.done = True
                task.event.set()
        except Exception as e:
            logger.exception("Pull failed for task_id <%s>", task_id)
            with self.task_lock:
                task.error = ps_pb2.Error(code="UNHANDLED", msg=str(e))
                task.done = True
                task.event.set()

    def Pull(self, request: ps_pb2.PullRequest, context) -> ps_pb2.TaskHandle:
        task_id = Task.get_task_tuple(request.task_id)
        task, is_new_task = self._register_task(task_id)
        
        if is_new_task:
            self.executor.submit(self._execute_pull, request, task_id, task)

        # Immediate Handle
        return ps_pb2.TaskHandle(task_id=request.task_id)

    # Wait
    def Wait(self, request: ps_pb2.WaitRequest, context) -> ps_pb2.TaskResult:
        task_id = Task.get_task_tuple(request.task_id)
        # timeout_s = request.timeout_ms / 1000.0 if request.timeout_ms > 0 else None

        timeout_ms = request.timeout_ms
        deadline = (
            time.monotonic() + (timeout_ms / 1000.0)
            if timeout_ms and timeout_ms > 0
            else None
        )

        with self.task_lock:
            task = self.tasks.get(task_id)

        if not task:
            context.abort(grpc.StatusCode.NOT_FOUND, f"Task not found for {task_id}")

        remaining = None if deadline is None else max(0.0, deadline - time.monotonic())
        is_completed = task.event.wait(timeout=remaining)

        with self.task_lock:
            if not is_completed or not task.done:
                return ps_pb2.TaskResult(
                    task_id=request.task_id,
                    success=False,
                    error=ps_pb2.Error(
                        code="TIMEOUT",
                        msg=f"Timed out waiting for task {task_id}"
                    )
                )

            if task.error:
                return ps_pb2.TaskResult(
                    task_id=request.task_id,
                    success=False,
                    error=task.error,
                )

            if task.is_push:
                return ps_pb2.TaskResult(
                    task_id=request.task_id,
                    success=True,
                    ack=ps_pb2.Ack(
                        clock=[
                            ps_pb2.Clock(
                                worker_id=ps_pb2.WorkerId(uid=self.uid),
                                value=self.uid,
                            )
                        ] # TODO: Remember to finish this for the vector clock upgrade
                    )
                )

            return ps_pb2.TaskResult(
                task_id=request.task_id,
                success=True,
                values=ps_pb2.Values(
                    keys=task.keys,
                    data=task.weights,
                    width=self.width,
                )
            )

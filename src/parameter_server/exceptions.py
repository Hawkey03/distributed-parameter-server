from types_ps import TaskTuple


class ParameterServerError(Exception):
    code: str = "PS_ERROR"

    def __init__(self, message: str):
        self.message = message
        super().__init__(f"{self.code}: {message}")

class InvalidArgument(ParameterServerError):
    code = "INVALID_ARGUMENT"

    def __init__(self, message: str):
        super().__init__(message)

class NotOwner(ParameterServerError):
    code = "NOT_OWNER"

    def __init__(self, key_range: range | None = None, custom_message: str | None = None):
        if custom_message is not None:
            message = custom_message
        elif key_range is not None:
            message = (f"Target keys out of owned range [{key_range.start}, {key_range.stop})")
        else:
            message = "Target keys not owned by this server"
        super().__init__(message)

class DependencyFailed(ParameterServerError):
    code = "DEPENDENCY_FAILED"

    def __init__(self, task: TaskTuple, dependency: TaskTuple, missing: bool = False, issue: str | None = None):
        if issue is not None:
            message = issue
        elif missing:
            message = f"Task {task} aborted due to missing dependency {dependency}"
        else:
            message = f"Task {task} aborted due to failed dependency {dependency}"
        super().__init__(message)

class Unavailable(ParameterServerError):
    code = "UNAVAILABLE"

    def __init__(self, message: str = "Server is unavailable"):
        super().__init__(message)

class TimeoutError(ParameterServerError):
    code = "TIMEOUT"

    def __init__(self, message: str = "Timed out waiting for task completion"):
        super().__init__(message)

def get_ps_error_from_code(code: str, message: str) -> ParameterServerError:
    norm_code = (code or "").upper()
    if norm_code == InvalidArgument.code:
        return InvalidArgument(message)
    if norm_code == NotOwner.code:
        return NotOwner(custom_message=message)
    if norm_code == DependencyFailed.code:
        return DependencyFailed(task=None, dependency=None, issue=message)
    if norm_code == TimeoutError.code:
        return TimeoutError(message)
    if norm_code == Unavailable.code:
        return Unavailable(message)
    return ParameterServerError(message, code=norm_code or "TASK_FAILED")

from types_ps import TaskTuple


class ParameterServerError(Exception):
    code: str = "PS_ERROR"

    def __init__(self, message: str):
        self.message = message
        super().__init__(f"[{self.code}] {message}")

class InvalidArgument(ParameterServerError):
    code = "INVALID_ARGUMENT"

    def __init__(self, value: int, target: int):
        super().__init__(f"Invalid values length {value}; expected {target}.")

class NotOwner(ParameterServerError):
    code = "NOT_OWNER"

    def __init__(self, key_range: range):
        super().__init__(f"Target keys out of range [{key_range.start}, {key_range.stop}).")

class DependencyFailed(ParameterServerError):
    code = "DEPENDENCY_FAILED"

    def __init__(self, task: TaskTuple, dependency: TaskTuple | None = None):
        if dependency is not None:
            msg = f"A dependency failed for <{task}>: <{dependency}>"
        else:
            msg = f"Unknown dependency for <{task}>: <{dependency}>"
        super().__init__(msg)

class Unavailable(ParameterServerError):
    code = "UNAVAILABLE"

    def __init__(self, message: str):
        super().__init__(message)

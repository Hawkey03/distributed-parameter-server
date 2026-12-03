from dataclasses import dataclass


TaskTuple = tuple[int, int]

@dataclass
class Values:
    keys: list[int]
    data: list[float]
    width: int

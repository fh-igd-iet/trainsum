import cupy as cp
from cupy.typing import NDArray
from .trainsum import TrainSum

trainsum = TrainSum[cp.typing.NDArray](cp)

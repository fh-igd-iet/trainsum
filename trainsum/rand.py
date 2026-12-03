from copy import deepcopy
from typing import Literal
from array_api_compat import is_numpy_namespace, is_cupy_namespace, is_torch_namespace

from .backend import ArrayLike, ArrayNamespace
from .trainbase import TrainBase
from .trainshape import TrainShape

def rand[T: ArrayLike](
    xp: ArrayNamespace[T],
    shape: TrainShape,
    max_rank: int,
    mode: Literal["normal", "uniform"] = "uniform"
    ) -> TrainBase[T]:

    shape = deepcopy(shape)
    shape.ranks = max_rank

    rand_vals = None
    if is_numpy_namespace(xp) or is_cupy_namespace(xp):
        if mode == "normal":
            rand_vals = xp.random.randn         # type: ignore
        else:
            rand_vals = xp.random.rand          # type: ignore
    if is_torch_namespace(xp):
        if mode == "normal":
            rand_vals = xp.randn                # type: ignore
        else:
            rand_vals = xp.rand                 # type: ignore
    if rand_vals is None:
        raise ValueError(f"Unsupported array namespace: {xp}")

    cores = []
    for i in range(len(shape)):
        core = rand_vals(*shape.core_shape(i))
        if mode == "uniform":
            core -= 0.5
        cores.append(core)

    return TrainBase(shape, cores, copy_data=False)

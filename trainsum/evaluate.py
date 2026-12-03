from typing import Callable, overload

from .backend import ArrayLike, namespace_of_arrays, ArrayNamespace
from .options import get_options, OptionType
from .trainshape import TrainShape
from .trainbase import TrainBase
from .evaluationexpression import EvaluationExpression as _EvaluationExpression

from .utils import arrays_to_train, einsum_shapes, symbol_generator

class EvaluateExpression[T: ArrayLike]:
    _expr: Callable

    def __init__(
        self,
        xp: ArrayNamespace[T],
        eq: str,
        *ops: tuple[int,...] | TrainShape,
    ) -> None:
        opts = get_options(xp, OptionType.EVALUATE)
        self._shapes = einsum_shapes(eq, *ops)
        self._expr = _EvaluationExpression(
            eq, *self._shapes, chunk_size=opts.chunk_size, optimizer=opts.optimizer
        )

    def __call__(
        self,
        idxs: T,
        *ops: T | TrainBase[T],
    ) -> T:
        nops = arrays_to_train(ops, self._shapes)
        return self._expr(idxs, *nops)


def evaluate[T: ArrayLike](idxs: T, *trains: TrainBase[T], eq: str = "") -> T:
    if eq == "":
        sgen = symbol_generator()
        chars = "".join(next(sgen) for _ in range(len(trains[0].shape.dims)))
        eq = f"{chars}->{chars}"
    xp = namespace_of_arrays(idxs)
    shapes = [train.shape for train in trains]
    expr = EvaluateExpression(xp, eq, *shapes)
    return expr(idxs, *trains)

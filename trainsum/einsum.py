from types import NoneType
from typing import Callable, Sequence

from .backend import ArrayLike, ArrayNamespace
from .einsumexpression import EinsumExpression as _EinsumExpression
from .options import (
    DecompositionOptions,
    ExactOptions,
    NormationOptions,
    OptionType,
    SketchingOptions,
    VariationalOptions,
    get_options,
)
from .trainbase import TrainBase
from .trainshape import TrainShape
from .utils import arrays_to_train, namespace_of_trains, einsum_shapes


class EinsumExpression[T: ArrayLike]:
    _expr: Callable
    _shapes: Sequence[TrainShape]

    result_shape: None | TrainShape

    def __init__(
        self,
        xp: ArrayNamespace[T],
        eq: str,
        *ops: tuple[int,...] | TrainShape,
        result_shape: NoneType | TrainShape = None,
    ) -> None:
        opts = get_options(xp, OptionType.EINSUM)
        self._shapes = einsum_shapes(eq, *ops)
        if isinstance(opts, ExactOptions):
            self._expr = _EinsumExpression(
                eq, *self._shapes, method="exact",
                optimizer=opts.optimizer,
            )
        elif isinstance(opts, VariationalOptions):
            self._expr = _EinsumExpression(
                eq,
                *self._shapes,
                method="variational",
                decomposition=opts.decomposition,
                strategy=opts.strategy,
                optimizer=opts.optimizer,
                result_shape=result_shape,
            )
        elif isinstance(opts, DecompositionOptions):
            self._expr = _EinsumExpression(
                eq,
                *self._shapes,
                method="decomposition",
                decomposition=opts.decomposition,
                strategy=opts.strategy,
                optimizer=opts.optimizer,
                result_shape=result_shape,
                direction=opts.direction,
            )
        elif isinstance(opts, NormationOptions):
            self._expr = _EinsumExpression(
                eq,
                *self._shapes,
                method="normation",
                decomposition=opts.decomposition,
                optimizer=opts.optimizer,
                normation_max_rank=opts.max_rank,
                normation_cutoff=opts.cutoff,
                direction=opts.direction,
            )
        elif isinstance(opts, SketchingOptions):
            self._expr = _EinsumExpression(
                eq,
                *self._shapes,
                method="sketching",
                optimizer=opts.optimizer,
                result_shape=result_shape,
                sketch_stack_size=opts.stack_size,
                sketch_rank=opts.rank,
                sketch_seed=opts.seed,
                sketch_random_distribution=opts.random_distribution,
                sketch_mode=opts.mode,
                direction=opts.direction,
            )
        else:
            raise RuntimeError("Invalid options type.")
        self.result_shape = self._expr.result_shape

    def __call__(
        self,
        *ops: T | TrainBase[T],
    ) -> TrainBase[T]:
        nops = arrays_to_train(ops, self._shapes)
        return self._expr(*nops)


def einsum[T: ArrayLike](
    eq: str,
    *ops: TrainBase[T],
    result_shape: NoneType | TrainShape = None,
) -> TrainBase[T]:
    xp = namespace_of_trains(*ops)
    expr = EinsumExpression(
        xp, eq, *[op.shape for op in ops], result_shape=result_shape
    )
    return expr(*ops)


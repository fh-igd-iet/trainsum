from typing import Generator, Sequence
from copy import deepcopy
from sys import maxsize

from .backend import ArrayLike
from .localrange import LocalRange
from .trainshape import TrainShape
from .trainbase import TrainBase
from .einsumcontraction import EinsumContraction
from .sweepingstrategy import SweepingStrategy
from .contractor import OptimizeKind, DEFAULT_OPTIMIZER
from .einsumequation import EinsumEquation
from .rectangularmapgenerator import RectangularMapGenerator
from .generatorcallabletype import GeneratorCallableType
from .utils import einsum_shapes, arrays_to_train
from .implicitmatrix import ImplicitMatrix


class LinearMap[T: ArrayLike]:
    optimizer: OptimizeKind
    _ops: Sequence[TrainBase]
    _explicit: bool

    @property
    def result(self) -> TrainShape:
        return self._map_gen.result_shape

    def __init__(
        self,
        eq: str,
        *ops: TrainShape | T | TrainBase[T],
        optimizer: OptimizeKind = DEFAULT_OPTIMIZER,
        explicit: bool = False,
    ) -> None:
        self.optimizer = deepcopy(optimizer)
        self._explicit = explicit
        nops = self._convert_ops(eq, *ops)
        self._ops, self._map_gen = self._get_map_gen(eq, *nops)

    def __call__(
        self, left: TrainBase[T], guess: TrainBase[T], expr: bool = False
    ) -> Generator[
        ImplicitMatrix[T],
        tuple[LocalRange, LocalRange, GeneratorCallableType],
    ]:
        return self._map_gen(left, *self._ops, guess, expr=expr)

    def calc_expressions(
        self, strat: SweepingStrategy, guess: TrainShape | TrainBase
    ) -> None:
        guess_shape = guess if isinstance(guess, TrainShape) else guess.shape
        self._map_gen.calc_expressions(
            strat, *[op.shape for op in self._ops], guess_shape
        )

    def _get_map_gen(
        self, eq: str, *ops: TrainShape | TrainBase[T]
    ) -> tuple[Sequence[TrainBase], RectangularMapGenerator]:
        idx = self._ref_idx(*ops)
        ops_, guess = self._split_ops(idx, *ops)

        tmp = eq.split("->")
        op_strs = tmp[0].split(",")
        guess_str = op_strs.pop(idx)
        eq = ",".join(op_strs) + f",{guess_str}->{tmp[1]}"

        einsum_eq = EinsumEquation(eq, *[op.shape for op in ops_], guess)
        contr = EinsumContraction(einsum_eq)
        target = len(ops_)
        return ops_, RectangularMapGenerator(
            contr,
            target,
            optimizer=self.optimizer,
            dense_middle_max_bytes=maxsize if self._explicit else 0,
        )

    def _split_ops(
        self, idx: int, *ops: TrainShape | TrainBase
    ) -> tuple[list[TrainBase], TrainShape]:
        ops_ = list(deepcopy(op) for op in ops)
        ref = ops_.pop(idx)
        return ops_, ref  # type: ignore

    def _ref_idx(self, *ops: TrainShape | TrainBase[T]) -> int:
        idx = -1
        for i, op in enumerate(ops):
            if isinstance(op, TrainShape):
                idx = i
                break
        if idx == -1 or sum(isinstance(op, TrainShape) for op in ops) != 1:
            raise ValueError("One of the operands must be a TrainShape.")
        return idx

    def _convert_ops(self, equation: str, *ops: TrainShape | T | TrainBase[T]) -> list[TrainBase[T] | TrainShape]:
        shapes = [op if isinstance(op, TrainShape) else op.shape for op in ops]
        shapes = einsum_shapes(equation, *shapes)
        ops_ = []
        for shape, op in zip(shapes, ops):
            if isinstance(op, (TrainShape, TrainBase)):
                ops_.append(op)
            else:
                ops_.append(arrays_to_train(op, shape))
        return ops_

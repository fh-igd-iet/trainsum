from collections import Counter
from dataclasses import dataclass
from math import prod
from typing import Sequence

import opt_einsum as oe

from .backend import ArrayLike, namespace_of_arrays
from .contractor import ArrayContractor, OptimizeKind, DEFAULT_OPTIMIZER
from .localcontraction import LocalContraction
from .trainbase import TrainBase
from .trainshape import TrainShape


class DenseLocalMatrixCache[T: ArrayLike]:
    """Optional bounded cache for a fully materialized local operator matrix."""

    def __init__(self, max_bytes: int = 0) -> None:
        if max_bytes < 0:
            raise ValueError("max_bytes must be non-negative")
        self.max_bytes = max_bytes

    def prepare(
        self,
        build,
        output_shape: Sequence[int],
        input_shape: Sequence[int],
        dtype: object,
    ) -> T | None:
        nbytes = prod(output_shape) * prod(input_shape) * getattr(dtype, "itemsize", 8)
        if nbytes > self.max_bytes:
            return None
        matrix = build()
        xp = namespace_of_arrays(matrix)
        return xp.reshape(matrix, (prod(output_shape), prod(input_shape)))


@dataclass(frozen=True)
class _MiddleFactor[T: ArrayLike]:
    contractor: ArrayContractor
    output_labels: str
    train_core_idxs: tuple[tuple[int, int], ...]
    output_shape: tuple[int, ...]
    output_bytes: int
    peak_bytes: int
    cost: float

    def evaluate(
        self,
        ops: Sequence[TrainBase[T]],
        idx_map: dict[int, int],
    ) -> T:
        values = [
            ops[idx_map[train_idx]].data[core_idx]
            for train_idx, core_idx in self.train_core_idxs
            if train_idx in idx_map
        ]
        return self.contractor(*values)


@dataclass(frozen=True)
class MiddlePlan[T: ArrayLike]:
    factors: tuple[_MiddleFactor[T], ...]
    stored_bytes: int
    peak_bytes: int
    cost: float

    def evaluate(
        self,
        ops: Sequence[TrainBase[T]],
        idx_map: dict[int, int],
    ) -> tuple[T, ...]:
        return tuple(factor.evaluate(ops, idx_map) for factor in self.factors)


class MiddleEnvironment[T: ArrayLike]:
    """Budgeted factorization of the fixed-core bridge between local windows."""

    def __init__(
        self,
        max_bytes: int = 64 * 1024 * 1024,
        optimizer: OptimizeKind = DEFAULT_OPTIMIZER,
    ) -> None:
        if max_bytes < 0:
            raise ValueError("max_bytes must be non-negative")
        self.max_bytes = max_bytes
        self.optimizer = optimizer

    def plan(
        self,
        contractions: Sequence[LocalContraction],
        shapes: Sequence[TrainShape | TrainBase[T]],
        excluded: set[tuple[int, int]],
        itemsize: int,
    ) -> MiddlePlan[T] | None:
        """Choose the lowest-cost equal-width partition within the memory budget.

        Each factor contracts a contiguous group of local contractions and leaves
        only indices occurring once within that group open. The peak estimate
        includes all stored factors plus the largest factor-contraction workspace.
        """
        if itemsize <= 0:
            raise ValueError("itemsize must be positive")
        if not contractions or not any(
            (train_idx, core_idx) not in excluded
            for contraction in contractions
            for train_idx, core_idx in zip(
                contraction.train_idxs, contraction.core_idxs
            )
        ):
            return None

        count = len(contractions)
        candidates: list[MiddlePlan[T]] = []
        for nsegments in range(1, count + 1):
            factors = self._partition_factors(
                contractions, nsegments, shapes, excluded, itemsize
            )
            if not factors:
                continue
            stored = sum(factor.output_bytes for factor in factors)
            workspace = max(factor.peak_bytes for factor in factors)
            peak = stored + workspace
            if peak <= self.max_bytes:
                candidates.append(
                    MiddlePlan(
                        tuple(factors),
                        stored,
                        peak,
                        sum(factor.cost for factor in factors),
                    )
                )
        if not candidates:
            return None
        return min(candidates, key=lambda candidate: candidate.cost)

    def _partition_factors(
        self,
        contractions: Sequence[LocalContraction],
        nsegments: int,
        shapes: Sequence[TrainShape | TrainBase[T]],
        excluded: set[tuple[int, int]],
        itemsize: int,
    ) -> tuple[_MiddleFactor[T], ...]:
        count = len(contractions)
        factors = []
        for segment in range(nsegments):
            begin = segment * count // nsegments
            end = (segment + 1) * count // nsegments
            factor = self._factor(
                contractions[begin:end], shapes, excluded, itemsize
            )
            if factor is not None:
                factors.append(factor)
        return tuple(factors)

    def _factor(
        self,
        contractions: Sequence[LocalContraction],
        shapes: Sequence[TrainShape | TrainBase[T]],
        excluded: set[tuple[int, int]],
        itemsize: int,
    ) -> _MiddleFactor[T] | None:
        labels: list[str] = []
        core_refs: list[tuple[int, int]] = []
        core_shapes: list[tuple[int, ...]] = []
        for contraction in contractions:
            for train_idx, core_idx, operand in zip(
                contraction.train_idxs, contraction.core_idxs, contraction.operands
            ):
                if (train_idx, core_idx) in excluded:
                    continue
                shape = shapes[train_idx]
                if isinstance(shape, TrainBase):
                    core_shape = tuple(shape.data[core_idx].shape)
                else:
                    core_shape = tuple(shape.core_shape(core_idx))
                labels.append(str(operand))
                core_refs.append((train_idx, core_idx))
                core_shapes.append(core_shape)
        if not labels:
            return None

        counts = Counter(char for label in labels for char in label)
        output = "".join(
            dict.fromkeys(
                char for label in labels for char in label if counts[char] == 1
            )
        )
        sizes = {
            char: size
            for label, shape in zip(labels, core_shapes)
            for char, size in zip(label, shape)
        }
        output_shape = tuple(sizes[char] for char in output)
        equation = ",".join(labels) + "->" + output
        _, path_info = oe.contract_path(
            equation,
            *core_shapes,
            shapes=True,
            optimize=self.optimizer,
        )
        contractor = ArrayContractor(
            equation, *core_shapes, optimizer=self.optimizer
        )
        return _MiddleFactor(
            contractor,
            output,
            tuple(core_refs),
            output_shape,
            prod(output_shape) * itemsize,
            int(path_info.largest_intermediate) * itemsize,
            float(path_info.opt_cost),
        )

from typing import Sequence
from abc import ABC, abstractmethod
from copy import deepcopy
from itertools import product

from .backend import ArrayNamespace, ArrayLike
from .dimension import Dimension

class IntegerEquation(ABC):
    @property
    def dims(self) -> tuple[Dimension, ...]: ...

    @property
    def evaluated(self) -> tuple[tuple[None | int, ...], ...]: ...
    @evaluated.setter
    def evaluated(self, value: tuple[tuple[None | int, ...], ...]): ...

    @property
    def ndim(self) -> int:
        return len(self.dims)

    @abstractmethod
    def __hash__(self) -> int: ...

    @abstractmethod
    def __eq__(self, other: object) -> bool: ...

    @abstractmethod
    def has_solution(self) -> bool: ...

    @abstractmethod
    def to_tensor[T: ArrayLike](self, xp: ArrayNamespace[T]) -> T: ...

    @abstractmethod
    def inner(self, other: IntegerEquation) -> float: ...

    def tensor_shape(self) -> tuple[int, ...]:
        shape = []
        for dim, evaled in zip(self.dims, self.evaluated):
            for i, val in enumerate(evaled):
                if val is None:
                    shape.append(dim[i].base)
        return tuple(shape)

    def factorize(
        self,
        *idxs: Sequence[int],
    ) -> tuple[Sequence[Sequence[int]], Sequence[IntegerEquation]]:
        if len(idxs) != self.ndim:
            raise ValueError("Number of indices must match the number of dimensions.")
        for idx in idxs:
            if isinstance(idx, tuple) and len(idx) != len(set(idx)):
                raise ValueError("Indices in a tuple must be unique.")

        selected = [
            (dim_idx, digit_idx)
            for dim_idx, idx in enumerate(idxs)
            for digit_idx in idx
        ]
        if not selected:
            raise ValueError("No indices provided for factorization.")

        choices = [
            range(self.dims[dim_idx][digit_idx].base)
            if self.evaluated[dim_idx][digit_idx] is None
            else range(1)
            for dim_idx, digit_idx in selected
        ]

        pos = []
        eqs = []
        for values in product(*choices):
            neq = deepcopy(self)
            evaled = list(list(ev) for ev in neq.evaluated)
            position = []
            for (dim_idx, digit_idx), value in zip(selected, values):
                fixed = self.evaluated[dim_idx][digit_idx]
                position.append(value if fixed is None else fixed)
                if fixed is None:
                    evaled[dim_idx][digit_idx] = value
            neq.evaluated = tuple(tuple(ev) for ev in evaled)

            if neq.has_solution():
                eqs.append(neq)
                pos.append(position)
        return pos, eqs

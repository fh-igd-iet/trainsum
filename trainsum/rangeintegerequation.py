from typing import Sequence
from math import prod
from functools import lru_cache

from .backend import ArrayNamespace, ArrayLike, default_ftype
from .dimension import Dimension
from .integerequation import IntegerEquation

class RangeIntegerEquation(IntegerEquation):
    """
    Range integer equation: :math:`l_i \\leq x_i \\leq u_i`. :math:`x_i` are the dimensions, :math:`l_i` and
    :math:`u_i` are the lower and upper bounds for the dimensions, respectively.
    """

    _dims: tuple[Dimension, ...]
    _evaluated: tuple[tuple[None | int, ...], ...]
    _lower : tuple[int, ...]
    _upper : tuple[int, ...]

    _solvable: bool
    _upper_solutions: list[int]
    _lower_solutions: list[int]
    _hash_val: int
    _eq_val: tuple[tuple[Dimension, ...], tuple[tuple[None | int, ...], ...], tuple[int, ...], tuple[int, ...]]


    #: Tuple of dimensions involved in the equation.
    @property
    def dims(self) -> tuple[Dimension, ...]:
        return self._dims
    
    #: Tuple of coefficients corresponding to each dimension.
    @property
    def evaluated(self) -> tuple[tuple[None | int, ...], ...]:
        return self._evaluated
    @evaluated.setter
    def evaluated(self, value: tuple[tuple[None | int, ...], ...]):
        self._evaluated = value
        self._solve(True)

    #: Tuple of lower bounds for each dimension.
    @property
    def lower(self) -> tuple[int, ...]:
        return self._lower
    
    #: Tuple of upper bounds for each dimension.
    @property
    def upper(self) -> tuple[int, ...]:
        return self._upper

    def __init__(
            self,
            dims: tuple[Dimension, ...],
            lower: tuple[int, ...],
            upper: tuple[int, ...]):
        if len(lower) != len(dims) or len(upper) != len(dims):
            raise ValueError("Number of bounds must match the number of dimensions.")
        self._dims = dims
        self._lower = lower
        self._upper = upper
        tmp = []
        for dim in dims:
            tmp.append(tuple(None for _ in range(len(dim))))
        self._evaluated = tuple(tuple(ev) for ev in tmp)

    def __hash__(self) -> int:
        self._solve(False)
        return self._hash_val

    def __eq__(self, other: object) -> bool:
        self._solve(False)
        if not isinstance(other, RangeIntegerEquation):
            return False
        if self._eq_val != other._eq_val:
            return False
        for i in range(self.ndim):
            if self._lower_solutions[i] != other._lower_solutions[i]\
            or self._upper_solutions[i] != other._upper_solutions[i]:
                return False
        return True

    def inner(self, other: IntegerEquation) -> float:
        """
        Calculates the inner product between this equation and another range integer equation.
        """
        if not isinstance(other, RangeIntegerEquation):
            return 0.0
        self._solve(False)
        other._solve(False)

        numel = []
        for i in range(self.ndim):
            min_idx = max(self._lower_solutions[i], other._lower_solutions[i])
            max_idx = min(self._upper_solutions[i], other._upper_solutions[i])
            if max_idx - min_idx + 1 <= 0:
                return 0.0
            numel.append(max_idx - min_idx + 1)
        return float(prod(numel))

    def has_solution(self) -> bool:
        """
        Determines whether the integer equation has a solution given the current evaluated values.
        """
        self._solve(False)
        return self._solvable

    def to_tensor[T: ArrayLike](self, xp: ArrayNamespace[T]) -> T:
        """
        Returns a tensor representation of the integer equation, where the shape of the tensor corresponds to the
        dimensions of the equation, and the values are 1.0 for indices that satisfy the equation and 0.0 for indices that do not.
        """
        shape = []
        for i in range(self.ndim):
            for j, val in enumerate(self.evaluated[i]):
                if val is None:
                    shape.append(self.dims[i][j].base)
        tn = xp.ones(shape, dtype=int)
        idx = 0
        for i in range(self.ndim):
            tmp = xp.zeros(shape, dtype=int)
            for j, val in enumerate(self.evaluated[i]):
                if val is not None:
                    tmp += self.dims[i][j].factor * val
                    continue
                idxs = xp.arange(self.dims[i][j].base)
                cut = [None] * idx + [slice(None)] + [None] * (len(shape) - idx - 1)
                tmp += self.dims[i][j].factor * idxs[*cut,...]
                idx += 1
            tn *= (tmp >= self.lower[i]) & (tmp < self.upper[i])
        tn = xp.astype(tn, default_ftype(xp))
        return tn

    def tensor_shape(self) -> tuple[int, ...]:
        """
        Returns the shape that to_tensor will product.
        """
        return super().tensor_shape()

    def factorize(
            self, *idxs: Sequence[int],
            ) -> tuple[Sequence[Sequence[int]], Sequence[IntegerEquation]]:
        """
        Factorizes the integer equation into sub-equations based on the provided indices. Each index tuple corresponds
        to a dimension and specifies which digits of that dimension to factorize over. The method returns a tuple containing two
        lists: the first list contains the indices for each dimension that were used for factorization, and the second list contains
        the resulting sub-equations after factorization.
        """
        return super().factorize(*idxs)


    def _solve(self, force: bool) -> None:
        if not force and hasattr(self, "_solvable"):
            return
        self._solvable = True
        self._upper_solutions = []
        self._lower_solutions = []
        for i in range(self.ndim):
            solvable, lower, upper = self._upper_lower(i)
            self._solvable = self._solvable and solvable
            self._lower_solutions.append(self._to_idx(i, lower))
            self._upper_solutions.append(self._to_idx(i, upper))

        self._eq_val = (self.dims, self._get_evaled(), *self._target_bounds())
        self._hash_val = hash(self._eq_val)

    def _target_bounds(self) -> tuple[tuple[int, ...], tuple[int, ...]]:
        lower = []
        upper = []
        for i, (dim, evaled) in enumerate(zip(self.dims, self.evaluated)):
            low, up = self.lower[i], self.upper[i]
            for digit, ev in zip(dim, evaled):
                if ev is None:
                    continue
                low -= digit.factor * ev
                up -= digit.factor * ev
            lower.append(max(0, low))
            upper.append(min(0, up))
        return tuple(lower), tuple(upper)

    def _to_idx(self, dim_idx: int, vals: Sequence[int]) -> int:
        bases = [digit.base for digit, ev in zip(self.dims[dim_idx], self.evaluated[dim_idx]) if ev is None]
        tmp = 1
        num = 0
        for base, val in zip(bases[::-1], vals[::-1]):
            num += val*tmp
            tmp *= base
        return num

    def _upper_lower(self, idx: int) -> tuple[bool, list[int], list[int]]:
        dim, evaled = self.dims[idx], self.evaluated[idx]
        lower = max(0, self.lower[idx])
        upper = min(dim.size() - 1, self.upper[idx] - 1)
        if lower > upper:
            return False, [], []

        target_lower = [(lower // digit.factor) % digit.base for digit in dim]
        target_upper = [(upper // digit.factor) % digit.base for digit in dim]

        def find_extreme(minimize: bool) -> list[int] | None:
            @lru_cache(maxsize=None)
            def search(position: int, tight_lower: bool, tight_upper: bool):
                if position == len(dim):
                    return ()
                digit = dim[position]
                low = target_lower[position] if tight_lower else 0
                high = target_upper[position] if tight_upper else digit.base - 1
                if evaled[position] is not None:
                    choices = (evaled[position],)
                else:
                    choices = range(low, high + 1)
                    if not minimize:
                        choices = reversed(choices)
                for value in choices:
                    if value < low or value > high:
                        continue
                    suffix = search(
                        position + 1,
                        tight_lower and value == target_lower[position],
                        tight_upper and value == target_upper[position],
                    )
                    if suffix is not None:
                        return (value, *suffix)
                return None

            values = search(0, True, True)
            if values is None:
                return None
            return [
                value
                for value, evaluated in zip(values, evaled)
                if evaluated is None
            ]

        min_values = find_extreme(True)
        max_values = find_extreme(False)
        if min_values is None or max_values is None:
            return False, [], []
        return True, min_values, max_values

    def _get_evaled(self) -> tuple[tuple[bool, ...], ...]:
        evaled = []
        for ev in self.evaluated:
            evaled.append(tuple(val is None for val in ev))
        return tuple(evaled)

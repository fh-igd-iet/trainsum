from typing import Sequence, Literal
from itertools import product

from .backend import ArrayNamespace, ArrayLike, default_ftype
from .dimension import Dimension
from .integerequation import IntegerEquation
from .milpsolver import LinearExpression, MilpModel, MilpStatus, Solver, solve_milp, StandardSolver, StandardSolverArgs

class ModuloIntegerEquation(IntegerEquation):
    """
    Modulo integer equation: :math:`\\sum^N_i c_i x_i \\mod m = \\Delta`. :math:`c_i` are integer coefficients,
    :math:`x_i` are the dimensions, :math:`m` is the product of the sizes of the dimensions and :math:`\\Delta` is the right hand side.
    """

    _dims: tuple[Dimension, ...]
    _evaluated: tuple[tuple[None | int, ...], ...]
    _mods: tuple[int, ...]
    _rhs: int
    _method: Literal["dp", "ilp", "contiguous", "auto"]
    _solver: Solver

    _solvable: bool
    _offsets: tuple[int, ...]
    _hash_val: int
    _eq_val: tuple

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

    #: Tuple of moduli corresponding to each dimension.
    @property
    def mods(self) -> tuple[int, ...]:
        return self._mods

    #: Right-hand side constant of the equation.
    @property
    def rhs(self) -> int:
        return self._rhs

    def __init__(
            self,
            dims: tuple[Dimension, ...],
            mods: tuple[int, ...],
            rhs: int,
            solver: Solver = StandardSolver(**StandardSolverArgs),
            method: Literal["dp", "ilp", "contiguous", "auto"]= "auto"):
        if len(mods) != len(dims):
            raise ValueError(
                "Number of coefficients must match the number of dimensions."
            )
        if any(mod <= 0 for mod in mods):
            raise ValueError("moduli must be positive.")
        if rhs < 0 or rhs >= sum(mods) - len(mods) + 1:
            raise ValueError("rhs must be non-negative and less than the sum of moduli.")
        if any(mod > dim.size() for mod, dim in zip(mods, dims)):
            raise ValueError("moduli must be less than or equal to the size of the corresponding dimension.")
        self._dims = dims
        self._mods = mods
        self._rhs = rhs
        self._method = method
        self._solver = solver
        tmp = []
        for dim in dims:
            tmp.append(tuple(None for _ in range(len(dim))))
        self._evaluated = tuple(tuple(ev) for ev in tmp)

    def __hash__(self) -> int:
        self._solve(False)
        return self._hash_val

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ModuloIntegerEquation):
            return False
        elif (
            self.dims != other.dims
            or self._mods != other._mods
            or self._get_evaled() != other._get_evaled()
        ):
            return False

        self._solve(False)
        other._solve(False)
        if self._offsets == other._offsets and self._rhs == other._rhs:
            return True
        flag = self._continuous_equal(other)
        if flag is not None and self._method in ("contiguous", "auto"):
            return flag
        elif flag is None and self._method == "contiguous":
            raise ValueError("Continuous method cannot be used with non-contiguous evaluated values.")
        elif self._method == "dp":
            return self._dp_equal(other)
        elif self._method == "ilp":
            return self._ilp_equal(other)

        raise ValueError(f"Unknown method: {self._method}")


    def inner(self, other: IntegerEquation) -> float:
        """
        Calculates the inner product between this equation and another equation. The inner product is defined as
        1.0 if the two equations are identical, and 0.0 otherwise.
        """
        if self == other:
            return 1.0
        return 0.0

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
        tn = xp.zeros(shape, dtype=int)
        idx = 0
        for i in range(self.ndim):
            tmp = xp.zeros(shape, dtype=int)
            for j, val in enumerate(self.evaluated[i]):
                if val is not None:
                    tmp += self.dims[i][j].factor * val
                    continue
                idxs = xp.arange(self.dims[i][j].base)
                cut = [None] * idx + [slice(None)] + [None] * (len(shape) - idx - 1)
                tmp += (self.dims[i][j].factor * idxs[*cut,...])
                idx += 1
            tn += tmp % self._mods[i]
        tn = xp.astype(tn == self._rhs, default_ftype(xp))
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
        evaled = self._get_evaled()
        self._offsets = self._get_offsets()
        self._eq_val = (self.dims, evaled, self._mods)
        self._hash_val = hash(self._eq_val)

        flag = self._continuous_solvable()
        if flag is not None and self._method in ("contiguous", "auto"):
            self._solvable = flag
            return
        elif flag is None and self._method == "contiguous":
            raise ValueError("Continuous method cannot be used with non-contiguous evaluated values.")
        elif self._method == "dp" or self._method == "auto":
            self._solvable = self._dp_solution()
        elif self._method == "ilp":
            self._solvable = self._ilp_solution()

    def _continuous_equal(self, other: "ModuloIntegerEquation") -> None | bool:

        suffices = []
        for dim, evaled in zip(self.dims, self.evaluated):
            suffix_max = 0
            for digit, value in zip(dim, evaled):
                if value is None:
                    suffix_max += digit.factor * (digit.base - 1)
                elif suffix_max > 0: # non contiguous case
                    return None

            suffices.append(suffix_max)

        per_dim_intervals = []
        for maximum, mod, first_offset, second_offset in zip(
            suffices, self._mods, self._offsets, other._offsets
        ):
            length = min(maximum + 1, mod)
            boundaries = {0, length}
            for offset in (first_offset, second_offset):
                boundary = mod - offset % mod
                if 0 < boundary < length:
                    boundaries.add(boundary)
            ordered = sorted(boundaries)
            per_dim_intervals.append(
                list(zip(ordered[:-1], (end - 1 for end in ordered[1:])))
            )

        for source_intervals in product(*per_dim_intervals):
            lower_sum = 0
            upper_sum = 0
            first_shift = 0
            second_shift = 0
            for index, (low, high) in enumerate(source_intervals):
                first_residue = (low + self._offsets[index]) % self._mods[index]
                second_residue = (low + other._offsets[index]) % self._mods[index]
                first_shift += first_residue
                second_shift += second_residue
                upper_sum += high - low

            first_rhs = self._rhs - first_shift
            second_rhs = other._rhs - second_shift
            first_possible = lower_sum <= first_rhs <= upper_sum
            second_possible = lower_sum <= second_rhs <= upper_sum
            if first_possible != second_possible:
                return False
            if first_possible and upper_sum > 0 and first_rhs != second_rhs:
                return False

        return True


    def _dp_equal(
        self, other: "ModuloIntegerEquation"
    ) -> bool:
        first_offsets = self._get_offsets()
        second_offsets = other._get_offsets()

        reachable = {(0, 0)}

        for dim, mod, evaluated, first_off, second_off in zip(
            self.dims,
            self._mods,
            self.evaluated,
            first_offsets,
            second_offsets,
        ):
            residues = {0}
            for digit, value in zip(dim, evaluated):
                if value is None:
                    residues = {
                        (r + digit.factor * x) % mod
                        for r in residues
                        for x in range(digit.base)
                    }

            pairs = {
                ((r + first_off) % mod, (r + second_off) % mod)
                for r in residues
            }
            reachable = {
                (
                    min(a + x, self._rhs + 1),
                    min(b + y, other._rhs + 1),
                )
                for a, b in reachable
                for x, y in pairs
            }

        return all(
            (a == self._rhs) == (b == other._rhs)
            for a, b in reachable
        )

    def _ilp_equal(self, other: "ModuloIntegerEquation") -> bool:
        first_offsets = self._get_offsets()
        second_offsets = other._get_offsets()

        if (
            first_offsets == second_offsets
            and self._rhs == other._rhs
        ):
            return True

        problem = MilpModel()

        first_terms = []
        second_terms = []

        for i, (dim, mod, evaluated, first_off, second_off) in enumerate(
            zip(
                self.dims,
                self._mods,
                self.evaluated,
                first_offsets,
                second_offsets,
            )
        ):
            free_indices = [
                j for j, value in enumerate(evaluated) if value is None
            ]

            if not free_indices:
                first_terms.append(first_off)
                second_terms.append(second_off)
                continue

            # These variables represent the same tensor index in both equations.
            variables = {
                j: problem.add_variable(
                    f"x_{i}_{j}",
                    low=0,
                    high=dim[j].base - 1,
                )
                for j in free_indices
            }

            free_expr = sum((
                dim[j].factor * variables[j] for j in free_indices
            ), LinearExpression())
            free_max = sum(
                dim[j].factor * (dim[j].base - 1)
                for j in free_indices
            )

            for label, offset, terms in (
                ("first", first_off, first_terms),
                ("second", second_off, second_terms),
            ):
                quotient = problem.add_variable(
                    f"k_{label}_{i}",
                    low=0,
                    high=(offset + free_max) // mod,
                )
                residue = problem.add_variable(
                    f"r_{label}_{i}",
                    low=0,
                    high=mod - 1,
                )

                problem.add_constraint(free_expr + offset == mod * quotient + residue)
                terms.append(residue)

        first_sum = sum(first_terms, LinearExpression())
        second_sum = sum(second_terms, LinearExpression())
        max_sum = sum(mod - 1 for mod in self._mods)
        big_m = max_sum + 1
        indicators = []

        for label, residue_sum, rhs in (
            ("first", first_sum, self._rhs),
            ("second", second_sum, other._rhs),
        ):
            indicator = problem.add_variable(f"indicator_{label}", high=1)
            below = problem.add_variable(f"below_{label}", high=1)
            indicators.append(indicator)

            problem.add_constraint(residue_sum - rhs <= big_m * (1 - indicator))
            problem.add_constraint(rhs - residue_sum <= big_m * (1 - indicator))
            problem.add_constraint(
                residue_sum
                <= rhs - 1 + big_m * (1 - below) + big_m * indicator
            )
            problem.add_constraint(
                residue_sum
                >= rhs + 1 - big_m * below - big_m * indicator
            )

        problem.add_constraint(indicators[0] + indicators[1] == 1)
        return solve_milp(problem, self._solver) == MilpStatus.INFEASIBLE


    def _continuous_solvable(self) -> None | bool:
        intervals = []
        for dim, mod, evaled, offset in zip(
            self.dims, self._mods, self.evaluated, self._offsets
        ):
            suffix_max = 0
            for digit, value in zip(dim, evaled):
                if value is None:
                    suffix_max += digit.factor * (digit.base - 1)
                elif suffix_max > 0: # non contiguous case
                    return None

            if suffix_max + 1 >= mod:
                intervals.append([(0, mod - 1)])
            else:
                start = offset % mod
                end = start + suffix_max
                if end < mod:
                    intervals.append([(start, end)])
                else:
                    intervals.append([(0, end % mod), (start, mod - 1)])

        for intervals in product(*intervals):
            low_sum = sum(low for low, _ in intervals)
            high_sum = sum(high for _, high in intervals)
            if low_sum <= self._rhs <= high_sum:
                return True
        return False


    def _get_offsets(self) -> tuple[int,...]:
        offs = [0] * self.ndim
        for i, evaled in enumerate(self.evaluated):
            for j, val in enumerate(evaled):
                if val is not None:
                    offs[i] += self.dims[i][j].factor * val
            offs[i] = offs[i] % self._mods[i]
        return tuple(offs)

    def _get_evaled(self) -> tuple[tuple[bool, ...], ...]:
        evaled = []
        for ev in self.evaluated:
            evaled.append(tuple(val is None for val in ev))
        return tuple(evaled)

    def _ilp_solution(self) -> bool:
        prob = MilpModel()
        offs = self._get_offsets()
        rs = []
        const_sum = 0

        for dim_idx, (dim, mod, evaled, off) in enumerate(
                zip(self.dims, self._mods, self.evaluated, offs)):
            free_indices = [j for j, val in enumerate(evaled) if val is None]
            if not free_indices:
                const_sum += off
                continue

            expr = LinearExpression(constant=off)
            max_val = off

            for j in free_indices:
                x = prob.add_variable(
                    f"x_{dim_idx}_{j}",
                    low=0,
                    high=dim[j].base - 1,
                )
                expr += dim[j].factor * x
                max_val += dim[j].factor * (dim[j].base - 1)

            # One k_i and one r_i per dimension
            k = prob.add_variable(
                f"k_{dim_idx}",
                low=0,
                high=max_val // mod,
            )
            r = prob.add_variable(
                f"r_{dim_idx}",
                low=0,
                high=mod - 1,
            )
            rs.append(r)
            prob.add_constraint(expr == mod * k + r)

        # If everything is fixed already: just check the constant sum
        if not rs:
            return const_sum == self._rhs

        effective_rhs = self._rhs - const_sum
        prob.add_constraint(sum(rs, LinearExpression()) == effective_rhs)

        return solve_milp(prob, self._solver) != MilpStatus.INFEASIBLE

    def _dp_solution(self) -> bool:
        max_sum = sum(mod - 1 for mod in self._mods)
        if self._rhs < 0 or self._rhs > max_sum:
            return False

        residue_sets = []
        for dim, mod, evaled, offset in zip(
            self.dims, self._mods, self.evaluated, self._offsets
        ):
            full_mask = (1 << mod) - 1
            residues = 1
            for digit, value in zip(dim, evaled):
                if value is not None:
                    continue
                weight = digit.factor % mod
                count = digit.base - 1
                chunk = 1
                while count:
                    take = min(chunk, count)
                    shift = (take * weight) % mod
                    if shift:
                        rotated = (
                            (residues << shift) | (residues >> (mod - shift))
                        ) & full_mask
                        residues |= rotated
                    count -= take
                    chunk *= 2
            shift = offset % mod
            if shift:
                residues = (
                    (residues << shift) | (residues >> (mod - shift))
                ) & full_mask
            residue_sets.append(residues)

        reach = 1
        reach_mask = (1 << (self._rhs + 1)) - 1
        suffix_has_zero = [True] * (len(residue_sets) + 1)
        for index in range(len(residue_sets) - 1, -1, -1):
            suffix_has_zero[index] = suffix_has_zero[index + 1] and bool(
                residue_sets[index] & 1
            )

        for index, residues in enumerate(residue_sets):
            next_reach = 0
            remaining = residues
            while remaining:
                bit = remaining & -remaining
                residue = bit.bit_length() - 1
                next_reach |= reach << residue
                remaining ^= bit
            reach = next_reach & reach_mask
            if (reach >> self._rhs) & 1 and suffix_has_zero[index + 1]:
                return True
        return bool((reach >> self._rhs) & 1)

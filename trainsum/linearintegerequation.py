from typing import Literal, Sequence
from math import gcd

from .backend import ArrayNamespace, ArrayLike, default_ftype
from .dimension import Dimension
from .integerequation import IntegerEquation
from .milpsolver import ScipySolver, Solver, LinearExpression, MilpModel, MilpStatus, StandardSolver, StandardSolverArgs, solve_milp


class LinearIntegerEquation(IntegerEquation):
    """
    Linear integer equation: :math:`\\sum^N_i c_i x_i = \\Delta`. :math:`c_i` are integer coefficients,
    :math:`x_i` are the dimensions and :math:`\\Delta` is the right hand side.
    """

    _dims: tuple[Dimension, ...]
    _evaluated: tuple[tuple[None | int, ...], ...]
    _coeffs: tuple[int, ...]
    _rhs: int
    _method: Literal["necessary", "dp", "ilp", "ilp-carry", "auto"]
    _solver: Solver

    _solvable: bool
    _effective_rhs: int
    _hash_val: int
    _eq_val: tuple[
        tuple[Dimension, ...], tuple[tuple[None | int, ...], ...], tuple[int, ...], int
    ]

    #: Tuple of dimensions involved in the equation.
    @property
    def dims(self) -> tuple[Dimension, ...]:
        return self._dims

    #: Per dimension tuples, where each tuple contains the evaluated digit values (or None if not evaluated) for that dimension.
    @property
    def evaluated(self) -> tuple[tuple[None | int, ...], ...]:
        return self._evaluated

    @evaluated.setter
    def evaluated(self, value: tuple[tuple[None | int, ...], ...]):
        self._evaluated = value
        self._solve(True)

    #: Tuple of coefficients corresponding to each dimension.
    @property
    def coeffs(self) -> tuple[int, ...]:
        return self._coeffs

    #: Right-hand side constant of the equation.
    @property
    def rhs(self) -> int:
        return self._rhs

    def __init__(
        self,
        dims: tuple[Dimension, ...],
        coeffs: tuple[int, ...],
        rhs: int,
        solver: Solver = StandardSolver(**StandardSolverArgs),
        method: Literal["necessary", "dp", "ilp", "ilp-carry", "auto"] = "auto",
    ):
        if len(coeffs) != len(dims):
            raise ValueError(
                "Number of coefficients must match the number of dimensions."
            )
        if any(coeff == 0 for coeff in coeffs):
            raise ValueError("Coefficients must be non-zero.")
        self._dims = tuple(dims)
        self._coeffs = tuple(coeffs)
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
        if not isinstance(other, LinearIntegerEquation):
            return False
        self._solve(False)
        other._solve(False)
        return self._eq_val == other._eq_val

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
            for j, val in enumerate(self.evaluated[i]):
                if val is not None:
                    continue
                idxs = xp.arange(self.dims[i][j].base)
                cut = [None] * idx + [slice(None)] + [None] * (len(shape) - idx - 1)
                tn += self.coeffs[i] * self.dims[i][j].factor * idxs[*cut, ...]
                idx += 1
        tn = xp.astype(tn == self._get_rhs(), default_ftype(xp))
        return tn

    def tensor_shape(self) -> tuple[int, ...]:
        """
        Returns the shape that to_tensor will product.
        """
        return super().tensor_shape()

    def factorize(
        self,
        *idxs: Sequence[int],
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
        self._effective_rhs = self._get_rhs()
        self._eq_val = (self.dims, evaled, self.coeffs, self._effective_rhs)
        self._hash_val = hash(self._eq_val)

        self._solvable, continuous, target, gcd_val = self._approx_solvable()
        if not self._solvable or gcd_val == 0:
            return
        elif self._method == "dp":
            self._solvable = self._dp_solution(target, gcd_val)
        elif self._method == "ilp":
            self._solvable = self._ilp_solution(target, gcd_val)
        elif self._method == "ilp-carry":
            self._solvable = self._ilp_carry_solution(target, gcd_val)
        elif self._method == "auto":
            if continuous and all(abs(coeff)==1 for coeff in self.coeffs):
                return
            elif target < 2**20:
                self._solvable = self._dp_solution(target, gcd_val)
            else:
                self._solvable = self._ilp_solution(target, gcd_val)


    def _approx_solvable(self) -> tuple[bool, bool, int, int]:
        weights = []
        target = self._effective_rhs
        max_val = 0
        continuous = True
        for dim, coeff, evaled in zip(self.dims, self.coeffs, self.evaluated):
            for i, val in enumerate(evaled):
                if val is None:
                    max_val += abs(coeff) * dim[i].factor * (dim[i].base - 1)
                    weights.append(coeff * dim[i].factor)
                    if coeff < 0:
                        target -= coeff * dim[i].factor * (dim[i].base - 1)
                elif max_val > 0:
                    continuous = False
        gcd_val = gcd(*weights)
        if gcd_val == 0:
            return self._effective_rhs == 0, continuous, target, max_val
        if self._effective_rhs % gcd_val != 0:
            return False, continuous, target, max_val
        if target < 0 or target > max_val:
            return False, continuous, target, max_val
        target = min(target, max_val - target)
        return True, continuous, target, gcd_val


    def _ilp_solution(self, target: int, gcd_val) -> bool:
        x = []
        prob = MilpModel()
        for dim, coeff, evaled in zip(self.dims, self.coeffs, self.evaluated):
            for digit, value in zip(dim, evaled):
                if value is not None:
                    continue
                var = prob.add_variable(
                    f"x_{len(x)}", low=0, high=digit.base - 1
                )
                weight = (abs(coeff) * digit.factor) // gcd_val
                x.append(weight * var)
        target //= gcd_val

        prob.add_constraint(sum(x) == target)
        return solve_milp(prob, self._solver) != MilpStatus.INFEASIBLE


    def _ilp_carry_solution(self, target: int, gcd_val: int) -> bool:
        """Use matching mixed-radix columns, then binary-decompose the remainder."""
        if gcd_val == 0:
            return target == 0
        target //= gcd_val
        normalized_target = target
        prob = MilpModel()
        columns: dict[int, list[LinearExpression]] = {}
        column_term_counts: dict[int, int] = {}
        last_product_column = -1
        variable_count = 0

        active_dims = [
            i
            for i, evaluated in enumerate(self.evaluated)
            if any(value is None for value in evaluated)
        ]
        mixed_columns: list[tuple[int, list[tuple[int, int]]]] = []
        for offset in range(max((len(self.dims[i]) for i in active_dims), default=0)):
            digits = [
                (i, len(self.dims[i]) - offset - 1)
                for i in active_dims
                if offset < len(self.dims[i])
            ]
            if not digits:
                break
            radices = {self.dims[i][j].base for i, j in digits}
            if len(radices) != 1:
                break
            mixed_columns.append((radices.pop(), digits))

        mixed_digits = {
            (dim_idx, digit_idx)
            for _, digits in mixed_columns
            for dim_idx, digit_idx in digits
            if self.evaluated[dim_idx][digit_idx] is None
        }
        place = 1
        mixed_coeffs: dict[int, int] = {}
        if mixed_columns:
            for dim_idx in active_dims:
                mixed_coeffs[dim_idx] = abs(self.coeffs[dim_idx])

        if mixed_columns:
            for radix, _ in mixed_columns:
                place *= radix
            tail_weights = [
                abs(coeff) * digit.factor
                for dim_idx, (dim, coeff, evaluated) in enumerate(
                    zip(self.dims, self.coeffs, self.evaluated)
                )
                for digit_idx, (digit, value) in enumerate(zip(dim, evaluated))
                if value is None and (dim_idx, digit_idx) not in mixed_digits
            ]
            if any(weight % place for weight in tail_weights):
                mixed_columns.clear()
                mixed_digits.clear()
                place = 1
            else:
                target = normalized_target * gcd_val

        carry_in: LinearExpression | None = None
        carry_bound = 0
        remaining_target = target
        has_binary_digits = False
        for column_idx, (radix, digits) in enumerate(mixed_columns):
            target_digit = remaining_target % radix
            remaining_target //= radix
            digit_vars = []
            for dim_idx, digit_idx in digits:
                if self.evaluated[dim_idx][digit_idx] is not None:
                    continue
                digit = self.dims[dim_idx][digit_idx]
                var = prob.add_variable(
                    f"x_mixed_{dim_idx}_{digit_idx}",
                    low=0,
                    high=digit.base - 1,
                )
                variable_count += 1
                digit_vars.append(mixed_coeffs[dim_idx] * var)
            next_carry_bound = (
                sum(
                    mixed_coeffs[dim_idx]
                    * (self.dims[dim_idx][digit_idx].base - 1)
                    for dim_idx, digit_idx in digits
                    if self.evaluated[dim_idx][digit_idx] is None
                )
                + carry_bound
            ) // radix
            carry_out = prob.add_variable(
                f"carry_mixed_{column_idx + 1}",
                low=0,
                high=next_carry_bound,
            )
            lhs = sum(digit_vars)
            if carry_in is not None:
                lhs += carry_in
            prob.add_constraint(lhs == target_digit + radix * carry_out)
            carry_in = carry_out
            carry_bound = next_carry_bound

        if mixed_columns:
            remaining_target = target // place

        for dim_idx, (dim, coeff, evaled) in enumerate(
            zip(self.dims, self.coeffs, self.evaluated)
        ):
            for digit_idx, (digit, value) in enumerate(zip(dim, evaled)):
                if value is not None:
                    continue
                if (dim_idx, digit_idx) in mixed_digits:
                    continue
                max_digit = digit.base - 1
                if max_digit == 0:
                    continue
                weight = abs(coeff) * digit.factor
                if mixed_columns:
                    weight //= place
                else:
                    weight //= gcd_val
                digit_bits = [
                    prob.add_variable(
                        f"x_{variable_count}_{bit}",
                        low=0,
                        high=1,
                    )
                    for bit in range(max_digit.bit_length())
                ]
                has_binary_digits = True
                variable_count += 1
                prob.add_constraint(
                    sum(
                        (1 << bit) * bit_var for bit, bit_var in enumerate(digit_bits)
                    )
                    <= max_digit
                )

                for weight_bit in range(weight.bit_length()):
                    if not (weight >> weight_bit) & 1:
                        continue
                    for digit_bit, bit_var in enumerate(digit_bits):
                        column = weight_bit + digit_bit
                        columns.setdefault(column, []).append(bit_var)
                        column_term_counts[column] = (
                            column_term_counts.get(column, 0) + 1
                        )
                        last_product_column = max(last_product_column, column)

        if not variable_count:
            return remaining_target == 0

        if mixed_columns and not has_binary_digits:
            if carry_in is None:
                return remaining_target == 0
            prob.add_constraint(carry_in == remaining_target)
            return solve_milp(prob, self._solver) != MilpStatus.INFEASIBLE

        if not mixed_columns:
            remaining_target = target
            carry_in = None
            carry_bound = 0
        column = 0
        last_column = max(last_product_column, remaining_target.bit_length() - 1)
        while column <= last_column or carry_bound:
            target_bit = (remaining_target >> column) & 1
            next_carry_bound = (column_term_counts.get(column, 0) + carry_bound) // 2
            carry_out = prob.add_variable(
                f"carry_{column + 1}",
                low=0,
                high=next_carry_bound,
            )
            lhs = sum(columns.get(column, ()))
            if carry_in is not None:
                lhs += carry_in
            prob.add_constraint(lhs == target_bit + 2 * carry_out)
            carry_in = carry_out
            carry_bound = next_carry_bound
            column += 1

        return solve_milp(prob, self._solver) != MilpStatus.INFEASIBLE


    def _dp_solution(self, target: int, gcd_val: int) -> bool:
        items = []
        for dim, coeff, evaled in zip(self.dims, self.coeffs, self.evaluated):
            for digit, value in zip(dim, evaled):
                if value is not None:
                    continue
                weight = (abs(coeff) * digit.factor) // gcd_val
                count = digit.base - 1
                items.append((weight, count))
        target //= gcd_val

        mask = (1 << (target + 1)) - 1
        reach = 1
        for weight, count in items:
            chunk = 1
            while count:
                take = min(chunk, count)
                chunk_weight = take * weight
                if chunk_weight <= target:
                    reach = (reach | reach << chunk_weight) & mask
                    if (reach >> target) & 1:
                        return True
                count -= take
                chunk *= 2
        return bool((reach >> target) & 1)


    def _get_rhs(self) -> int:
        rhs = self.rhs
        for dim, coeff, evaled in zip(self.dims, self.coeffs, self.evaluated):
            for i, val in enumerate(evaled):
                if val is not None:
                    rhs -= coeff * dim[i].factor * val
        return rhs


    def _get_evaled(self) -> tuple[tuple[bool, ...], ...]:
        evaled = []
        for ev in self.evaluated:
            evaled.append(tuple(val is None for val in ev))
        return tuple(evaled)

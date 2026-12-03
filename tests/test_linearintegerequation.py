import unittest
from itertools import product
from unittest.mock import patch
import pulp as pl
from trainsum import TrainSum
from trainsum.dimension import Dimension
from trainsum.linearintegerequation import LinearIntegerEquation
from trainsum.milpsolver import MilpStatus, ScipySolver
from utils import backends


class TestLinearIntegerEquation(unittest.TestCase):
    def setUp(self):
        self.trainsum = [TrainSum(backend) for backend in backends]
        self.ndims = [1, 2, 3]
        self.sizes = [120, 256, 280, 1024]

    def test_init(self):
        for ts, ndim, size in product(self.trainsum, self.ndims, self.sizes):
            dim = ts.dimension(size)
            eq = ts.linear_integer_equation((dim,), (1,), rhs=0)

            # One entry in evaluated per dimension
            self.assertEqual(len(eq.evaluated), 1)
            # One entry per digit in the dimension
            self.assertEqual(len(eq.evaluated[0]), len(dim))
            # All digits are initially None (unevaluated)
            self.assertTrue(all(v is None for v in eq.evaluated[0]))

    def test_signed_coefficients_match_enumeration(self):
        dim = Dimension([2, 3])
        patterns = ((None, None), (None, 1), (1, None), (0, 2))
        for pattern, coeff in product(patterns, (-3, 2)):
            free_choices = [
                (value,) if value is not None else range(digit.base)
                for digit, value in zip(dim, pattern)
            ]
            values = [
                coeff * sum(digit.factor * value for digit, value in zip(dim, digits))
                for digits in product(*free_choices)
            ]
            for rhs in range(-8, 9):
                eq = LinearIntegerEquation((dim,), (coeff,), rhs, ScipySolver())
                eq.evaluated = (pattern,)
                self.assertEqual(eq.has_solution(), rhs in values)

    def test_sparse_reachability_rejects_interval_gaps(self):
        dim = Dimension([2, 4])
        eq = LinearIntegerEquation((dim,), (1,), rhs=2, solver=ScipySolver())
        eq.evaluated = ((None, 0),)
        self.assertFalse(eq.has_solution())

    def test_different_coefficients_do_not_use_interval_only_shortcut(self):
        first, second = Dimension([2]), Dimension([2])
        eq = LinearIntegerEquation((first, second), (2, 3), rhs=1, solver=ScipySolver(), method="ilp")
        eq.evaluated = ((None,), (None,))
        self.assertFalse(eq.has_solution())

    def test_same_magnitude_suffix_coefficients_use_exact_interval(self):
        first, second = Dimension([2, 3]), Dimension([2, 3])
        eq = LinearIntegerEquation((first, second), (4, -4), rhs=-8, solver=ScipySolver())
        eq.evaluated = ((0, None), (0, None))
        self.assertTrue(eq.has_solution())
        eq._rhs = -10
        eq._solve(True)
        self.assertFalse(eq.has_solution())

    def test_large_target_near_maximum_is_reachable(self):
        dim = Dimension([2] * 16)
        eq = LinearIntegerEquation((dim, dim), (3, 5), rhs=520000, solver=ScipySolver())
        self.assertTrue(eq.has_solution())

    def test_dp_skips_bundles_heavier_than_reduced_target(self):
        first, second = Dimension([2]), Dimension([2])
        eq = LinearIntegerEquation((first, second), (1 << 20, 1), rhs=1, solver=ScipySolver())
        eq.evaluated = ((None,), (None,))
        self.assertTrue(eq.has_solution())

    def test_ilp_matches_exhaustive_enumeration_with_fixed_digits(self):
        dim = Dimension([2, 3, 2])
        dims = (dim, dim)
        patterns = ((None, 0, None), (None, 0, None))
        choices = [
            [
                (fixed,) if fixed is not None else range(digit.base)
                for digit, fixed in zip(dim, pattern)
            ]
            for pattern in patterns
        ]
        dimension_choices = [list(product(*digit_choices)) for digit_choices in choices]
        assignments = [
            tuple(
                sum(digit.factor * value for digit, value in zip(dim, values))
                for dim, values in zip(dims, values_by_dim)
            )
            for values_by_dim in product(*dimension_choices)
        ]

        for coeffs, method in product(((1, -1), (2, 3)), ("ilp", "ilp-carry")):
            reachable = {
                sum(coeff * value for coeff, value in zip(coeffs, assignment))
                for assignment in assignments
            }
            for rhs in range(-20, 21):
                with self.subTest(coeffs=coeffs, method=method, rhs=rhs):
                    equation = LinearIntegerEquation(dims, coeffs, rhs, solver=ScipySolver(), method=method)
                    equation.evaluated = patterns
                    self.assertEqual(equation.has_solution(), rhs in reachable)

    def test_ilp_shifts_negative_coefficients_by_digit_place_value(self):
        dim = Dimension([2, 3])
        equation = LinearIntegerEquation((dim,), (-1,), rhs=-3, solver=ScipySolver(), method="ilp")
        equation.evaluated = ((None, 0),)
        self.assertTrue(equation.has_solution())

    def test_ilp_backends_match_exhaustive_enumeration(self):
        solvers = [ScipySolver(time_limit=None)]
        if pl.HiGHS(msg=False).available():
            solvers.append(pl.HiGHS(msg=False))
        dims = (Dimension([2, 3]), Dimension([3, 2]))
        patterns = ((None, 0), (0, None))
        reachable = {2 * 3 * x - y for x in range(2) for y in range(2)}
        for solver, method, rhs in product(solvers, ("ilp", "ilp-carry"), range(-2, 7)):
            with self.subTest(solver=type(solver).__name__, method=method, rhs=rhs):
                eq = LinearIntegerEquation(dims, (2, -1), rhs, solver, method)
                eq.evaluated = patterns
                self.assertEqual(eq.has_solution(), rhs in reachable)

    def test_ilp_unknown_status_keeps_slices(self):
        timeout = MilpStatus.UNKNOWN
        infeasible = MilpStatus.INFEASIBLE
        for dims in ((Dimension([2, 2]),), (Dimension([3, 2]), Dimension([2, 3]))):
            for method in ("ilp", "ilp-carry"):
                for result, expected in ((timeout, True), (infeasible, False)):
                    with self.subTest(dims=dims, method=method, status=result):
                        equation = LinearIntegerEquation(
                            dims, (1,) * len(dims), 0, solver=ScipySolver(), method=method
                        )
                        with patch("trainsum.linearintegerequation.solve_milp", return_value=result) as solve:
                            self.assertEqual(equation.has_solution(), expected)
                            solve.assert_called_once()

    def test_ilp_handles_large_shuffled_binary_dimensions(self):
        dim = Dimension([2] * 40)
        evaluated = (None,) * 20 + (0,) + (None,) * 19
        for method in ("ilp", "ilp-carry"):
            with self.subTest(method=method):
                equation = LinearIntegerEquation(
                    (dim, dim), (1, -1), rhs=1, solver=ScipySolver(), method=method
                )
                equation.evaluated = (evaluated, evaluated)
                self.assertTrue(equation.has_solution())

    def test_ilp_fallback_handles_different_digit_bases(self):
        dims = (Dimension([2, 3]), Dimension([3, 2]))
        patterns = ((None, 0), (0, None))
        choices = [
            [
                (fixed,) if fixed is not None else range(digit.base)
                for digit, fixed in zip(dim, pattern)
            ]
            for dim, pattern in zip(dims, patterns)
        ]
        reachable = {
            2 * sum(digit.factor * value for digit, value in zip(dims[0], left))
            - sum(digit.factor * value for digit, value in zip(dims[1], right))
            for left, right in product(*(list(product(*item)) for item in choices))
        }

        for rhs in range(-8, 9):
            with self.subTest(rhs=rhs):
                equation = LinearIntegerEquation(dims, (2, -1), rhs, solver=ScipySolver(), method="ilp")
                equation.evaluated = patterns
                self.assertEqual(equation.has_solution(), rhs in reachable)

    def test_ilp_carry_handles_different_dimension_lengths(self):
        dims = (Dimension([2, 3, 2]), Dimension([3]))
        coeffs = (-2, 3)
        patterns = ((None, 1, None), (None,))
        assignments = []
        choices = [
            [
                (fixed,) if fixed is not None else range(digit.base)
                for digit, fixed in zip(dim, pattern)
            ]
            for dim, pattern in zip(dims, patterns)
        ]
        for values_by_dim in product(*(list(product(*item)) for item in choices)):
            assignments.append(
                sum(
                    coeff
                    * sum(digit.factor * value for digit, value in zip(dim, values))
                    for coeff, dim, values in zip(coeffs, dims, values_by_dim)
                )
            )

        for rhs in range(-20, 21):
            with self.subTest(rhs=rhs):
                equation = LinearIntegerEquation(dims, coeffs, rhs, solver=ScipySolver(), method="ilp-carry")
                equation.evaluated = patterns
                self.assertEqual(equation.has_solution(), rhs in assignments)

    def test_dp_and_ilp_carry_match_enumeration_with_aligned_radices(self):
        dims = (Dimension([2, 3, 2]), Dimension([3, 2]))
        coeffs = (-2, 3)
        patterns = ((None, 1, None), (0, None))
        choices = [
            [
                (fixed,) if fixed is not None else range(digit.base)
                for digit, fixed in zip(dim, pattern)
            ]
            for dim, pattern in zip(dims, patterns)
        ]
        reachable = set()
        for values_by_dim in product(*(list(product(*item)) for item in choices)):
            reachable.add(
                sum(
                    coeff
                    * sum(digit.factor * value for digit, value in zip(dim, values))
                    for coeff, dim, values in zip(coeffs, dims, values_by_dim)
                )
            )

        for method in ("dp", "ilp-carry"):
            for rhs in range(-30, 31):
                with self.subTest(method=method, rhs=rhs):
                    equation = LinearIntegerEquation(dims, coeffs, rhs, solver=ScipySolver(), method=method)
                    equation.evaluated = patterns
                    self.assertEqual(equation.has_solution(), rhs in reachable)

    def test_ilp_carry_preserves_matching_radix_prefix_before_fallback(self):
        dims = (Dimension([2, 3, 2]), Dimension([3, 2, 2]))
        coeffs = (2, -3)
        patterns = ((None, 1, None), (0, None, None))
        choices = [
            [
                (fixed,) if fixed is not None else range(digit.base)
                for digit, fixed in zip(dim, pattern)
            ]
            for dim, pattern in zip(dims, patterns)
        ]
        reachable = {
            sum(
                coeff * sum(digit.factor * value for digit, value in zip(dim, values))
                for coeff, dim, values in zip(coeffs, dims, values_by_dim)
            )
            for values_by_dim in product(*(list(product(*item)) for item in choices))
        }

        for method in ("dp", "ilp-carry"):
            for rhs in range(-30, 31):
                with self.subTest(method=method, rhs=rhs):
                    equation = LinearIntegerEquation(dims, coeffs, rhs, solver=ScipySolver(), method=method)
                    equation.evaluated = patterns
                    self.assertEqual(equation.has_solution(), rhs in reachable)

    def test_dp_and_ilp_carry_handle_unaligned_radices(self):
        dims = (Dimension([2, 3]), Dimension([3, 2]))
        coefficients = (2, -1)
        reachable = {
            sum(
                coeff * sum(digit.factor * value for digit, value in zip(dim, values))
                for coeff, dim, values in zip(coefficients, dims, values_by_dim)
            )
            for values_by_dim in product(
                *(list(product(*(range(digit.base) for digit in dim))) for dim in dims)
            )
        }
        for method in ("dp", "ilp-carry"):
            for rhs in range(-10, 11):
                with self.subTest(method=method, rhs=rhs):
                    equation = LinearIntegerEquation(
                        dims, coefficients, rhs, solver=ScipySolver(), method=method
                    )
                    self.assertEqual(equation.has_solution(), rhs in reachable)

    def test_zero_coefficients_are_rejected(self):
        dim = Dimension([2])
        with self.assertRaisesRegex(ValueError, "Coefficients must be non-zero"):
            LinearIntegerEquation((dim,), (0,), rhs=0, solver=ScipySolver())


if __name__ == "__main__":
    unittest.main()

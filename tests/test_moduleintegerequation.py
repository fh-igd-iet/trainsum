import unittest
from itertools import product
from types import SimpleNamespace
from unittest.mock import patch

import pulp as pl

from trainsum.dimension import Dimension
from trainsum.milpsolver import LinearExpression, MilpModel, MilpStatus, ScipySolver, solve_milp
from trainsum.moduleintegerequation import ModuloIntegerEquation


class TestModuloIntegerEquation(unittest.TestCase):
    def test_scipy_solver_status_and_options(self):
        model = MilpModel()
        variable = model.add_variable("x", high=3)
        model.add_constraint(2 * variable == 2)
        solver = ScipySolver(time_limit=2, node_limit=4, presolve=False, mip_rel_gap=0.01)
        for status, solution, expected in (
            (0, [1.0], MilpStatus.FEASIBLE),
            (1, [1.0], MilpStatus.FEASIBLE),
            (0, [0.0], MilpStatus.UNKNOWN),
            (1, None, MilpStatus.UNKNOWN),
            (2, None, MilpStatus.INFEASIBLE),
            (4, None, MilpStatus.UNKNOWN),
        ):
            with self.subTest(status=status, solution=solution):
                with patch("trainsum.milpsolver.milp", return_value=SimpleNamespace(status=status, x=solution)) as milp:
                    self.assertEqual(solve_milp(model, solver), expected)
                    self.assertEqual(milp.call_args.kwargs["options"], solver.options())

    def test_constant_milp(self):
        model = MilpModel()
        self.assertEqual(solve_milp(model, ScipySolver()), MilpStatus.FEASIBLE)
        model.add_constraint(LinearExpression(constant=1) == 2)
        self.assertEqual(solve_milp(model, ScipySolver()), MilpStatus.INFEASIBLE)

    def test_linear_inequality_and_bounds_across_backends(self):
        solvers = [ScipySolver(time_limit=None)]
        if pl.HiGHS(msg=False).available():
            solvers.append(pl.HiGHS(msg=False))
        for solver in solvers:
            with self.subTest(solver=type(solver).__name__):
                model = MilpModel()
                x = model.add_variable("x", low=-2, high=2)
                model.add_constraint(x >= 1)
                model.add_constraint(x <= 1)
                self.assertEqual(solve_milp(model, solver), MilpStatus.FEASIBLE)
                model.add_constraint(x <= 0)
                self.assertEqual(solve_milp(model, solver), MilpStatus.INFEASIBLE)
                unused = MilpModel()
                unused.add_variable("unused", low=1, high=2)
                self.assertEqual(solve_milp(unused, solver), MilpStatus.FEASIBLE)

    def test_sparse_mixed_radix_residues(self):
        dim = Dimension([2, 4])
        eq = ModuloIntegerEquation((dim,), (5,), rhs=1, solver=ScipySolver(), method="dp")
        eq.evaluated = ((None, 0),)
        self.assertFalse(eq.has_solution())

        eq = ModuloIntegerEquation((dim,), (5,), rhs=4, solver=ScipySolver(), method="dp")
        eq.evaluated = ((None, 0),)
        self.assertTrue(eq.has_solution())

    def test_dp_residue_bitset_with_and_without_offset(self):
        dim = Dimension([2, 4])
        evaluated = (None, 1)
        residues = ModuloIntegerEquation._dp_residues(dim, 5, evaluated)
        offset_residues = ModuloIntegerEquation._dp_residues(
            dim, 5, evaluated, offset=3
        )
        self.assertEqual(
            {i for i in range(5) if residues & (1 << i)},
            {0, 4},
        )
        self.assertEqual(
            {i for i in range(5) if offset_residues & (1 << i)},
            {2, 3},
        )

    def test_dp_equality_matches_enumeration_with_distinct_offsets(self):
        dim = Dimension([3, 2])
        pattern = (None, 0)
        for first_value, second_value, first_rhs, second_rhs in product(
            range(2), range(2), range(3), range(3)
        ):
            first = ModuloIntegerEquation(
                (dim,), (3,), first_rhs, ScipySolver(), method="dp"
            )
            second = ModuloIntegerEquation(
                (dim,), (3,), second_rhs, ScipySolver(), method="dp"
            )
            first.evaluated = ((pattern[0], first_value),)
            second.evaluated = ((pattern[0], second_value),)
            expected = all(
                (
                    (dim[0].factor * free_value + dim[1].factor * first_value)
                    % 3
                    == first_rhs
                )
                == (
                    (dim[0].factor * free_value + dim[1].factor * second_value)
                    % 3
                    == second_rhs
                )
                for free_value in range(dim[0].base)
            )
            self.assertEqual(first._dp_equal(second), expected)

    def test_moduli_must_be_positive(self):
        with self.assertRaisesRegex(ValueError, "positive"):
            ModuloIntegerEquation((Dimension([2]),), (0,), rhs=0, solver=ScipySolver())

    def test_contiguous_equation_equality_uses_adjusted_linear_rhs(self):
        dim = Dimension([3, 2])
        first = ModuloIntegerEquation((dim,), (3,), rhs=1, solver=ScipySolver())
        first.evaluated = ((0, None),)
        second = ModuloIntegerEquation((dim,), (3,), rhs=0, solver=ScipySolver())
        second.evaluated = ((1, None),)

        self.assertEqual(first, second)
        self.assertEqual(hash(first), hash(second))

        different = ModuloIntegerEquation((dim,), (3,), rhs=2, solver=ScipySolver())
        different.evaluated = ((1, None),)
        self.assertNotEqual(first, different)

    def test_contiguous_unsatisfiable_equations_are_equal_zero_functions(self):
        dim = Dimension([3, 2])
        first = ModuloIntegerEquation((dim,), (5,), rhs=3, solver=ScipySolver())
        first.evaluated = ((0, None),)
        second = ModuloIntegerEquation((dim,), (5,), rhs=4, solver=ScipySolver())
        second.evaluated = ((1, None),)

        self.assertFalse(first.has_solution())
        self.assertFalse(second.has_solution())
        self.assertEqual(first, second)
        self.assertEqual(hash(first), hash(second))

    def test_continuous_equality_preserves_offset_to_index_mapping(self):
        dim = Dimension([2, 3])
        first = ModuloIntegerEquation((dim,), (2,), rhs=0, solver=ScipySolver())
        first.evaluated = ((0, None),)
        second = ModuloIntegerEquation((dim,), (2,), rhs=0, solver=ScipySolver())
        second.evaluated = ((1, None),)

        self.assertNotEqual(first, second)

    def test_ilp_equality_checks_all_counterexample_cases_independently(self):
        dim = Dimension([2, 3])
        solver = ScipySolver(time_limit=None)
        # Both residue sums are always 1; each target pair isolates one case.
        cases = ((1, 2), (1, 0), (2, 1), (0, 1))
        for case_number, (first_rhs, second_rhs) in enumerate(cases, start=1):
            with self.subTest(first_rhs=first_rhs, second_rhs=second_rhs):
                first = ModuloIntegerEquation((dim,), (3,), first_rhs, solver, "ilp")
                second = ModuloIntegerEquation((dim,), (3,), second_rhs, solver, "ilp")
                first.evaluated = second.evaluated = ((None, 1),)
                with patch("trainsum.moduleintegerequation.solve_milp", wraps=solve_milp) as solve:
                    self.assertFalse(first._ilp_equal(second))
                    self.assertEqual(solve.call_count, case_number)

    def test_ilp_equality_proves_equivalent_offset_equations(self):
        dim = Dimension([3, 2])
        first = ModuloIntegerEquation((dim,), (3,), rhs=1, solver=ScipySolver(), method="ilp")
        first.evaluated = ((0, None),)
        second = ModuloIntegerEquation((dim,), (3,), rhs=0, solver=ScipySolver(), method="ilp")
        second.evaluated = ((1, None),)

        self.assertTrue(first._ilp_equal(second))

    def test_ilp_equality_does_not_treat_timeout_as_proof_of_equality(self):
        dim = Dimension([3, 2])
        first = ModuloIntegerEquation((dim,), (3,), rhs=0, solver=ScipySolver(), method="ilp")
        first.evaluated = ((0, None),)
        second = ModuloIntegerEquation((dim,), (3,), rhs=1, solver=ScipySolver(), method="ilp")
        second.evaluated = ((1, None),)
        with patch(
            "trainsum.moduleintegerequation.solve_milp",
            side_effect=(MilpStatus.INFEASIBLE, MilpStatus.UNKNOWN),
        ):
            self.assertFalse(first._ilp_equal(second))

    def test_ilp_feasibility_keeps_slice_when_solver_times_out(self):
        dim = Dimension([2, 3])
        for status, expected in (
            (MilpStatus.UNKNOWN, True),
            (MilpStatus.INFEASIBLE, False),
        ):
            eq = ModuloIntegerEquation((dim,), (3,), rhs=0, solver=ScipySolver(), method="ilp")
            with self.subTest(status=status):
                with patch("trainsum.moduleintegerequation.solve_milp", return_value=status):
                    self.assertEqual(eq.has_solution(), expected)

    def test_ilp_backends_match_residues(self):
        dim = Dimension([2, 3])
        solvers = [ScipySolver(time_limit=None)]
        if pl.HiGHS(msg=False).available():
            solvers.append(pl.HiGHS(msg=False))
        for solver, pattern, rhs in product(solvers, ((None, 0), (1, None)), range(3)):
            with self.subTest(solver=type(solver).__name__, pattern=pattern, rhs=rhs):
                eq = ModuloIntegerEquation((dim,), (3,), rhs=rhs, method="ilp", solver=solver)
                eq.evaluated = (pattern,)
                choices = [
                    range(digit.base) if value is None else (value,)
                    for digit, value in zip(dim, pattern)
                ]
                self.assertEqual(
                    eq.has_solution(),
                    any(sum(d.factor * x for d, x in zip(dim, values)) % 3 == rhs
                        for values in product(*choices)),
                )

    def test_ilp_equality_across_backends(self):
        solvers = [ScipySolver(time_limit=None)]
        if pl.HiGHS(msg=False).available():
            solvers.append(pl.HiGHS(msg=False))
        dim = Dimension([3, 2])
        for solver in solvers:
            for rhs, expected in ((0, True), (1, False)):
                with self.subTest(solver=type(solver).__name__, rhs=rhs):
                    first = ModuloIntegerEquation((dim,), (3,), 1, solver, "ilp")
                    second = ModuloIntegerEquation((dim,), (3,), rhs, solver, "ilp")
                    first.evaluated = ((0, None),)
                    second.evaluated = ((1, None),)
                    self.assertEqual(first._ilp_equal(second), expected)

    def test_small_cases_match_enumeration(self):
        dim = Dimension([2, 3])
        patterns = ((None, None), (None, 1), (1, None), (0, 2))
        for pattern, mod in product(patterns, (1, 2, 3, 5)):
            free_choices = [
                (value,) if value is not None else range(digit.base)
                for digit, value in zip(dim, pattern)
            ]
            residues = {
                sum(digit.factor * value for digit, value in zip(dim, values)) % mod
                for values in product(*free_choices)
            }
            for rhs in range(mod):
                eq = ModuloIntegerEquation((dim,), (mod,), rhs=rhs, solver=ScipySolver(), method="dp")
                eq.evaluated = (pattern,)
                self.assertEqual(eq.has_solution(), rhs in residues)

    def test_multiple_dimensions_match_enumeration(self):
        dims = (Dimension([2, 3]), Dimension([4]))
        mods = (2, 4)
        patterns = ((None, 1), (None,))
        choices = [
            list(
                product(
                    *[
                        (value,) if value is not None else range(digit.base)
                        for digit, value in zip(dim, pattern)
                    ]
                )
            )
            for dim, pattern in zip(dims, patterns)
        ]
        reachable = {
            sum(
                sum(digit.factor * value for digit, value in zip(dim, values)) % mod
                for dim, values, mod in zip(dims, assignment, mods)
            )
            for assignment in product(*choices)
        }
        for rhs in range(sum(mod - 1 for mod in mods) + 1):
            eq = ModuloIntegerEquation(dims, mods, rhs, ScipySolver(), method="dp")
            eq.evaluated = patterns
            self.assertEqual(eq.has_solution(), rhs in reachable)

    def test_auto_handles_noncontiguous_digits(self):
        dim = Dimension([2, 4])
        eq = ModuloIntegerEquation((dim,), (5,), 1, ScipySolver(), method="auto")
        eq.evaluated = ((None, 0),)
        self.assertFalse(eq.has_solution())


if __name__ == "__main__":
    unittest.main()

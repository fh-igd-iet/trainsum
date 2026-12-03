import unittest

import numpy as np

from trainsum import TrainSum
from trainsum.binarytrain import factor_eqs
from trainsum.dimension import Dimension
from utils import backends, assert_exact


class _GramEquation:
    def __init__(self, label, dims, gram, calls):
        self.label = label
        self.dims = dims
        self._gram = gram
        self._calls = calls

    def __hash__(self):
        return hash(self.label)

    def __eq__(self, other):
        return isinstance(other, _GramEquation) and self.label == other.label

    def factorize(self, *_):
        return [(0,)], [self]

    def inner(self, other):
        self._calls.append((self.label, other.label))
        return self._gram[self.label, other.label]


class TestBinaryTrain(unittest.TestCase):
    def setUp(self):
        self.trainsum = [TrainSum(backend) for backend in backends]

    def test_factorization_handles_inconsistent_equality_results(self):
        class FlakyEquation:
            def __init__(self, dims):
                self.dims = dims
                self.comparisons = 0

            def __hash__(self):
                return 0

            def __eq__(self, other):
                self.comparisons += 1
                return self.comparisons > 1

            def factorize(self, *_):
                return [(0,)], [self]

            def inner(self, other):
                return 1.0

        dims = (Dimension([2]),)
        for use_gram in (False, True):
            with self.subTest(use_gram=use_gram):
                eqs = [FlakyEquation(dims), FlakyEquation(dims)]
                core, basis = factor_eqs(
                    np, eqs, ((0,),), check_linear_dependencies=use_gram
                )
                self.assertEqual(core.shape[-1], len(basis))
                np.testing.assert_allclose(core[:, 0, :].sum(axis=1), [1, 1])

    def test_linear_integer_equation_constraint(self):
        for ts in self.trainsum:
            xp = ts.namespace
            dim1 = ts.dimension(8)
            dim2 = ts.dimension(8)
            shape = ts.trainshape(dim1, dim2)
            eq = ts.linear_integer_equation((dim1, dim2), (1, -1), rhs=0)

            train = ts.binary_train(shape, [eq])
            exact = xp.eye(dim1.size())
            assert_exact(self, ts, exact, train.to_tensor())

    def test_reversed_interleaved_shape(self):
        for ts in self.trainsum:
            xp = ts.namespace
            dims = (Dimension([2, 2]), Dimension([3, 3]))
            shape = ts.trainshape(*dims, mode="interleaved").reverse()
            equation = ts.linear_integer_equation(dims, (1, -1), rhs=0)

            train = ts.binary_train(shape, [equation])

            exact = xp.equal(
                xp.arange(dims[0].size())[:, None],
                xp.arange(dims[1].size())[None, :],
            )
            assert_exact(self, ts, exact, train.to_tensor())

    def test_modulo_integer_equation(self):
        for ts in self.trainsum:
            xp = ts.namespace
            dim = ts.dimension(16)
            shape = ts.trainshape(dim)
            eq = ts.modulo_integer_equation((dim,), (4,), rhs=2)

            train = ts.binary_train(shape, [eq])
            exact = xp.zeros((dim.size(),))
            exact[2::4] = 1.0
            assert_exact(self, ts, exact, train.to_tensor())

    def test_binary_train_multiple_equations_are_summed(self):
        for ts in self.trainsum:
            xp = ts.namespace
            dim1 = ts.dimension(16)
            dim2 = ts.dimension(16)
            shape = ts.trainshape(dim1, dim2)

            eq1 = ts.linear_integer_equation((dim1, dim2), (1, 1), rhs=3)
            eq2 = ts.range_integer_equation((dim1, dim2), lower=(1, 0), upper=(4, 3))

            train = ts.binary_train(shape, [eq1, eq2])
            exact = xp.zeros((dim1.size(), dim2.size()))
            for i in range(dim1.size()):
                for j in range(dim2.size()):
                    if i + j == 3:
                        exact[i, j] += 1.0
                    if 1 <= i < 4 and 0 <= j < 3:
                        exact[i, j] += 1.0
            assert_exact(self, ts, exact, train.to_tensor())

    def test_binary_train_mixes_partially_evaluated_range_equations(self):
        for ts in self.trainsum:
            xp = ts.namespace
            dim = Dimension([2, 3])
            shape = ts.trainshape(dim)
            range_eq = ts.range_integer_equation((dim,), (1,), (5,))
            range_eq.evaluated = ((None, 1),)
            linear_eq = ts.linear_integer_equation((dim,), (1,), rhs=2)

            train = ts.binary_train(shape, [range_eq, linear_eq])

            exact = xp.zeros((dim.size(),))
            exact[1] = 1.0
            exact[2] = 1.0
            exact[4] = 1.0
            assert_exact(self, ts, exact, train.to_tensor())

            fixed_prefix_range = ts.range_integer_equation((dim,), (0,), (dim.size(),))
            fixed_prefix_range.evaluated = ((1, None),)
            train = ts.binary_train(shape, [fixed_prefix_range, linear_eq])

            exact = xp.zeros((dim.size(),))
            exact[2:] = 1.0
            assert_exact(self, ts, exact, train.to_tensor())

            dims = (dim, Dimension([2, 3]))
            interleaved_shape = ts.trainshape(*dims, mode="interleaved")
            fixed_final_digits = ts.range_integer_equation(
                dims, (0, 0), (dim.size(), dim.size())
            )
            fixed_final_digits.evaluated = ((None, 2), (None, 1))
            linear_eq = ts.linear_integer_equation(dims, (1, 1), rhs=4)

            train = ts.binary_train(interleaved_shape, [fixed_final_digits, linear_eq])

            exact = xp.zeros((dim.size(), dim.size()))
            exact[0, 4] = 1.0
            exact[1, 3] = 1.0
            exact[2, 2] = 1.0
            exact[3, 1] = 1.0
            exact[4, 0] = 1.0
            exact[2, 1] = 1.0
            exact[2, 4] = 1.0
            exact[5, 1] = 1.0
            exact[5, 4] = 1.0
            assert_exact(self, ts, exact, train.to_tensor())

    def test_binary_train_no_solution(self):
        for ts in self.trainsum:
            xp = ts.namespace
            dim = ts.dimension(8)
            shape = ts.trainshape(dim)
            eq = ts.linear_integer_equation((dim,), (1,), rhs=dim.size())

            train = ts.binary_train(shape, [eq])
            exact = xp.zeros((dim.size(),))
            assert_exact(self, ts, exact, train.to_tensor())

    def test_dependency_check_uses_pivoted_cholesky(self):
        dims = (Dimension([2]),)
        gram = {
            ("a", "a"): 1.0,
            ("a", "b"): 0.0,
            ("b", "a"): 0.0,
            ("b", "b"): 1.0,
            ("a", "c"): 1.0,
            ("c", "a"): 1.0,
            ("b", "c"): 1.0,
            ("c", "b"): 1.0,
            ("c", "c"): 2.0,
        }
        calls = []
        eqs = [_GramEquation(label, dims, gram, calls) for label in ("a", "b", "c")]

        core, basis = factor_eqs(np, eqs, ((0,),), check_linear_dependencies=True)

        self.assertEqual([eq.label for eq in basis], ["c", "a"])
        np.testing.assert_allclose(core[:, 0, :], [[0.0, 1.0], [1.0, -1.0], [1.0, 0.0]])
        self.assertEqual(len(calls), 6)


if __name__ == "__main__":
    unittest.main()

import unittest
from itertools import product

from trainsum import TrainSum
from trainsum.dimension import Dimension
from trainsum.rangeintegerequation import RangeIntegerEquation
from utils import backends


class TestRangeIntegerEquation(unittest.TestCase):
    def test_partial_mixed_radix_digits_are_searched_exactly(self):
        dim = Dimension([2, 4])
        eq = RangeIntegerEquation((dim,), (1,), (5,))
        eq.evaluated = ((None, 0),)

        solvable, lower, upper = eq._upper_lower(0)

        self.assertTrue(solvable)
        self.assertEqual(lower, [1])
        self.assertEqual(upper, [1])
        eq.evaluated = ((None, 1),)
        eq._lower = (2,)
        self.assertFalse(eq._upper_lower(0)[0])

    def test_range_extrema_match_enumeration(self):
        dim = Dimension([2, 3, 2])
        for pattern in product((None, 0, 1), repeat=len(dim)):
            if any(value is not None and value >= digit.base for value, digit in zip(pattern, dim)):
                continue
            eq = RangeIntegerEquation((dim,), (0,), (dim.size(),))
            eq.evaluated = (pattern,)
            for lower_bound in range(dim.size() + 1):
                for upper_bound in range(lower_bound, dim.size() + 1):
                    eq._lower = (lower_bound,)
                    eq._upper = (upper_bound,)
                    solvable, low, high = eq._upper_lower(0)
                    allowed = [
                        sum(d.factor * (fixed if fixed is not None else choice)
                            for d, fixed, choice in zip(dim, pattern, choices))
                        for choices in product(*[
                            (fixed,) if fixed is not None else range(d.base)
                            for d, fixed in zip(dim, pattern)
                        ])
                    ]
                    expected = [v for v in allowed if lower_bound <= v < upper_bound]
                    self.assertEqual(solvable, bool(expected))
                    if expected:
                        def index(free_values):
                            free = iter(free_values)
                            return sum(
                                digit.factor
                                * (fixed if fixed is not None else next(free))
                                for digit, fixed in zip(dim, pattern)
                            )

                        self.assertEqual(
                            index(low),
                            min(expected),
                        )
                        self.assertEqual(index(high), max(expected))

    def test_binary_train_covers_full_range(self):
        for backend in backends:
            ts = TrainSum(backend)
            xp = ts.namespace

            dim = ts.dimension(16)
            shape = ts.trainshape(dim)
            eq = ts.range_integer_equation((dim,), lower=(0,), upper=(16,))

            train = ts.binary_train(shape, [eq])
            exact = xp.ones((16,))
            approx = train.to_tensor()

            diff = abs(xp.sum((exact - approx) ** 2))
            self.assertLess(diff, 1e-7)


if __name__ == "__main__":
    unittest.main()

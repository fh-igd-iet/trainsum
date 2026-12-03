import unittest

import numpy as np

from trainsum import TrainSum


class TestRegion(unittest.TestCase):
    def setUp(self):
        self.ts = TrainSum(np)
        self.shape = self.ts.trainshape([2, 3], [4, 2])

    def test_region_selects_requested_dimension_value(self):
        train = self.ts.region(self.shape, (0, 3))
        actual = train.to_tensor()

        expected = np.zeros((6, 8))
        expected[3, :] = 1.0
        np.testing.assert_array_equal(actual, expected)

    def test_region_combines_constraints(self):
        train = self.ts.region(
            self.shape,
            (0, np.int64(2)),
            (1, np.int64(5)),
        )
        actual = train.to_tensor()

        expected = np.zeros((6, 8))
        expected[2, 5] = 1.0
        np.testing.assert_array_equal(actual, expected)

    def test_region_rejects_duplicate_dimensions(self):
        with self.assertRaises(ValueError):
            self.ts.region(
                self.shape,
                (0, 1),
                (0, np.int64(2)),
            )

    def test_region_accepts_negative_indices(self):
        positive = self.ts.region(self.shape, (0, 5)).to_tensor()
        negative = self.ts.region(self.shape, (0, -1)).to_tensor()
        np.testing.assert_array_equal(negative, positive)


if __name__ == "__main__":
    unittest.main()

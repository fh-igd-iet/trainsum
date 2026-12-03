from typing import Any
import unittest
from itertools import product
from unittest.mock import patch

import numpy as np

from trainsum import TrainSum
from trainsum.typing import TrainShape
from trainsum.innergenerator import InnerGenerator
from trainsum.numpy import trainsum as numpy_trainsum
from trainsum.sweepingstrategy import SweepingStrategy
from utils import (
    backends,
    rand_data,
    get_grid,
    get_idxs,
    assert_exact,
)


class TestConstruct(unittest.TestCase):
    def setUp(self):
        self.trainsum = [TrainSum(backend) for backend in backends]

    def check_data_construct(self, ts: TrainSum, shape: TrainShape, data: Any) -> None:
        train = ts.tensortrain(shape, data)
        approx = train.to_tensor()
        assert_exact(self, ts, data, approx, 1e-5)

    def check_cross_construct(
        self,
        ts: TrainSum,
        shape: TrainShape,
        grid: Any,
        func: Any,
        start_idxs: Any = None,
    ) -> None:
        train = ts.tensortrain(shape, func, start_idxs)

        idxs = get_idxs(ts, grid)
        exact = func(idxs)

        approx = train.to_tensor()
        assert_exact(self, ts, exact, approx, 1e-5)

    def test_data(self):
        sizes = [(1024,), (120, 1024), (324, 120)]
        for ts, sizes in product(self.trainsum, sizes):
            xp = ts.namespace
            grid = get_grid(ts, sizes, -10.0, 10.0)
            idxs = get_idxs(ts, grid)
            coords = grid.to_coords(idxs)

            exact = xp.exp(-0.5 * xp.sum(coords**2, axis=0))
            shape = ts.trainshape(*grid.dims, mode="block")
            with ts.exact():
                self.check_data_construct(ts, shape, exact)
            with ts.decomposition(max_rank=15, cutoff=1e-10, ncores=2):
                self.check_data_construct(ts, shape, exact)
            with ts.variational(max_rank=15, cutoff=1e-10, nsweeps=1, ncores=2):
                self.check_data_construct(ts, shape, exact)

    def test_variational_construct_complex_data(self):
        rng = np.random.default_rng(42)
        data = rng.standard_normal(16) + 1j * rng.standard_normal(16)
        shape = numpy_trainsum.trainshape(numpy_trainsum.dimension(16), mode="block")
        for ncores in (1, 2):
            with self.subTest(ncores=ncores):
                with numpy_trainsum.variational(max_rank=8, cutoff=1e-14, ncores=ncores):
                    train = numpy_trainsum.tensortrain(shape, data)
                np.testing.assert_allclose(train.to_tensor(), data, rtol=1e-12, atol=1e-12)

    def test_variational_applies_final_local_update(self):
        ts = numpy_trainsum
        data = np.random.default_rng(42).standard_normal(16)
        shape = ts.trainshape(ts.dimension(16), mode="block")
        last_update = len(list(SweepingStrategy(ncores=2, nsweeps=1)(shape)))
        original_call = InnerGenerator.__call__

        class ZeroFinalUpdate:
            def __init__(self, generator):
                self.generator = generator
                self.count = 0

            def send(self, value):
                result = self.generator.send(value)
                self.count += 1
                return np.zeros_like(result) if self.count == last_update else result

            def close(self):
                self.generator.close()

        def wrap_inner(generator, *args, **kwargs):
            return ZeroFinalUpdate(original_call(generator, *args, **kwargs))

        with patch.object(InnerGenerator, "__call__", wrap_inner):
            with ts.variational(max_rank=2, cutoff=1e-14, ncores=2):
                train = ts.tensortrain(shape, data)
        np.testing.assert_allclose(train.to_tensor(), np.zeros_like(data), atol=1e-12)

    def test_func(self):
        sizes = [(1024,), (120, 1024), (324, 120)]
        for ts, sizes in product(self.trainsum, sizes):
            xp = ts.namespace
            grid = get_grid(ts, sizes, -10.0, 10.0)

            func = lambda idxs: xp.exp(
                -0.5 * xp.sqrt(xp.sum(grid.to_coords(idxs) ** 2, axis=0))
            )
            shape = ts.trainshape(*grid.dims, mode="block")
            with ts.cross(max_rank=32, eps=1e-10):
                self.check_cross_construct(ts, shape, grid, func)

    def test_func_with_start_idxs(self):
        sizes = [(1024,), (120, 1024)]
        for ts, sizes in product(self.trainsum, sizes):
            xp = ts.namespace
            grid = get_grid(ts, sizes, -10.0, 10.0)

            func = lambda idxs: xp.exp(
                -0.25 * xp.sum(grid.to_coords(idxs) ** 2, axis=0)
            )
            start_idxs = xp.asarray(
                [
                    [0, size // 2]
                    for size in sizes
                ],
                dtype=ts.index_type,
            )
            shape = ts.trainshape(*grid.dims, mode="block")
            with ts.cross(max_rank=32, eps=1e-10):
                self.check_cross_construct(ts, shape, grid, func, start_idxs)

    def test_explicit(self):
        sizes = [(1024,), (120, 1024), (324, 120)]
        for ts, sizes in product(self.trainsum, sizes):
            xp = ts.namespace
            grid = get_grid(ts, sizes, -10.0, 10.0)

            shape = ts.trainshape(*grid.dims, mode="interleaved")
            cores = []
            for i in range(len(shape)):
                left = 1 if i == 0 else 16
                right = 1 if i == len(shape) - 1 else 16
                cores.append(rand_data(xp, left, *shape.middle(i), right))
            train = ts.tensortrain(shape, cores)
            for ref_core, core in zip(cores, train.cores):
                self.assertTrue(xp.all(xp.equal(ref_core, core)))


if __name__ == "__main__":
    unittest.main()

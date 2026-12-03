import unittest
from itertools import product

from trainsum import TrainSum
from trainsum.implicitmatrix import ImplicitMatrix
from trainsum.cg import CG
from utils import backends, get_grid, get_idxs, assert_relative_error_less


class TestLinsolver(unittest.TestCase):
    def setUp(self):
        self.trainsum = [TrainSum(backend) for backend in backends]
        self.sizes = [(1024,)]

    def test_gmres(self) -> None:
        for ts in self.trainsum:
            xp = ts.namespace
            ctype = xp.__array_namespace_info__().dtypes()["complex128"]

            mat = xp.asarray(
                [[2.0 + 0.0j, 1.0j],
                 [-1.0j, 3.0 + 0.0j]], dtype=ctype
            )
            rhs = xp.asarray([1.0 + 2.0j, -0.5 + 0.25j], dtype=ctype)

            solver = ts.gmres(subspace=2, nsteps=2, eps=1e-12)
            imat = ImplicitMatrix()
            imat.forward = lambda vec: mat @ vec
            imat.adjoint = lambda vec: xp.conj(mat).T @ vec
            res = solver(imat, rhs)
            exact = xp.linalg.solve(mat, rhs)

            assert_relative_error_less(self, ts, exact, res.array, 1e-12, use_abs=True)
            self.assertLessEqual(len(res.residuals), 2)
            self.assertLess(res.residuals[-1], 1e-12)

    def test_jacobi_cg(self) -> None:
        for ts in self.trainsum:
            xp = ts.namespace
            size = 64
            scale = xp.exp(xp.linspace(0.0, 8.0, size))
            coupling = 2.0 * xp.eye(size) - 0.5 * xp.eye(size, k=1) - 0.5 * xp.eye(size, k=-1)
            mat = xp.sqrt(scale)[:, None] * coupling * xp.sqrt(scale)[None, :]
            rhs = xp.ones(size)
            exact = xp.linalg.solve(mat, rhs)

            imat = ImplicitMatrix()
            imat.forward = lambda vec: mat @ vec
            imat.diagonal = lambda: 2.0 * scale

            plain = CG(nsteps=1000, atol=0.0, btol=1e-10)(imat, rhs)
            jacobi = CG(nsteps=1000, atol=0.0, btol=1e-10, precondition=True)(imat, rhs)

            assert_relative_error_less(self, ts, exact, plain.array, 1e-6)
            assert_relative_error_less(self, ts, exact, jacobi.array, 1e-6)
            self.assertEqual(jacobi.reason, "residual tolerance")
            self.assertLess(jacobi.nsteps, plain.nsteps)

    def test_local_diagonal(self) -> None:
        for ts in self.trainsum:
            xp = ts.namespace
            dim = ts.dimension(64)
            shape = ts.trainshape(dim)
            coef = ts.tensortrain(shape, 3.0 + xp.linspace(0.0, 1.0, 64))
            maps = [
                ts.linear_map("i,i->i", coef, shape),
                ts.linear_map("ij,j->i", -1.0 * ts.shift(dim, 1), shape),
                ts.linear_map("ij,j->i", -1.0 * ts.shift(dim, -1), shape),
            ]
            inner = CG(nsteps=200, atol=1e-13, btol=1e-12, precondition=True)

            def solver(mat, rhs, guess):
                size = guess.size
                basis = xp.reshape(xp.eye(size), (size, *guess.shape))
                dense = xp.stack(
                    [xp.reshape(mat.forward(basis[k]), (-1,)) for k in range(size)], axis=1
                )
                diag = xp.reshape(mat.diagonal(), (-1,))
                self.assertLess(float(xp.max(xp.abs(diag - xp.diagonal(dense)))), 1e-12)
                return inner(mat, rhs, guess)

            for method, ncores in (("dmrg", 2), ("amen", 1)):
                linsolver = ts.linsolver(
                    ts.full(shape, 1.0),
                    *maps,
                    solver=solver,
                    decomposition=ts.svdecomposition(max_rank=20, cutoff=1e-14),
                    strategy=ts.sweeping_strategy(ncores=ncores, nsweeps=4),
                    method=method,
                )
                guess = linsolver(ts.full(shape, 1.0))
                mat = (
                    xp.diag(xp.reshape(coef.to_tensor(), (-1,)))
                    - xp.eye(64, k=1)
                    - xp.eye(64, k=-1)
                )
                exact = xp.linalg.solve(mat, xp.ones(64))
                assert_relative_error_less(
                    self, ts, exact, xp.reshape(guess.to_tensor(), (-1,)), 1e-8
                )

    def test_inverse_operator_local_diagonal(self) -> None:
        for ts in self.trainsum:
            xp = ts.namespace
            size = 16
            dim = ts.dimension(size)
            shape = ts.trainshape(size, size, mode="interleaved")
            with ts.exact():
                operator = (
                    -2.0 * ts.shift(dim, 0)
                    + ts.shift(dim, -1)
                    + ts.shift(dim, 1)
                )
            mapping = ts.linear_map("ij,jk->ik", operator, shape)
            inner = ts.gmres(subspace=25, nsteps=25, eps=1e-10)
            calls = []

            def solver(mat, rhs, guess):
                length = guess.size
                basis = xp.reshape(xp.eye(length), (length, *guess.shape))
                dense = xp.stack(
                    [xp.reshape(mat.forward(basis[k]), (-1,)) for k in range(length)],
                    axis=1,
                )
                diagonal = mat.diagonal()
                self.assertEqual(diagonal.shape, guess.shape)
                self.assertLess(
                    float(xp.max(xp.abs(xp.reshape(diagonal, (-1,)) - xp.diagonal(dense)))),
                    1e-10,
                )
                calls.append(guess.shape)
                return inner(mat, rhs, guess)

            linsolver = ts.linsolver(
                ts.shift(dim, 0),
                mapping,
                solver=solver,
                decomposition=ts.svdecomposition(max_rank=8, cutoff=0),
                strategy=ts.sweeping_strategy(ncores=2, nsweeps=3),
                method="dmrg",
            )
            inverse = linsolver(ts.shift(dim, 0))
            self.assertTrue(calls)
            residual = operator.to_tensor() @ inverse.to_tensor() - xp.eye(size)
            self.assertLess(float(xp.linalg.vector_norm(residual)), 1e-7)

    def test_solve(self) -> None:
        for ts, sizes in product(self.trainsum, self.sizes):
            xp = ts.namespace
            grid = get_grid(ts, sizes, -20.0, 20.0)
            idxs = get_idxs(ts, grid)
            coords = grid.to_coords(idxs)

            shape = ts.trainshape(*sizes)
            data = 2 * xp.exp(-xp.sum(coords**2, axis=0)) + 1
            train = ts.tensortrain(shape, data)
            lmap = ts.linear_map("i,i->i", train, train.shape)
            rhs = ts.full(shape, 1.0)

            solver = ts.gmres(subspace=3, nsteps=1, eps=1e-8)

            decomp = ts.svdecomposition(max_rank=15, cutoff=1e-15)
            strat = ts.sweeping_strategy(ncores=2, nsweeps=20)
            linsolver = ts.linsolver(
                rhs,
                lmap,
                solver=solver,
                decomposition=decomp,
                strategy=strat,
                method="dmrg",
            )
            guess = ts.full(shape, 1.0)
            guess = linsolver(guess)
            diff = xp.sum(
                (train.to_tensor() * guess.to_tensor() - rhs.to_tensor()) ** 2
            )
            self.assertLess(diff, 1e-7)

            decomp = ts.svdecomposition(max_rank=2, cutoff=1e-15)
            strat = ts.sweeping_strategy(ncores=1, nsweeps=2)

            linsolver = ts.linsolver(
                rhs,
                lmap,
                solver=solver,
                decomposition=decomp,
                strategy=strat,
                method="amen",
            )
            guess = ts.full(shape, 1.0)
            guess = linsolver(guess)
            diff = xp.sum(
                (train.to_tensor() * guess.to_tensor() - rhs.to_tensor()) ** 2
            )
            self.assertLess(diff, 1e-7)


if __name__ == "__main__":
    unittest.main()

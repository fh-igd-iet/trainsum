from math import prod
from typing import Optional, Callable, Generator
from copy import deepcopy
from concurrent.futures import ThreadPoolExecutor
from threadpoolctl import threadpool_limits

from .backend import (
    ArrayLike,
    namespace_of_arrays,
    get_index_dtype,
    shape,
    ArrayNamespace,
)

from .trainshape import TrainShape
from .trainbase import TrainBase
from .sweepingstrategy import SweepingStrategy
from .utils import namespace_of_trains
from .matrixleastsquares import MatrixLeastSquares
from .full import full

from .functionalcore import FunctionalCore
from .picore import PiCore
from .crossinterpolation import get_dtype, random_idxs, add_idxs, get_index as _get_index

class ParallelCrossInterpolation[T: ArrayLike]:
    solver: MatrixLeastSquares
    eps: float
    workers: int = 4
    threads_per_worker: int = 1
    _strat: SweepingStrategy

    @property
    def strategy(self) -> SweepingStrategy:
        return self._strat

    @strategy.setter
    def strategy(self, strat: SweepingStrategy) -> None:
        if strat.ncores != 2 or not strat.min_size is None:
            raise NotImplementedError(
                "Only SweepingStrategy with ncores=2 and min_size=0 is supported"
            )
        if strat.mode != "switch":
            raise NotImplementedError(
                "Only SweepingStrategy with mode='switch' is supported"
            )
        self._strat = strat

    def __init__(
        self,
        solver: MatrixLeastSquares,
        strategy: SweepingStrategy = SweepingStrategy(ncores=2, nsweeps=10, mode="switch"),
        eps: float = 1e-6,
        workers: int = 4,
        threads_per_worker: int = 1,
    ) -> None:
        self.solver = solver
        self.strategy = strategy
        self.eps = eps
        self.workers = workers
        self.threads_per_worker = threads_per_worker

    def __call__(
        self,
        xp: ArrayNamespace[T],
        func: Callable[[T], T],
        tshape: TrainShape,
        start_idxs: Optional[T] = None,
        callback: Optional[Callable[[int, float], bool]] = None,
    ) -> TrainBase[T]:
        train = full(xp, tshape, 0.0)
        train.dtype = get_dtype(xp, tshape, func)
        for sweep, eps in self._gen(func, train, start_idxs):
            if callback is not None and callback(sweep, eps):
                break
        return train

    def _gen(
        self,
        func: Callable[[T], T],
        train: TrainBase[T],
        start_idxs: Optional[T] = None,
    ) -> Generator[tuple[int, float]]:
        max_rank = 2 * self._strat.nsweeps + 1
        cross_gen = cross_interpolation(func, train, self.solver, max_rank, self.workers, self.threads_per_worker, start_idxs)
        eps = deepcopy(self.eps)
        try:
            for sweep in range(self._strat.nsweeps):
                err = next(cross_gen)
                yield sweep, err
                if err < eps:
                    break
            raise GeneratorExit

        except GeneratorExit:
            cross_gen.close()

def cross_interpolation[T: ArrayLike](
    func: Callable[[T], T],
    train: TrainBase[T],
    solver: MatrixLeastSquares,
    max_rank: int,
    workers: int,
    threads_per_worker: int,
    start_idxs: Optional[T] = None,
) -> Generator[float]:
    gen = cross_interpolation_gen(func, train, solver, max_rank, workers, threads_per_worker, start_idxs)
    next(gen)
    return gen


def cross_interpolation_gen[T: ArrayLike](
    func: Callable[[T], T],
    train: TrainBase[T],
    solver: MatrixLeastSquares,
    max_rank: int,
    workers: int,
    threads_per_worker: int,
    start_idxs: Optional[T] = None,
) -> Generator[float]:

    def func_(x: T) -> T:
        xp = namespace_of_arrays(x)
        x_ = xp.reshape(x, (x.shape[0], prod(shape(x)[1:])))
        res = func(x_)
        return xp.reshape(res, x.shape[1:])

    xp = namespace_of_trains(train)
    int_type = get_index_dtype(xp)
    dims, digits = train.shape.dims, train.shape.digits
    idx_array = lambda sh: xp.empty(
        (len(dims), sh), device=train.device, dtype=int_type
    )

    if start_idxs is None:
        sidxs = xp.asarray(random_idxs(dims), dtype=int_type)[:, xp.newaxis]
    else:
        sidxs = xp.astype(start_idxs, int_type)

    fcores = [FunctionalCore(dims, digits[0], idx_array(1), idx_array(max_rank))]
    for dgts in digits[1:-1]:
        fcores.append(
            FunctionalCore(dims, dgts, idx_array(max_rank), idx_array(max_rank))
        )
    fcores.append(FunctionalCore(dims, digits[-1], idx_array(max_rank), idx_array(1)))
    for i in range(shape(sidxs)[1]):
        idxs = xp.reshape(sidxs[:, i], (sidxs.shape[0], 1))
        add_idxs(dims, fcores, idxs)

    picores = [
        PiCore(fcores[i], fcores[i + 1], func_, train.dtype)
        for i in range(len(fcores) - 1)
    ]

    def evaluate_picore(idx: int) -> float:
        lcore, rcore, picore = (
            fcores[idx],
            fcores[idx+1],
            picores[idx],
        )
        picore.update_rows(lcore, rcore, func_)
        picore.update_cols(lcore, rcore, func_)
        err = picore.get_error(solver)

        idxs = _get_index(xp.argmax(err), err.shape)
        left = lcore.left.data[:, idxs[0]] + lcore.middle.data[:, idxs[1]]
        right = rcore.middle.data[:, idxs[2]] + rcore.right.data[:, idxs[3]]
        lcore.right.add(right)
        picore.set_col(right)
        rcore.left.add(left)
        picore.set_row(left)

        err_val = float(
            xp.linalg.vector_norm(err) / xp.linalg.vector_norm(picore._data[...])
        )
        return err_val


    err_val = xp.inf
    try:
        with threadpool_limits(threads_per_worker), ThreadPoolExecutor(max_workers=workers) as executor:
            errs = []
            while True:
                yield err_val

                futures = [executor.submit(evaluate_picore, i) for i in range(0, len(picores), 2)]
                errs.extend(future.result() for future in futures)
                futures = [executor.submit(evaluate_picore, i) for i in range(1, len(picores), 2)]
                errs.extend(future.result() for future in futures)

                err_val = sum(errs) / len(errs)
                errs.clear()

    except GeneratorExit:
        for i in range(len(picores) - 1):
            lcore, rcore, picore = fcores[i], fcores[i + 1], picores[i]
            picore.update_rows(lcore, rcore, func_)
            picore.update_cols(lcore, rcore, func_)

        data = [picores[0].left()]
        for i in range(1, len(fcores)):
            data.append(picores[i - 1].result_right(solver))
        for i in range(len(train.shape)):
            core_shape = (
                data[i].shape[0],
                *train.shape.middle(i),
                data[i].shape[-1],
            )
            data[i] = xp.reshape(data[i], core_shape)
        train.set_data(slice(0, len(data)), data)


def get_index[T: ArrayLike](idx: T, shape: T) -> T:
    xp = namespace_of_arrays(idx)
    res = xp.zeros((len(shape), idx.shape[0]), dtype=get_index_dtype(xp))
    for i in range(len(shape)):
        size = shape[len(shape) - 1 - i]
        res[len(shape)-1-i,:] = idx % size
        idx //= size
    return res

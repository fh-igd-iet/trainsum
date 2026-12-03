# Don't sort imports:
# ruff: noqa: I001

from typing import Literal, Sequence, overload, Any, Type, Callable, Optional
from types import NoneType
from dataclasses import dataclass
import h5py

from .backend import ArrayLike, get_index_dtype, get_namespace
from .direction import Direction
from .trainshape import trainshape as _trainshape, TrainShape
from .trainbase import TrainBase as TrainBase
from .tensortrain import TensorTrain, tensortrain as _tensortrain
from .digit import Digits
from .dimension import Dimension
from .domain import Domain
from .uniformgrid import UniformGrid
from .sweepingstrategy import SweepingStrategy
from .contractor import OptimizeKind, DEFAULT_OPTIMIZER

from .matrixdecomposition import MatrixDecomposition
from .matrixleastsquares import MatrixLeastSquares
from .matrixeigenvaluedecomposition import MatrixEigenvalueDecomposition
from .svdecomposition import SVDecomposition
from .randomsvdecomposition import RandomSVDecomposition
from .lstsqsolver import LstsqSolver
from .eighsolver import EigHSolver

from .backend import ArrayNamespace

from .digit import Digit
from .point import point as _point
from .region import region as _region
from .full import full as _full
from .rand import rand as _rand
from .exponential import exp as _exp
from .polyval import polyval as _polyval
from .trigonometric import sin as _sin, cos as _cos
from .toeplitz import toeplitz as _toeplitz
from .convolution import convolution_operator as _convolution_operator
from .shift import shift as _shift
from .slice import slice_operator as _slice_operator, slice_vector as _slice_vector
from .qft import (
    qft as _qft,
    iqft as _iqft,
    qftshift as _qftshift,
    iqftshift as _iqftshift,
    qftfreq as _qftfreq,
)
from .wavelet import dwt as _dwt, idwt as _idwt

from .io import write as _write
from .io import read as _read

from .linearmap import LinearMap as _LinearMap
from .lanczos import Lanczos
from .davidson import Davidson
from .eigsolver import EigSolver as _EigSolver
from .generalizedeigsolver import GeneralizedEigSolver as _GeneralizedEigSolver
from .localrange import LocalRange
from .localeigsolver import LocalEigSolver, LocalEigSolverResult
from .localgeneralizedeigsolver import LocalGeneralizedEigSolver, LocalGeneralizedEigSolverResult

from .gmres import GMRES
from .cg import CG
from .lsqr import LSQR
from .linsolver import LinSolver as _LinSolver
from .amensolver import AMEnSolver as _AMEnSolver
from .locallinsolver import LocalLinSolver, LocalLinSolverResult

from .parallel_crossinterpolation import ParallelCrossInterpolation
from .add import add
from .einsum import einsum as _einsum
from .einsum import EinsumExpression as _EinsumExpression
from .evaluate import EvaluateExpression as _EvaluationExpression, evaluate as _evaluate
from .min_max import MinMaxResult, min_max as _min_max
from .outer import outer

from .options import (
    EvaluationOptions,
    ExactOptions,
    DecompositionOptions,
    OptionType,
    VariationalOptions,
    NormationOptions,
    CrossOptions,
    SketchingOptions,
    set_options,
    get_options,
)
from .qrdecomposition import QRDecomposition

from .binarytrain import binary_train as _binary_train
from .integerequation import IntegerEquation
from .milpsolver import Solver, StandardSolver, StandardSolverArgs
from .linearintegerequation import LinearIntegerEquation
from .moduleintegerequation import ModuloIntegerEquation
from .rangeintegerequation import RangeIntegerEquation


def _get_bases(*ops) -> Sequence:
    ops_ = []
    for op in ops:
        if isinstance(op, TensorTrain):
            ops_.append(op._base)
        else:
            ops_.append(op)
    return ops_


class LinearMap[NDArray: ArrayLike]:
    """
    Linear map of qunatics tensor trains defined by an einsum expression.
    It serves as input to the EigSolver and LinSolver classes.
    """

    _map: _LinearMap

    def __init__(
        self,
        eq: str,
        *ops: TrainShape | NDArray | TensorTrain[NDArray],
        optimizer: OptimizeKind = DEFAULT_OPTIMIZER,
        explicit: bool = False,
    ) -> None:
        ops_ = _get_bases(*ops)
        self._map = _LinearMap(eq, *ops_, optimizer=optimizer, explicit=explicit)


@dataclass(init=False)
class EigSolver[NDArray: ArrayLike, T: LocalEigSolverResult]:
    """
    Variational eigenvalue solver for quantics tensor trains. The eigenvalue equation is\
defined by the provided linear maps. The DMRG algotihm is using the canonical format\
of tensor trains to map the global eigenvalue problem to a sequence of local problems,\
which are solved by the provided local solver. If the sweeping strategy has ncores>=2\
the decomposition is used to recover the single cores, thereby defining the rank.
    """

    @property
    def solver(self) -> LocalEigSolver[T]:
        """Iterative eigenvalue solver for the local problems."""
        return self._solver.solver

    @solver.setter
    def solver(self, value: LocalEigSolver[T]) -> None:
        self._solver.solver = value

    @property
    def decomposition(self) -> MatrixDecomposition:
        """Matrix decomposition for recovering single cores in multi-core sweeping strategies."""
        return self._solver.decomposition

    @decomposition.setter
    def decomposition(self, value: MatrixDecomposition) -> None:
        self._solver.decomposition = value

    @property
    def strategy(self) -> SweepingStrategy:
        """Sweeping strategy defining the order of the local problems and the number of cores to be optimized simultaneously."""
        return self._solver.strategy

    @strategy.setter
    def strategy(self, value: SweepingStrategy) -> None:
        self._solver.strategy = value

    @property
    def eps(self) -> float:
        """Convergence criterion."""
        return self._solver.eps

    @eps.setter
    def eps(self, value: float) -> None:
        self._solver.eps = value

    _solver: _EigSolver

    def __init__(
        self,
        *maps: LinearMap[NDArray],
        eps: float = 1e-10,
        solver: LocalEigSolver[T],
        decomposition: MatrixDecomposition,
        strategy: SweepingStrategy,
        optimizer: OptimizeKind,
    ) -> None:
        self._solver = _EigSolver(
            solver,
            *[m._map for m in maps],
            eps=eps,
            decomposition=decomposition,
            strategy=strategy,
            optimizer=optimizer,
        )

    def __call__(
        self,
        guess: TensorTrain[NDArray],
        states: Sequence[TensorTrain[NDArray]] = [],
        callback: Optional[Callable[[LocalRange, T], bool]] = None,
    ) -> TensorTrain[NDArray]:
        """
        Start with the sweeping DMRG algorithm to solve eigenvalues with an initial guess.
        The solution will be orthogonal to the provided states. The callback is called after
        each local problem is solved and can be used to monitor the convergence of the algorithm.
        Returning True from the callback will stop the algorithm.
        """
        base_states = [state._base for state in states]
        res = self._solver(guess._base, base_states, expr=True, callback=callback)
        return TensorTrain(res, copy_data=False)

@dataclass(init=False)
class GeneralizedEigSolver[NDArray: ArrayLike, T: LocalGeneralizedEigSolverResult]:
    """
    Variational eigenvalue solver for quantics tensor trains. The eigenvalue equation is\
defined by the provided linear maps. The DMRG algotihm is using the canonical format\
of tensor trains to map the global eigenvalue problem to a sequence of local problems,\
which are solved by the provided local solver. If the sweeping strategy has ncores>=2\
the decomposition is used to recover the single cores, thereby defining the rank.
    """

    @property
    def solver(self) -> LocalGeneralizedEigSolver[T]:
        """Iterative eigenvalue solver for the local problems."""
        return self._solver.solver

    @solver.setter
    def solver(self, value: LocalGeneralizedEigSolver[T]) -> None:
        self._solver.solver = value

    @property
    def decomposition(self) -> MatrixDecomposition:
        """Matrix decomposition for recovering single cores in multi-core sweeping strategies."""
        return self._solver.decomposition

    @decomposition.setter
    def decomposition(self, value: MatrixDecomposition) -> None:
        self._solver.decomposition = value

    @property
    def strategy(self) -> SweepingStrategy:
        """Sweeping strategy defining the order of the local problems and the number of cores to be optimized simultaneously."""
        return self._solver.strategy

    @strategy.setter
    def strategy(self, value: SweepingStrategy) -> None:
        self._solver.strategy = value

    @property
    def eps(self) -> float:
        """Convergence criterion."""
        return self._solver.eps

    @eps.setter
    def eps(self, value: float) -> None:
        self._solver.eps = value

    _solver: _GeneralizedEigSolver

    def __init__(
        self,
        left_maps: Sequence[LinearMap[NDArray]],
        right_maps: Sequence[LinearMap[NDArray]],
        eps: float,
        solver: LocalGeneralizedEigSolver[T],
        decomposition: MatrixDecomposition,
        strategy: SweepingStrategy,
        optimizer: OptimizeKind,
    ) -> None:
        self._solver = _GeneralizedEigSolver(
            solver,
            [m._map for m in left_maps],
            [m._map for m in right_maps],
            decomposition=decomposition,
            strategy=strategy,
            optimizer=optimizer,
            eps=eps,
        )

    def __call__(
        self,
        guess: TensorTrain[NDArray],
        states: Sequence[TensorTrain[NDArray]] = [],
        callback: Optional[Callable[[LocalRange, T], bool]] = None,
    ) -> TensorTrain[NDArray]:
        """
        Start with the sweeping DMRG algorithm to solve eigenvalues with an initial guess.
        The solution will be orthogonal to the provided states. The callback is called after
        each local problem is solved and can be used to monitor the convergence of the algorithm.
        Returning True from the callback will stop the algorithm.
        """
        base_states = [state._base for state in states]
        res = self._solver(guess._base, base_states, expr=True, callback=callback)
        return TensorTrain(res, copy_data=False)



@dataclass(init=False)
class LinSolver[NDArray: ArrayLike, T: LocalLinSolverResult]:
    """
    Variationally solve linear equation systems for quantics tensor trains. The equation is
    defined by the provided linear maps and the right hand side. Using the canonical format, the
    global linear problem is mapped to a sequence of local problems, which are solved by the provided
    local solver. If the sweeping strategy has ncores>=2 the decomposition is used to recover the
    single cores, thereby defining the rank. The method can be specified to use the DMRG algorithm
    or the AMEn algorithm.
    """

    @property
    def solver(self) -> LocalLinSolver[T]:
        """Iterative linear solver for the local problems."""
        return self._solver.solver

    @solver.setter
    def solver(self, value: LocalLinSolver[T]) -> None:
        self._solver.solver = value

    @property
    def decomposition(self) -> MatrixDecomposition:
        """Matrix decomposition for recovering single cores in multi-core sweeping strategies."""
        return self._solver.decomposition

    @decomposition.setter
    def decomposition(self, value: MatrixDecomposition) -> None:
        self._solver.decomposition = value

    @property
    def strategy(self) -> SweepingStrategy:
        """Sweeping strategy defining the order of the local problems and the number of cores to be optimized simultaneously."""
        return self._solver.strategy

    @strategy.setter
    def strategy(self, value: SweepingStrategy) -> None:
        self._solver.strategy = value

    @property
    def eps(self) -> float:
        """Convergence criterion."""
        return self._solver.eps

    @eps.setter
    def eps(self, value: float) -> None:
        self._solver.eps = value

    _solver: Any

    def __init__(
        self,
        rhs: TensorTrain[NDArray],
        *maps: LinearMap[NDArray],
        method: Literal["dmrg", "amen"],
        solver: LocalLinSolver,
        decomposition,
        strategy: SweepingStrategy,
        optimizer: OptimizeKind,
        random: Optional[tuple[Literal["uniform", "normal"], int]] = None,
    ) -> None:
        if method == "dmrg":
            self._solver = _LinSolver(
                solver,
                rhs._base,
                *[m._map for m in maps],
                decomposition=decomposition,
                strategy=strategy,
                optimizer=optimizer,
                random=random,
            )
        else:
            if random is not None:
                raise ValueError(
                    "AMEnSolver does not support randomization. Use method='dmrg' instead."
                )
            self._solver = _AMEnSolver(
                solver,
                rhs._base,
                *[m._map for m in maps],
                decomposition=decomposition,
                strategy=strategy,
                optimizer=optimizer,
            )

    def __call__(
        self,
        guess: TensorTrain[NDArray],
        callback: Optional[Callable[[LocalRange, T], bool]] = None,
    ) -> TensorTrain[NDArray]:
        """
        Start with the sweeping DMRG or AMEn algorithm to solve the linear equation system with an
        initial guess. The callback is called after each local problem is solved and can be used to
        monitor the convergence of the algorithm. Returning True from the callback will stop the algorithm.
        """
        res = self._solver(guess._base, callback=callback)
        return TensorTrain(res, copy_data=False)


class EinsumExpression:
    """Utility class for typing."""

    _expr: Callable

    def __init__(self, expr: Callable) -> None:
        self._expr = expr

    def __call__[T: TensorTrain](self, *ops: T) -> T:
        """Evaluate the einsum expression with the provided tensor trains as operands."""
        ops_ = _get_bases(*ops)
        base = self._expr(*ops_)
        return type(ops[0])(base, copy_data=False)


class EvaluateExpression:
    """Utility class for typing."""

    _expr: Callable

    def __init__(self, expr: Callable) -> None:
        self._expr = expr

    def __call__[T: Any](self, idxs: T, *ops: TensorTrain[T]) -> T:
        """Evaluate the einsum expression with the provided tensor trains as operands."""
        ops_ = _get_bases(*ops)
        base = self._expr(idxs, *ops_)
        return base


# -------------------------------------------------------------------------------------------------
# Construction wrapper
@dataclass(frozen=True)
class TrainSum[NDArray: Any]:
    #: Array namespace for the underlying array library.
    namespace: ArrayNamespace[NDArray]

    #: Internally used index type.
    index_type: Any

    def __init__(self, namespace: Any) -> None:
        object.__setattr__(self, "namespace", get_namespace(namespace))
        object.__setattr__(self, "index_type", get_index_dtype(self.namespace))

        set_options(self.decomposition(max_rank=25, cutoff=1e-10, ncores=2))
        set_options(self.cross(max_rank=50, eps=1e-10, solver=LstsqSolver()))
        set_options(self.evaluation())

    # -------------------------------------------------------------------------------------------------
    # base wrapper

    def domain(self, lower: float, upper: float) -> Domain:
        """
        Domain, defining a one dimensional interval.
        """
        return Domain(lower, upper)

    @overload
    def dimension(self, size: int, /) -> Dimension[NDArray]: ...
    @overload
    def dimension(self, bases: Sequence[int], /) -> Dimension[NDArray]: ...
    # implementation
    def dimension(self, size: int | Sequence[int], /) -> Dimension[NDArray]:
        """
        Quantized dimension, defined by a sequence of digits. If an integer is provided, it will be
        factorized into its prime factors to create the digits. Otherwise, the provided sequence of
        integers will be used as the bases of the digits.
        """
        return Dimension(size)

    @overload
    def uniform_grid(
        self, dim: Dimension, domain: Domain, /
    ) -> UniformGrid[NDArray]: ...
    @overload
    def uniform_grid(
        self, dims: Sequence[Dimension], domains: Sequence[Domain], /
    ) -> UniformGrid[NDArray]: ...
    # implementation
    def uniform_grid(self, dims: Any, domains: Any, /) -> UniformGrid[NDArray]:
        """
        Uniformly N-dimensional spaced grid.
        """
        return UniformGrid(dims, domains)

    @overload
    def trainshape(self, *dims: Dimension, digits: Sequence[Digits]) -> TrainShape: ...
    @overload
    def trainshape(
        self,
        *dims: int | Sequence[int] | Dimension,
        mode: Literal["full", "block", "interleaved", "interleaved_rear"] = "block",
    ) -> TrainShape: ...
    # implementation
    def trainshape(
        self,
        *dims: int | Sequence[int] | Dimension,
        mode: Literal["full", "block", "interleaved", "interleaved_rear"] = "block",
        digits: Optional[Sequence[Digits]] = None,
    ) -> TrainShape:
        """
        Base class describing the shape of a quantics tensor train.
        """
        return _trainshape(*dims, mode=mode, digits=digits)  # type: ignore

    def svdecomposition(
            self, max_rank: int, cutoff: float = 1e-10, relative: bool = False
    ) -> SVDecomposition[NDArray]:
        """
        Singular value decomposition for matrices.
        """
        return SVDecomposition(max_rank=max_rank, cutoff=cutoff, relative=relative)

    def rand_svdecomposition(
        self, max_rank: int
    ) -> RandomSVDecomposition[NDArray]:
        """
        Randomized singular value decomposition for matrices.
        """
        return RandomSVDecomposition(max_rank=max_rank)


    def qrdecomposition(self) -> QRDecomposition[NDArray]:
        """
        QR decomposition for matrices.
        """
        return QRDecomposition()

    def sweeping_strategy(
        self,
        ncores: int,
        nsweeps: int,
        mode: Literal["connected", "interleaved", "random", "switch"] = "connected",
    ) -> SweepingStrategy:
        """
        Strategy for sweeping through a tensor train.
        """
        return SweepingStrategy(ncores=ncores, nsweeps=nsweeps, mode=mode)

    # -------------------------------------------------------------------------------------------------
    # construction wrapper

    def point(self, shape: TrainShape, idxs: NDArray, inverse: bool = False) -> TensorTrain[NDArray]:
        """
        Construct the indicator tensor for one point.

        ``idxs`` contains one zero-based index for each dimension in ``shape``.
        The resulting tensor is one at that point and zero elsewhere. If
        ``inverse`` is true, it is one everywhere except at that point.
        """
        return TensorTrain(_point(self.namespace, shape, idxs, inverse), copy_data=False)

    def region(self, shape: TrainShape, *vals: tuple[int, int], inverse: bool = False) -> TensorTrain[NDArray]:
        """
        Construct the indicator tensor for an axis-aligned region.

        Each ``(dim_idx, dim_val)`` in ``vals`` fixes one dimension to the
        given zero-based index; dimensions not listed are unrestricted. Each
        dimension may be listed at most once, and negative indices count from
        the end of that dimension. If ``inverse`` is true, return the
        complement of the region indicator.
        """
        return TensorTrain(_region(self.namespace, shape, *vals, inverse=inverse), copy_data=False)

    def full(self, shape: TrainShape, value: float) -> TensorTrain[NDArray]:
        """
        :math:`f(x)=v`.\n
        Construct a quantics tensor train where all entries are set to the given value.
        The resulting TensorTrain will have rank one.
        """
        return TensorTrain(_full(self.namespace, shape, value), copy_data=False)

    def rand(
        self,
        shape: TrainShape,
        max_rank: int, /
    ) -> TensorTrain[NDArray]:
        """
        Construct a random quantics tensor train with uniformly sampled cores.

        Core entries are sampled uniformly from ``[-0.5, 0.5)``. ``max_rank``
        sets an upper bound on the train's internal ranks; ranks are also
        limited by the maximum possible ranks for ``shape``.
        """
        return TensorTrain(
            _rand(self.namespace, shape, max_rank, "uniform"), copy_data=False
        )

    def randn(
        self,
        shape: TrainShape,
        max_rank: int, /
    ) -> TensorTrain[NDArray]:
        """
        Construct a random quantics tensor train with normally sampled cores.

        Core entries are sampled from the standard normal distribution.
        ``max_rank`` sets an upper bound on the train's internal ranks; ranks
        are also limited by the maximum possible ranks for ``shape``.
        """
        return TensorTrain(
            _rand(self.namespace, shape, max_rank, "normal"), copy_data=False
        )

    def exp(
        self, grid: UniformGrid, factor: float, offset: float
    ) -> TensorTrain[NDArray]:
        """
        :math:`f(x)=e^{a(x-x_0)}`.\n
        Construct a quantics tensor train representing an exponential function.
        The provided grid has to be one-dimensional. The resulting TensorTrain will have rank one.
        """
        return TensorTrain(_exp(self.namespace, grid, factor, offset), copy_data=False)

    def polyval(
        self, grid: UniformGrid, coeffs: Sequence[float], offset: float
    ) -> TensorTrain[NDArray]:
        """
        :math:`f(x)=\\sum_i{v_i(x-x_0)^i}`.\n
        Construct a quantics tensor train representing a polynomial on the given grid.
        The provided grid has to be one-dimensional.The resulting TensorTrain will have the rank len(coeffs)+1.
        """
        return TensorTrain(
            _polyval(self.namespace, grid, coeffs, offset), copy_data=False
        )

    def sin(
        self, grid: UniformGrid, factor: float, offset: float
    ) -> TensorTrain[NDArray]:
        """
        :math:`f(x)=\\sin{\\left(a(x-x_0)\\right)}`.\n
        Construct a quantics tensor train representing a sine on the given grid.
        The provided grid has to be one-dimensional.The resulting TensorTrain will have the rank 2.
        """
        return TensorTrain(_sin(self.namespace, grid, factor, offset), copy_data=False)

    def cos(
        self, grid: UniformGrid, factor: float, offset: float
    ) -> TensorTrain[NDArray]:
        """
        :math:`f(x)=\\cos{\\left(a(x-x_0)\\right)}`.\n
        Construct a quantics tensor train representing a cosine on the given grid.
        The provided grid has to be one-dimensional.The resulting TensorTrain will have the rank 2.
        """
        return TensorTrain(_cos(self.namespace, grid, factor, offset), copy_data=False)

    def shift(
        self,
        dim: Dimension | tuple[Dimension, Dimension] | TrainShape,
        shift: int | Sequence[int],
    ) -> TensorTrain[NDArray]:
        """
        Generic shift matrix. Positive shifts correspond to shifts to the right, negative
        shifts correspond to shifts to the left. If circular is set to True the shift matrix will be
        circular. The resulting tensor train is rank 2.
        """
        return TensorTrain(_shift(self.namespace, dim, shift), copy_data=False)

    def toeplitz(
        self, dim: Dimension, mode: Literal["full", "lower", "upper", "circular"]
    ) -> TensorTrain[NDArray]:
        """
        Three dimensional Toeplitz tensor. The tensor can be used to create toeplitz matrices
        by contracting the first dimension with a vector. With mode='full' the resulting matrix is a full
        toeplitz matrix, where every diagonal is set one value of the vector. 'lower' and 'upper' correspond
        to lower and upper triangular toeplitz matrices. mode='circular' results in the sum of the lower and
        upper triangular toeplitz matrices. The resulting tensor train is rank 2.
        """
        return TensorTrain(_toeplitz(self.namespace, dim, mode), copy_data=False)

    def convolution_operator(
        self, dim1: Dimension, dim2: Dimension, mode: Literal["full", "same"],
        ) -> TensorTrain[NDArray]:
        """
        Convolution operator for two dimensions. The operator can be used to convolve a vector with a
        kernel by the einsum expression 'ijk,j,k->i'.
        """
        return TensorTrain(_convolution_operator(self.namespace, dim1, dim2, mode), copy_data=False)

    def dwt(self, dim: Dimension, coeffs: Sequence[float]) -> TensorTrain[NDArray]:
        """
        Wavelet transformation matrix as a quantics tensor train.
        Coeffs define the low-pass filter coefficients defining the wavelet.
        The wavelet is constructed exact.
        Application of the train results in [approximations | details] coefficients.
        Note: no padding used, thus the extremes might differ from `pywt`.
        """
        return TensorTrain(_dwt(self.namespace, dim, coeffs), copy_data=False)

    def idwt(self, dim: Dimension, coeffs: Sequence[float]) -> TensorTrain[NDArray]:
        """
        Inverse wavelet transformation matrix as a quantics tensor train.
        Coeffs define the low-pass filter coefficients defining the wavelet.
        The wavelet is constructed exact.
        Application of the train results in [approximations | details] coefficients.
        Note: no padding used, thus the extremes might differ from `pywt`.
        """
        return TensorTrain(_idwt(self.namespace, dim, coeffs), copy_data=False)

    def slice_vector(self, dim: Dimension, slc: slice) -> TensorTrain[NDArray]:
        """
        Binary vector defined by a slice.
        Constructs binary vector, where all entries defined by the slice are 1 and all other are zero,
        as quantics tensor train.
        """
        return TensorTrain(_slice_vector(self.namespace, dim, slc), copy_data=False)

    def slice_operator(self, dim: Dimension, slc: slice) -> TensorTrain[NDArray]:
        """
        Binary operator defined by a slice.
        Constructs an operator, that preserves the entries defined by the slice and copies them into a new tensor train.
        """
        return TensorTrain(_slice_operator(self.namespace, dim, slc), copy_data=False)

    @overload
    def tensortrain(
        self,
        shape: TrainShape,
        data: Callable[[NDArray], NDArray],
        start_idxs: Optional[NDArray] = None,
        /,
    ) -> TensorTrain[NDArray]: ...
    @overload
    def tensortrain(
        self, shape: TrainShape, data: Sequence[NDArray], /
    ) -> TensorTrain[NDArray]: ...
    @overload
    def tensortrain(
        self, shape: TrainShape, data: NDArray, /
    ) -> TensorTrain[NDArray]: ...
    # implementation
    def tensortrain(
        self,
        shape: TrainShape,
        data: NDArray | Sequence[NDArray] | Callable[[NDArray], NDArray],
        start_idxs: Optional[NDArray] = None,
        /,
    ) -> TensorTrain[NDArray]:
        """
        Construct generic quantics tensor trains from some provided data. If data is a function the tensor
        train will be constructed by a cross interpolation (cross context manager). If it is a tensor it will
        be decomposed (einsum context manager). A sequence of tensors are interpreted as the cores of the
        tensor train.
        """
        return _tensortrain(shape, data, start_idxs, self.namespace)  # type: ignore

    # -------------------------------------------------------------------------------------------------
    # binary train wrapper

    def binary_train(self, shape: Sequence[Dimension] | TrainShape, eqs: Sequence[IntegerEquation], use_gram: bool = False) -> TensorTrain[NDArray]:
        """
        Construct a tensor train from a sequence of integer equations. The resulting tensor train
        has entries 1 at the indices where all equations are satisfied and zero otherwise.
        """
        if not isinstance(shape, TrainShape):
            shape = tuple(shape)
        return TensorTrain(_binary_train(self.namespace, shape, eqs, use_gram), copy_data=False)

    def linear_integer_equation(
            self,
            dims: Sequence[Dimension],
            coeffs: Sequence[int],
            rhs: int,
            solver: Solver = StandardSolver(**StandardSolverArgs),
            method: Literal["necessary", "dp", "ilp", "ilp-carry", "auto"] = "auto",
        ) -> LinearIntegerEquation:
        """
        Linear integer equation: :math:`\\sum^N_i c_i x_i = \\Delta`. :math:`c_i` are integer coefficients,
        :math:`x_i` are the dimensions and :math:`\\Delta` is the right hand side.

        ILP methods use SciPy by default. Pass a ScipySolver to configure it,
        or a PuLP solver instance to use PuLP. Inconclusive solves retain slices.
        """
        return LinearIntegerEquation(tuple(dims), tuple(coeffs), rhs, solver, method)

    def modulo_integer_equation(
            self,
            dims: Sequence[Dimension],
            coeffs: Sequence[int],
            rhs: int,
            solver: Solver = StandardSolver(**StandardSolverArgs),
            method: Literal["dp", "ilp", "contiguous", "auto"] = "contiguous",
        ) -> ModuloIntegerEquation:
        """
        Modulo integer equation: :math:`\\sum^N_i c_i x_i \\mod m = \\Delta`. :math:`c_i` are integer coefficients,
        :math:`x_i` are the dimensions, :math:`m` is the product of the sizes of the dimensions and :math:`\\Delta` is the right hand side.

        ILP methods use SciPy by default. Pass a ScipySolver to configure it,
        or a PuLP solver instance to use PuLP. Inconclusive feasibility solves
        retain slices; inconclusive equality checks do not prove equality.
        """
        return ModuloIntegerEquation(tuple(dims), tuple(coeffs), rhs, solver, method)

    def range_integer_equation(
            self,
            dims: Sequence[Dimension],
            lower: Sequence[int],
            upper: Sequence[int],
        ) -> RangeIntegerEquation:
        """
        Range integer equation: :math:`l_i \\leq x_i \\leq u_i`. :math:`x_i` are the dimensions, :math:`l_i` and
        :math:`u_i` are the lower and upper bounds for the dimensions, respectively.
        """
        return RangeIntegerEquation(tuple(dims), tuple(lower), tuple(upper))


    # -------------------------------------------------------------------------------------------------
    # fourier transform wrapper

    def qft(
        self,
        dim: Dimension,
        norm: Literal["backward", "ortho", "forward"] = "backward",
        decomp: MatrixDecomposition = SVDecomposition(max_rank=16)
    ) -> TensorTrain[NDArray]:
        """
        Quantum fourier transformation matrix as a quantics tensor train.
        The qft is constructed approximately using a decomposition algorithm for
        a specified dimension. The decomposition can be specified to control the
        accuracy of the resulting transformation.
        """
        return TensorTrain(_qft(self.namespace, dim, norm, decomp), copy_data=False)

    def iqft(
        self,
        dim: Dimension,
        norm: Literal["backward", "ortho", "forward"] = "backward",
        decomp: MatrixDecomposition = SVDecomposition(max_rank=16)
    ) -> TensorTrain[NDArray]:
        """
        Inverse quantum fourier transformation matrix as a quantics tensor train.
        The construction is the same as for qft, but the result is complex conjugated.
        As for the qft, the decomposition can be specified to control the accuracy of
        the resulting transformation.
        """
        return TensorTrain(_iqft(self.namespace, dim, norm, decomp), copy_data=False)

    def qftshift(
        self, train: TensorTrain[NDArray], axis: int = 0
    ) -> TensorTrain[NDArray]:
        """
        Shift the zero frequencies to the middle of the spectrum.
        Only works for dimensions with a binary leading bit.
        """
        return TensorTrain(_qftshift(train._base, axis), copy_data=False)

    def iqftshift(
        self, train: TensorTrain[NDArray], axis: int = 0
    ) -> TensorTrain[NDArray]:
        """
        Inverse of the qftshift.
        Only works for dimensions with a binary leading bit.
        """
        return TensorTrain(_iqftshift(train._base, axis), copy_data=False)

    def qftfreq(self, dim: Dimension, d: float = 1.0) -> TensorTrain[NDArray]:
        """
        Sample frequencies for the quantum fourier transform.
        """
        return TensorTrain(_qftfreq(self.namespace, dim, d), copy_data=False)


    # -------------------------------------------------------------------------------------------------
    # io wrapper

    @overload
    def write(self, group: h5py.Group, obj: Digit) -> None: ...
    @overload
    def write(self, group: h5py.Group, obj: Dimension) -> None: ...
    @overload
    def write(self, group: h5py.Group, obj: TrainShape) -> None: ...
    @overload
    def write(self, group: h5py.Group, obj: Domain) -> None: ...
    @overload
    def write(self, group: h5py.Group, obj: UniformGrid) -> None: ...
    @overload
    def write(self, group: h5py.Group, obj: TensorTrain[NDArray]) -> None: ...
    # implementation
    def write(self, group: h5py.Group, obj: Any) -> None:
        """
        Write a quantics tensor train or a uniform grid to a hdf5 group.
        """
        if isinstance(obj, TensorTrain):
            _write(group, obj._base)
        else:
            _write(group, obj)

    @overload
    def read(self, group: h5py.Group, cls: Type[Digit]) -> Digit: ...
    @overload
    def read(self, group: h5py.Group, cls: Type[Dimension]) -> Dimension: ...
    @overload
    def read(self, group: h5py.Group, cls: Type[TrainShape]) -> TrainShape: ...
    @overload
    def read(self, group: h5py.Group, cls: Type[Domain]) -> Domain: ...
    @overload
    def read(self, group: h5py.Group, cls: Type[UniformGrid]) -> UniformGrid: ...
    @overload
    def read(
        self, group: h5py.Group, cls: Type[TensorTrain[NDArray]]
    ) -> TensorTrain[NDArray]: ...
    # implementation
    def read(self, group: h5py.Group, cls: Any) -> Any:
        """
        Read a quantics tensor train or a uniform grid to a hdf5 group.
        """
        if cls == TensorTrain:
            base = _read(group, TrainBase, self.namespace)
            return TensorTrain(base, copy_data=False)
        return _read(group, cls)

    # -------------------------------------------------------------------------------------------------
    # tensorized solver wrapper

    def linear_map(
        self,
        eq: str,
        *ops: TrainShape | NDArray | TensorTrain[NDArray],
        optimizer: OptimizeKind = DEFAULT_OPTIMIZER,
        explicit: bool = False,
    ) -> LinearMap[NDArray]:
        """Linear map for variational solvers."""
        return LinearMap(eq, *ops, optimizer=optimizer, explicit=explicit)

    def lanczos(
        self,
        *,
        nsteps: int = 1,
        subspace: int = 3,
        eps: float = 1e-8,
        solver: MatrixEigenvalueDecomposition = EigHSolver(),
    ) -> Lanczos:
        """
        Lanczos iterative eigenvalue solver.
        """
        return Lanczos(nsteps=nsteps, subspace=subspace, eps=eps, solver=solver)

    def davidson(
        self,
        *,
        nsteps: int = 1,
        subspace: int = 3,
        eps: float = 1e-8,
        eps_value: float = 1e-8,
        tol: float = 1e-12,
        solver: MatrixEigenvalueDecomposition = EigHSolver(),
    ) -> Davidson:
        """
        Davidson iterative eigenvalue solver.
        """
        return Davidson(
            nsteps=nsteps,
            subspace=subspace,
            eps=eps,
            eps_value=eps_value,
            tol=tol,
            solver=solver,
        )

    def gmres(
        self,
        *,
        nsteps: int = 10,
        subspace: int = 10,
        eps: float = 1e-8,
        solver: MatrixLeastSquares = LstsqSolver(),
    ) -> GMRES:
        """
        GMRES iterative linear solver.
        """
        return GMRES(nsteps=nsteps, subspace=subspace, eps=eps, solver=solver)

    def lsqr(
        self,
        *,
        nsteps: int = 10,
        eps: float = 1e-8,
    ) -> LSQR:
        """
        LSQR iterative linear solver.
        """
        return LSQR(nsteps=nsteps, atol=eps, btol=eps)

    def cg(
        self,
        *,
        nsteps: int = 10,
        atol: float = 1e-8,
        btol: float = 1e-8,
        true_residuals: bool = False,
        precondition: bool = False,
    ) -> CG:
        """
        Conjugate gradient iterative linear solver.
        """
        return CG(
            nsteps=nsteps,
            atol=atol,
            btol=btol,
            true_residuals=true_residuals,
            precondition=precondition
        )



    def eigsolver[T: LocalEigSolverResult](
        self,
        *maps: LinearMap[NDArray],
        eps: float = 1e-10,
        solver: LocalEigSolver[T] = Lanczos(),
        decomposition=SVDecomposition(),
        strategy: SweepingStrategy = SweepingStrategy(ncores=2, nsweeps=10),
        optimizer: OptimizeKind = DEFAULT_OPTIMIZER,
    ) -> EigSolver[NDArray, LocalEigSolverResult]:
        """
        Variational eigenvalue solver for quantics tensor trains.
        """
        return EigSolver(
            *maps,
            eps=eps,
            solver=solver,
            decomposition=decomposition,
            strategy=strategy,
            optimizer=optimizer,
        )

    def generalized_eigsolver[T: LocalGeneralizedEigSolverResult](
        self,
        left_maps: Sequence[LinearMap[NDArray]],
        right_maps: Sequence[LinearMap[NDArray]],
        eps: float = 1e-10,
        solver: LocalGeneralizedEigSolver[T] = Davidson(),
        decomposition=SVDecomposition(),
        strategy: SweepingStrategy = SweepingStrategy(ncores=2, nsweeps=10),
        optimizer: OptimizeKind = DEFAULT_OPTIMIZER,
    ) -> GeneralizedEigSolver[NDArray, LocalGeneralizedEigSolverResult]:
        """
        Variational eigenvalue solver for quantics tensor trains.
        """
        return GeneralizedEigSolver(
            left_maps,
            right_maps,
            eps=eps,
            solver=solver,
            decomposition=decomposition,
            strategy=strategy,
            optimizer=optimizer,
        )

    def linsolver[T: LocalLinSolverResult](
        self,
        rhs: TensorTrain[NDArray],
        *maps: LinearMap[NDArray],
        method: Literal["dmrg", "amen"] = "dmrg",
        solver: LocalLinSolver[T] = GMRES(),
        decomposition=SVDecomposition(),
        strategy: SweepingStrategy = SweepingStrategy(ncores=2, nsweeps=10),
        optimizer: OptimizeKind = DEFAULT_OPTIMIZER,
        random: Optional[tuple[Literal["uniform", "normal"], int]] = None,
    ) -> LinSolver[NDArray, T]:
        """
        Variational linear solver for quantics tensor trains. Note that the meaning of the
        decomposition differs for the DMRG and AMEn algorithms. For DMRG it is used to recover
        single cores in multi-core sweeping strategies, thereby defining the rank. For AMEn it is
        used for the enrichment step, so the rank grows with 2*max_rank in each step.
        """
        return LinSolver(
            rhs,
            *maps,
            method=method,
            solver=solver,
            decomposition=decomposition,
            strategy=strategy,
            optimizer=optimizer,
            random=random,
        )

    # -------------------------------------------------------------------------------------------------
    # operation wrapper

    def parallel_cross_interpolate(
        self,
        shape: TrainShape,
        func: Callable[[NDArray], NDArray],
        start_idxs: Optional[NDArray] = None,
        workers: int = 1,
        threads_per_worker: int = 1,
        callback: Optional[Callable[[int, float], bool]] = None,
    ) -> TensorTrain[NDArray]:
        """
        Construct a quantics tensor train from some provided data by parallel cross interpolation.
        The data is provided as a function that takes an array of indices and returns the corresponding values.
        The resulting tensor train will be constructed in parallel using the specified number of workers and threads per worker.
        Works only for free-threaded Python.
        """
        opts = get_options(self.namespace, OptionType.CROSS)
        strategy = SweepingStrategy(ncores=2, nsweeps=2*opts.strategy.nsweeps+1, mode="switch")
        cross = ParallelCrossInterpolation(
            solver=opts.solver,
            strategy=strategy,
            eps=opts.eps,
            workers=workers,
            threads_per_worker=threads_per_worker,
        )
        base = cross(self.namespace, func, shape, start_idxs=start_idxs, callback=callback)
        return TensorTrain(base, copy_data=False)

    def einsum(
        self,
        eq: str,
        *ops: NDArray | TensorTrain[NDArray],
        result_shape: NoneType | TrainShape = None,
    ) -> TensorTrain[NDArray]:
        """
        Perform an einsum operation. The resulting tensor train will always be as exact as possible
        (in the sense of the least indices are contracted together) unless a result shape is provided.
        In that case, the resulting tensor train will be decomposed to fit the provided shape. Disconnected
        einsum graphs like 'i,j->i,j' are not allowed due to the ambiguity of the resulting shape. For
        this type of operation either use the extend method of TensorTrain or explicitely formulate the
        expression 'ij,i,j->ij' with ij as tensor train that only has ones.
        Affected by einsum context manager.
        """
        #bases = [op._base if isinstance(op, TensorTrain) else op for op in ops]
        ops_ = _get_bases(*ops)
        res = _einsum(eq, *ops_, result_shape=result_shape)
        if not isinstance(res, TrainBase):
            return res
        return TensorTrain(res, copy_data=False)

    def einsum_expression(
        self,
        eq: str,
        *ops: tuple[int,...] | TrainShape,
        result_shape: NoneType | TrainShape = None,
    ) -> EinsumExpression:
        """
        Create an einsum expression to be used with tensor trains. The expression is optimized
        with the ranks of the provided operands. Affected by einsum context manager.
        """
        expr = _EinsumExpression(self.namespace, eq, *ops, result_shape=result_shape)
        return EinsumExpression(expr)

    def evaluate(
        self,
        eq: str,
        idxs: NDArray,
        *ops: NDArray | TensorTrain[NDArray],
    ) -> NDArray:
        """
        Perform an evaluation at idxs of an einsum expression. Affected by einsum context manager.
        """
        return _evaluate(idxs, *[op._base for op in ops], eq=eq)

    def evaluate_expression(
        self,
        eq: str,
        *ops: tuple[int,...] | TrainShape,
    ) -> EvaluateExpression:
        """
        Create an evaluation expression to be used with tensor trains. The expression is optimized
        with the ranks of the provided operands. Affected by einsum context manager.
        """
        expr = _EvaluationExpression(self.namespace, eq, *ops)
        return EvaluateExpression(expr)

    def min_max(self, train: TensorTrain[NDArray], num: int) -> MinMaxResult[NDArray]:
        """
        Calculate the minimum and maximum values and indices.
        """
        return _min_max(train._base, num)

    def add(
        self,
        train1: NDArray | TensorTrain[NDArray],
        train2: NDArray | TensorTrain[NDArray],
        *trains: NDArray | TensorTrain[NDArray],
    ) -> TensorTrain[NDArray]:
        """
        Add multiple tensor trains. Affected by einsum context manager.
        """
        ops_ = _get_bases(train1._base, train2._base, *[train._base for train in trains])
        base = add(*ops_)
        return TensorTrain(base, copy_data=False)

    def outer(self, *trains: TensorTrain[NDArray]) -> TensorTrain[NDArray]:
        """
        Form the outer product of multiple tensor trains by fusing them.
        """
        base = outer(*[train._base for train in trains])
        return TensorTrain(base, copy_data=False)

    # -------------------------------------------------------------------------------------------------
    # default options

    def exact(self, optimizer: OptimizeKind = DEFAULT_OPTIMIZER) -> ExactOptions:
        """
        Exact einsum operations.
        """
        return ExactOptions(namespace=self.namespace, optimizer=optimizer)

    @overload
    def normation[T: MatrixDecomposition](
        self,
        decomposition: T,
        max_rank: int,
        cutoff: float = 1e-15,
        direction: Direction = Direction.TO_RIGHT,
        optimizer: OptimizeKind = DEFAULT_OPTIMIZER,
    ) -> NormationOptions[T]: ...
    @overload
    def normation(
        self,
        *,
        max_rank: int,
        cutoff: float = 0.0,
        direction: Direction = Direction.TO_RIGHT,
        optimizer: OptimizeKind = DEFAULT_OPTIMIZER,
    ) -> NormationOptions[QRDecomposition[NDArray]]: ...
    def normation(
        self,
        max_rank: int,
        cutoff: float = 1e-15,
        optimizer: OptimizeKind = DEFAULT_OPTIMIZER,
        direction: Direction = Direction.TO_RIGHT,
        decomposition: Optional[Any] = None,
    ) -> NormationOptions[Any]:
        """
        Normated einsum operations.
        """
        if decomposition is None:
            decomposition = QRDecomposition()

        return NormationOptions(
            namespace=self.namespace,
            decomposition=decomposition,
            optimizer=optimizer,
            max_rank=max_rank,
            cutoff=cutoff,
            direction=direction,
        )

    @overload
    def decomposition[T: MatrixDecomposition](
        self,
        *,
        decomposition: T,
        ncores: int = 2,
        optimizer: OptimizeKind = DEFAULT_OPTIMIZER,
        direction: Direction = Direction.TO_RIGHT,
    ) -> DecompositionOptions[T]: ...
    @overload
    def decomposition(
        self,
        *,
        max_rank: int,
        cutoff: float = 0.0,
        ncores: int = 2,
        optimizer: OptimizeKind = DEFAULT_OPTIMIZER,
        direction: Direction = Direction.TO_RIGHT,
    ) -> DecompositionOptions[SVDecomposition[NDArray]]: ...
    def decomposition(
        self,
        *,
        max_rank: int = 0,
        decomposition: Optional[Any] = None,
        cutoff: float = 0.0,
        ncores: int = 2,
        optimizer: OptimizeKind = DEFAULT_OPTIMIZER,
        direction: Direction = Direction.TO_RIGHT,
    ) -> DecompositionOptions[Any]:
        """
        Einsum operations based on matrix decompositions. One can provide either a decomposition object
        or paramters for a singular value decomposition (max_rank, cutoff). ncores specifies the number
        of cores to be used for the sweeping strategy.
        """
        if decomposition is None:
            decomposition = SVDecomposition(max_rank=max_rank, cutoff=cutoff)
        strat = SweepingStrategy(ncores=ncores)
        return DecompositionOptions(
            namespace=self.namespace,
            decomposition=decomposition,
            strategy=strat,
            optimizer=optimizer,
            direction=direction,
        )

    @overload
    def variational[T: MatrixDecomposition](
        self,
        *,
        decomposition: T,
        ncores: int = 2,
        nsweeps: int = 1,
        optimizer: OptimizeKind = DEFAULT_OPTIMIZER,
    ) -> VariationalOptions[T]: ...
    @overload
    def variational(
        self,
        *,
        max_rank: int,
        cutoff: float = 0.0,
        ncores: int = 2,
        nsweeps: int = 1,
        optimizer: OptimizeKind = DEFAULT_OPTIMIZER,
    ) -> VariationalOptions[SVDecomposition[NDArray]]: ...
    def variational(
        self,
        *,
        max_rank: int = 50,
        cutoff: float = 0.0,
        decomposition: Optional[Any] = None,
        ncores: int = 2,
        nsweeps: int = 1,
        optimizer: OptimizeKind = DEFAULT_OPTIMIZER,
    ) -> VariationalOptions:
        """
        Variational einsum operations. One can provide either a decomposition object or
        paramters for a singular value decomposition (max_rank, cutoff). ncores and nsweeps
        specify the sweeping strategy.
        """
        if decomposition is None:
            decomposition = SVDecomposition(max_rank=max_rank, cutoff=cutoff)
        strat = SweepingStrategy(ncores=ncores, nsweeps=nsweeps)
        return VariationalOptions(
            namespace=self.namespace,
            decomposition=decomposition,
            strategy=strat,
            optimizer=optimizer,
        )

    def sketching(
        self,
        *,
        rank: int = 6,
        stack_size: int = 1,
        seed: int | None = None,
        distribution: Literal[
            "gaussian", "uniform", "stiefel"
        ] = "gaussian",
        direction: Direction = Direction.TO_RIGHT,
        optimizer: OptimizeKind = DEFAULT_OPTIMIZER,
    ) -> SketchingOptions:
        """
        Sketched einsum operations.
        """
        return SketchingOptions(
            namespace=self.namespace,
            optimizer=optimizer,
            stack_size=stack_size,
            rank=rank,
            seed=seed,
            random_distribution=distribution,
            direction=direction,
        )

    @overload
    def cross(
        self, *,
        strategy: SweepingStrategy,
        eps: float,
        solver: Optional[MatrixLeastSquares] = None,
        callback: Optional[Callable[[LocalRange, float], None]] = None
    ) -> CrossOptions: ...
    @overload
    def cross(
        self, *,
        max_rank: int,
        eps: float,
        solver: Optional[MatrixLeastSquares] = None,
        callback: Optional[Callable[[LocalRange, float], None]] = None
    ) -> CrossOptions: ...
    def cross(
        self, *,
        max_rank: Optional[int] = None,
        strategy: Optional[SweepingStrategy] = None,
        eps: float,
        solver: Optional[MatrixLeastSquares] = None,
        callback: Optional[Callable[[LocalRange, float], None]] = None
    ) -> CrossOptions:
        """
        Manager for cross interpolation based operations. max_rank specifies the sweeping
        strategy to be employed. eps and solver are passed to CrossOptions.
        """
        if solver is None:
            solver = LstsqSolver()
        if strategy is None and max_rank is not None:
            strat = SweepingStrategy(ncores=2, nsweeps=max_rank // 2 - 1)
        elif strategy is not None:
            strat = strategy
            strat.ncores = 2
        else:
            raise ValueError("Either max_rank or strategy must be provided.")
        return CrossOptions(
            namespace=self.namespace,
            strategy=strat,
            eps=eps,
            solver=solver,
            callback=callback,
        )

    def evaluation(
        self,
        *,
        chunk_size: int = 1024,
        optimizer: OptimizeKind = DEFAULT_OPTIMIZER,
    ) -> EvaluationOptions:
        """
        Manager for evaluate operations.
        """
        return EvaluationOptions(
            namespace=self.namespace, chunk_size=chunk_size, optimizer=optimizer
        )

    def set_options(
        self,
        options: ExactOptions
        | DecompositionOptions
        | VariationalOptions
        | CrossOptions
        | NormationOptions
        | SketchingOptions
        | EvaluationOptions,
    ) -> None:
        """
        Set options globally. The options are stored in a thread local variable and are
        used by the einsum, add, cross and evaluate operations.
        """
        set_options(options)

    def get_options(
        self, otype: OptionType
    ) -> (
        ExactOptions
        | DecompositionOptions
        | VariationalOptions
        | CrossOptions
        | NormationOptions
        | SketchingOptions
        | EvaluationOptions
    ):
        """
        Get the current options.
        """
        return get_options(self.namespace, otype)

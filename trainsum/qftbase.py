from typing import Literal
from copy import deepcopy

from .backend import ArrayNamespace, ArrayLike
from .matrixdecomposition import MatrixDecomposition
from .dimension import Dimension
from .trainshape import TrainShape
from .trainbase import TrainBase

from .sweepingstrategy import SweepingStrategy
from .svdecomposition import SVDecomposition
from .einsumexpression import EinsumExpression
from .exactaddition import ExactAddition
from .full import full

def fourier_shape(dim: Dimension) -> TrainShape:
    dim1 = Dimension([d.base for d in dim])
    dim2 = Dimension([d.base for d in dim])
    digits = []
    for i in range(len(dim)):
        digits.append((dim1[i], dim2[-i-1]))
    return TrainShape([dim1, dim2], digits)

def qft_base[T: ArrayLike](
    xp: ArrayNamespace[T],
    dim: Dimension,
    factor: float | complex,
    row_offset: float = 0,
    col_offset: float = 0,
    decomp: MatrixDecomposition = SVDecomposition(max_rank=16),
) -> TrainBase:
    layers = [qft_layer(xp, dim, i, factor, row_offset, col_offset) for i in range(len(dim))]

    strat = SweepingStrategy(ncores=2)
    ref_shape = deepcopy(layers[0].shape)
    ref_shape.ranks = 16
    layer_shape = deepcopy(layers[0].shape)
    layer_shape.ranks = 2
    expr = EinsumExpression(
        "ab,ab->ab",
        ref_shape,
        layer_shape,
        method="decomposition",
        decomposition=decomp,
        strategy=strat,
    )

    res = layers[0]
    for l in layers[1:]:
        res = expr(res, l)
        if not isinstance(res, TrainBase):
            raise ValueError("Expected a TrainBase as result here.")
    #res.data[0][...] /= xp.sqrt(xp.asarray(dim.size()))
    return res

def qft_layer[T: ArrayLike](
    xp: ArrayNamespace[T],
    dim: Dimension,
    idx: int,
    factor: complex,
    row_offset: float = 0,
    col_offset: float = 0,
) -> TrainBase[T]:
    info = xp.__array_namespace_info__()
    ctype = info.dtypes()["complex128"]

    ref_xi = dim[idx].factor
    rank = dim[idx].base

    dims = (
        Dimension([d.base for d in dim]),
        Dimension([d.base for d in dim[::-1]]),
    )

    data = []

    for i, (row_digit, col_digit) in enumerate(
        zip(dims[0], reversed(dims[1]))
    ):
        tmp = xp.zeros(
            (rank, row_digit.base, col_digit.base, rank),
            dtype=ctype,
        )

        col_shift = col_offset if i == 0 else 0.0
        if i == idx:
            for j in range(row_digit.base):
                for k in range(col_digit.base):
                    row_fac = ref_xi * j
                    if idx == 0:
                        row_fac += row_offset
                    col_fac = col_digit.factor * k + col_shift
                    tmp[j, j, k, j] = xp.exp(
                        xp.asarray(factor * row_fac * col_fac)
                    )
        else:
            for j in range(row_digit.base):
                for k in range(col_digit.base):
                    col_fac = col_digit.factor * k + col_shift
                    for l in range(rank):
                        row_fac = ref_xi * l
                        if idx == 0:
                            row_fac += row_offset
                        tmp[l, j, k, l] = xp.exp(
                            xp.asarray(factor * row_fac * col_fac)
                        )

        data.append(tmp)

    boundary = xp.ones(rank, dtype=ctype)

    data[0] = xp.tensordot(data[0], boundary, axes=([0], [0]))
    data[0] = xp.expand_dims(data[0], axis=0)

    data[-1] = xp.tensordot(boundary, data[-1], axes=([0], [3]))
    data[-1] = xp.expand_dims(data[-1], axis=3)

    shape = TrainShape(
        dims[::-1],
        [digits for digits in zip(dims[0], reversed(dims[1]))],
    )

    return TrainBase(shape, data)

def scale_mat[T: ArrayLike](
    xp: ArrayNamespace[T],
    train: TrainBase,
    factor: float | complex,
    mode: Literal["first_row", "last_row", "first_col", "last_col"],
) -> TrainBase:
    dim = train.shape.dims[0]
    cores = []
    for digit in dim:
        core = xp.zeros((1, digit.base, 1), dtype=complex)
        if mode == "first_row" or mode == "first_col":
            core[0, 0, 0] = 1.0
        else:
            core[0, digit.base - 1, 0] = 1.0
        cores.append(core)
    vec_shape = TrainShape(dim, [(d,) for d in dim])
    endpoint = TrainBase(vec_shape, cores)
    endpoint.data[0][...] *= factor - 1
    vec = full(xp, vec_shape, 1.0)
    vec.dtype = endpoint.dtype
    vec = ExactAddition()(vec, endpoint)
    
    if mode == "first_row" or mode == "last_row":
        eq = "ij,i->ij"
    else:
        eq = "ij,j->ij"
    decomp = SVDecomposition(max_rank=max(train.shape.ranks))
    expr = EinsumExpression(
        eq,
        train.shape,
        vec.shape,
        method="decomposition",
        decomposition=decomp,
    )
    scaled_train = expr(train, vec)
    assert isinstance(scaled_train, TrainBase)
    return scaled_train

def x0_mat[T: ArrayLike](
    xp: ArrayNamespace[T],
    shape: TrainShape,
) -> TrainBase:
    dim = shape.dims[0]
    vec_shape = TrainShape(dim, [(d,) for d in dim])
    mat_shape = shape
    cores = []
    for digit in dim:
        core = xp.zeros((1, digit.base, 1), dtype=complex)
        core[0, 0, 0] = 1.0
        cores.append(core)
    vec = TrainBase(vec_shape, cores)
    mat = full(xp, mat_shape, -1.0)
    mat.dtype = complex
    expr = EinsumExpression(
        "ij,i->ij",
        mat.shape,
        vec.shape,
        method="exact",
    )
    mat = expr(mat, vec)
    assert isinstance(mat, TrainBase)
    return mat

def xN_mat[T: ArrayLike](
    xp: ArrayNamespace[T],
    shape: TrainShape,
) -> TrainBase:
    row_dim = shape.dims[0]
    col_dim = shape.dims[1]

    # delta(i, N - 1)
    last_cores = []
    for digit in row_dim:
        core = xp.zeros((1, digit.base, 1), dtype=complex)
        core[0, digit.base - 1, 0] = 1.0
        last_cores.append(core)
    row_shape = TrainShape(row_dim, [(d,) for d in row_dim])
    last_vec = TrainBase(row_shape, last_cores)

    # (-1)^j
    parity_cores = []
    for digit in col_dim:
        core = xp.zeros((1, digit.base, 1), dtype=complex)
        for value in range(digit.base):
            exponent = digit.factor * value
            core[0, value, 0] = (-1.0) ** exponent
        parity_cores.append(core)
    col_shape = TrainShape(col_dim, [(d,) for d in col_dim])
    parity_vec = TrainBase(col_shape, parity_cores)

    mat = full(xp, shape, -1.0)
    mat.dtype = complex

    apply_last = EinsumExpression(
        "ij,i->ij",
        mat.shape,
        last_vec.shape,
        method="exact",
    )
    mat = apply_last(mat, last_vec)
    assert isinstance(mat, TrainBase)

    apply_parity = EinsumExpression(
        "ij,j->ij",
        mat.shape,
        parity_vec.shape,
        method="exact",
    )
    mat = apply_parity(mat, parity_vec)
    assert isinstance(mat, TrainBase)

    return mat


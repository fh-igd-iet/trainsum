from typing import Literal
from copy import deepcopy

from .backend import ArrayNamespace, ArrayLike
from .matrixdecomposition import MatrixDecomposition
from .dimension import Dimension
from .trainshape import TrainShape
from .trainbase import TrainBase

from .domain import Domain
from .uniformgrid import UniformGrid
from .polyval import polyval
from .conj import conj
from .utils import namespace_of_trains
from .qftbase import qft_base


def qft[T: ArrayLike](
    xp: ArrayNamespace[T],
    dim: Dimension,
    norm: Literal["backward", "ortho", "forward"],
    decomp: MatrixDecomposition,
) -> TrainBase:
    factor = -2 * xp.pi * 1.0j / dim.size()
    op = qft_base(xp, dim, factor, decomp=decomp)
    if norm == "ortho":
        op.data[0][...] /= xp.sqrt(xp.asarray(dim.size()))
    elif norm == "forward":
        op.data[0][...] /= xp.asarray(dim.size())
    return op


def iqft[T: ArrayLike](
    xp: ArrayNamespace[T],
    dim: Dimension,
    norm: Literal["backward", "ortho", "forward"],
    decomp: MatrixDecomposition,
) -> TrainBase:
    factor = -2 * xp.pi * 1.0j / dim.size()
    op = conj(qft_base(xp, dim, factor, decomp=decomp))
    shape = TrainShape(op.shape.dims[::-1], op.shape.digits)
    if norm == "ortho":
        op.data[0][...] /= xp.sqrt(xp.asarray(dim.size()))
    elif norm == "backward":
        op.data[0][...] /= xp.asarray(dim.size())
    return TrainBase(shape, op.data, copy_data=False)


def qftshift[T: ArrayLike](train: TrainBase[T], axis: int = 0) -> TrainBase[T]:
    if 0 > axis or axis >= len(train.shape.dims):
        raise ValueError("Axis out of range.")
    dim = train.shape.dims[axis]
    xp = namespace_of_trains(train)
    if dim[0].base != 2:
        raise NotImplementedError(
            "QFT shift is only implemented for dimensions with leading bit 2."
        )
    res = deepcopy(train)
    for i, digits in enumerate(res.shape.digits):
        if dim[0] in digits:
            idx = digits.index(dim[0])
            res.data[i][...] = xp.flip(res.data[i], axis=idx + 1)
    return res


def iqftshift[T: ArrayLike](train: TrainBase[T], axis: int = 0) -> TrainBase[T]:
    return qftshift(train, axis)


def qftfreq[T: ArrayLike](
    xp: ArrayNamespace[T], dim: Dimension, d: float
) -> TrainBase[T]:
    if dim.size() % 2 == 0:  # even
        domain = Domain(-dim.size() / 2, dim.size() / 2 - 1)
    else:  # odd
        domain = Domain(-(dim.size() - 1) / 2, -(dim.size() - 1) / 2)
    grid = UniformGrid(dim, domain)
    freqs = polyval(xp, grid, [1.0, 0.0], 0.0)
    freqs = qftshift(freqs)
    freqs.data[0][...] /= dim.size() * d
    return freqs


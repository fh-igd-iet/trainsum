from math import prod

from trainsum.full import full
from trainsum.svdecomposition import SVDecomposition

from .backend import ArrayNamespace, ArrayLike
from .dimension import Dimension
from .trainshape import trainshape
from .trainbase import TrainBase

from .linearintegerequation import LinearIntegerEquation
from .rangeintegerequation import RangeIntegerEquation
from .moduleintegerequation import ModuloIntegerEquation
from .binarytrain import binary_train
from .einsumequation import EinsumEquation
from .einsumcontraction import EinsumContraction
from .decompositioncontractor import DecompositionContractor

def slice_vector[T: ArrayLike](
    xp: ArrayNamespace[T], dim: Dimension, slc: int | slice, /
) -> TrainBase[T]:
    dims = (dim,)
    if isinstance(slc, int):
        index = slc + dim.size() if slc < 0 else slc
        if index < 0 or index >= dim.size():
            raise IndexError("slice_vector index out of range")
        start = index
        stop = index + 1
        step = 1
    else:
        start, stop, step = slc.indices(dim.size())

    indices = range(start, stop, step)
    shape = trainshape(dim)
    if len(indices) == 0:
        return full(xp, shape, 0.0)

    lower = min(indices[0], indices[-1])
    upper = max(indices[0], indices[-1]) + 1
    stride = abs(step)
    if stride == 1 or len(indices) == 1:
        eq = RangeIntegerEquation(dims, (lower,), (upper,))
        return binary_train(xp, shape, [eq], True)

    residue = indices[0] % stride
    first_residue = residue
    last_residue = dim.size() - 1 - (
        (dim.size() - 1 - residue) % stride
    )
    modulo_eq = ModuloIntegerEquation(dims, (stride,), residue, "continuous")
    if lower <= first_residue and upper > last_residue:
        return binary_train(xp, shape, [modulo_eq], False)

    range_eq = RangeIntegerEquation(dims, (lower,), (upper,))
    train1 = binary_train(xp, shape, [range_eq], True)
    train2 = binary_train(xp, shape, [modulo_eq], False)
    eq = EinsumEquation("i,i->i", shape, shape)
    contr = EinsumContraction(eq)
    decomp = SVDecomposition(max_rank=1000, cutoff=1e-10)
    train = DecompositionContractor(contr, decomposition=decomp)(train1, train2)
    return train


def slice_operator[T: ArrayLike](
    xp: ArrayNamespace[T], dim: Dimension, slc: slice, /
) -> TrainBase[T]:
    start, stop, step = slc.indices(dim.size())
    size = len(range(start, stop, step))
    if size == 0:
        raise ValueError("Slice operator cannot represent an empty slice.")
    ndim = Dimension(size)
    ndim = Dimension([d.base for d in ndim[::-1]])
    dims = (ndim, dim)

    eq = LinearIntegerEquation(dims, coeffs=(-step, 1), rhs=start, method="auto")
    bin_train = binary_train(xp, dims, [eq])
    return bin_train

def shape_middle_aligned(dim1: Dimension, dim2: Dimension):
    digits = []
    idx = 0
    for i in range(len(dim2)):
        if dim2.size() // prod(d.base for d in dim2[:i+1]) < dim1.size():
            if idx < len(dim1):
                digits.append([dim1[idx], dim2[i]])
                idx += 1
                continue
        digits.append([dim2[i]])
    return trainshape(dim1, dim2, digits=digits)

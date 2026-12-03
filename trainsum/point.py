from copy import deepcopy
from .backend import ArrayNamespace, ArrayLike
from .trainshape import TrainShape
from .trainbase import TrainBase
from .exactaddition import ExactAddition
from .full import full

def point[T: ArrayLike](
    xp: ArrayNamespace[T],
    shape: TrainShape,
    idxs: int | tuple[int, ...],
    inverse: bool = False,
) -> TrainBase[T]:
    idxs = xp.asarray(idxs)
    if inverse:
        return inverse_point(xp, shape, idxs)
    else:
        return normal_point(xp, shape, idxs)

def inverse_point[T: ArrayLike](
    xp: ArrayNamespace[T],
    shape: TrainShape,
    idxs: T,
) -> TrainBase[T]:
    ones = full(xp, shape, 1.0)
    point_train = normal_point(xp, shape, idxs)
    point_train.data[0][...] *= -1.0
    return ExactAddition()(ones, point_train)

def normal_point[T: ArrayLike](
    xp: ArrayNamespace[T],
    shape: TrainShape,
    idxs: T,
    inverse: bool = False,
) -> TrainBase[T]:
    if idxs.ndim != 1 or idxs.shape[0] != len(shape.dims):
        raise ValueError("idxs must be a 1D array with length equal to the number of dimensions in shape")
    if any(idxs[i] < 0 or idxs[i] >= shape.dims[i].size() for i in range(len(shape.dims))):
        raise ValueError("idxs must be within the bounds of the shape dimensions")

    shape = deepcopy(shape)
    shape.ranks = 1
    dmap = {}
    for i, dim in enumerate(shape.dims):
        digits = dim.to_digits(idxs[i])
        for j, digit in enumerate(dim):
            dmap[digit] = digits[j]

    cores = []
    for i in range(len(shape)):
        cshape = shape.core_shape(i)
        core = xp.zeros(cshape)
        tmp = []
        for j, digit in enumerate(shape.digits[i]):
            tmp.append(dmap[digit])
        core[0, *tmp, 0] = 1
        cores.append(core)

    return TrainBase(shape, cores, copy_data=False)


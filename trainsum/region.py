from copy import deepcopy
from .backend import ArrayNamespace, ArrayLike
from .trainshape import TrainShape
from .trainbase import TrainBase
from .exactaddition import ExactAddition
from .full import full


def region[T: ArrayLike](
    xp: ArrayNamespace[T],
    shape: TrainShape,
    *vals: tuple[int, int],
    inverse: bool = False,
) -> TrainBase[T]:
    """Rank-1 indicator of an axis-aligned region.

    Each tuple ``(dim_idx, dim_val)`` fixes dimension ``dim_idx`` to the index
    ``dim_val`` (its digit vectors become one-hot). Dimensions that are not
    listed are filled with ones, so

        T[x_0, ..., x_{n-1}] = prod over listed dims of [x_d == dim_val_d]

    Listing every dimension reproduces ``point``, listing one dimension gives a
    hyperplane, listing k dimensions an axis-aligned slice. With
    ``inverse=True`` the region is subtracted from a tensor of ones.
    """
    if inverse:
        return inverse_region(xp, shape, *vals)
    else:
        return normal_region(xp, shape, *vals)


def inverse_region[T: ArrayLike](
    xp: ArrayNamespace[T],
    shape: TrainShape,
    *vals: tuple[int, int],
) -> TrainBase[T]:
    ones = full(xp, shape, 1.0)
    region_train = normal_region(xp, shape, *vals)
    region_train.data[0][...] *= -1.0
    return ExactAddition()(ones, region_train)


def normal_region[T: ArrayLike](
    xp: ArrayNamespace[T],
    shape: TrainShape,
    *vals: tuple[int, int],
) -> TrainBase[T]:
    shape = deepcopy(shape)
    shape.ranks = 1

    seen: set[int] = set()
    vmap = {}
    for dim_idx, dim_val in vals:
        if dim_idx < 0 or dim_idx >= len(shape.dims):
            raise ValueError("dim_idx must index an existing shape dimension")
        if dim_idx in seen:
            raise ValueError("each dim_idx may appear at most once")
        seen.add(dim_idx)

        dim = shape.dims[dim_idx]
        dim_val = int(dim_val)
        if dim_val < 0:
            dim_val += dim.size()
        if dim_val < 0 or dim_val >= dim.size():
            raise ValueError("dim_val must be within the bounds of the dimension")

        digits = dim.to_digits(xp.asarray(dim_val))
        for j, digit in enumerate(dim):
            vec = xp.zeros((digit.base,))
            vec[digits[j]] = 1.0
            vmap[digit] = vec

    train = full(xp, shape, 1.0)

    for digit, vec in vmap.items():
        core_idx, digit_idx = shape.digit_position(digit)
        core = train.data[core_idx]
        bshape = [1] * len(core.shape)
        bshape[1 + digit_idx] = digit.base
        train.set_data(core_idx, core * xp.reshape(vec, tuple(bshape)))

    return train

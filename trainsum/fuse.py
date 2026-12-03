from copy import deepcopy
from .backend import ArrayLike
from .dimension import Dimension
from .trainshape import TrainShape, change_dims, trainshape
from .trainbase import TrainBase

def fuse[T: ArrayLike](*trains: T | TrainBase[T]) -> TrainBase[T]:
    """Concatenates trains forming their outer product"""
    if len(trains) == 0:
        raise ValueError("fuse() requires at least one train")
    elif len(trains) == 1:
        return deepcopy(trains[0])

    all_dims = []
    all_digits = []
    all_data = []

    for train in trains:
        # copy shape and dimensions
        if isinstance(train, TrainBase):
            dims = [Dimension([d.base for d in dim]) for dim in train.shape.dims]
            shape = change_dims(train.shape, dims)
            data = train.data
        else:
            dims = [Dimension([size]) for size in train.shape]
            shape = trainshape(*dims, mode="full")
            data = [train[None,...,None]]

        all_dims.extend(dims)
        all_digits.extend(shape.digits)
        all_data.extend(data)

    shape = TrainShape(all_dims, all_digits)
    return TrainBase(shape, all_data)

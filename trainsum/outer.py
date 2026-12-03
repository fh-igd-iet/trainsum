from .backend import ArrayLike
from .trainbase import TrainBase
from .fuse import fuse

# alias for fuse
def outer[T: ArrayLike](*trains: TrainBase[T]) -> TrainBase[T]:
    return fuse(*trains)

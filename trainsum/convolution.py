from typing import Literal

from trainsum.array_namespace import ArrayNamespace
from .backend import ArrayLike
from .binarytrain import binary_train
from .dimension import Dimension
from .linearintegerequation import LinearIntegerEquation
from .trainbase import TrainBase


def convolution_operator[T: ArrayLike](
    xp: ArrayNamespace[T],
    dim1: Dimension,
    dim2: Dimension,
    mode: Literal["full", "same"],
) -> TrainBase:
    if mode == "same":
        out_dim = Dimension(max(dim1.size(), dim2.size()))
    else:
        out_dim = Dimension(dim1.size() + dim2.size())
    dims = (out_dim, dim1, dim2)
    eq = LinearIntegerEquation(dims, coeffs=(1, -1, -1), rhs=0, method="necessary")
    return binary_train(xp, dims, [eq])


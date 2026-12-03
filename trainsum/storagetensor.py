from typing import Sequence
from types import EllipsisType

from .backend import Device, DType, ArrayLike, namespace_of_arrays, shape


class StorageTensor[T: ArrayLike]:
    _data: T
    _shape: list[int]
    _cut: list[slice]
    _view: T

    def __init__(self, storage: T) -> None:
        self._data = storage
        self._shape = [0] * len(storage.shape)
        self._cut = [slice(0, 0)] * len(storage.shape)
        self._view = self._data[*self._cut]

    def __getitem__(
        self,
        idx: int | slice | EllipsisType | T | Sequence[int | slice | EllipsisType | T],
        /,
    ) -> T:
        return self._view[idx]

    def __setitem__(
        self,
        idx: int | slice | EllipsisType | T | Sequence[int | slice | EllipsisType | T],
        value: float | T,
    ) -> None:
        self._view[idx] = value

    @property
    def shape(self) -> Sequence[int]:
        return self._shape

    @property
    def max_shape(self) -> Sequence[int]:
        return shape(self._data)

    @property
    def dtype(self) -> DType:
        return self._data.dtype

    @property
    def device(self) -> Device:
        return self._data.device

    def add_to_dim(self, dim: int, size: int) -> None:
        current_shape = list(self._view.shape)
        size = current_shape[dim] + size
        current_shape[dim] = size
        if size > shape(self._data)[dim]:
            xp = namespace_of_arrays(self._data)
            nshape = [
                max(capacity, required)
                for capacity, required in zip(shape(self._data), current_shape)
            ]
            ndata = xp.zeros(nshape, dtype=self._data.dtype, device=self._data.device)
            old_cut = tuple(slice(0, length) for length in self._view.shape)
            ndata[*old_cut] = self._view
            self._data = ndata
        self._shape = current_shape
        self._cut = [slice(0, length) for length in current_shape]
        self._view = self._data[*self._cut]

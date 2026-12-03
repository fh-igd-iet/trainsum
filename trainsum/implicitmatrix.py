from typing import Callable, Optional
from dataclasses import dataclass
from .backend import ArrayLike

class ImplicitMatrix[T: ArrayLike]:
    forward: Callable[[T], T]
    adjoint: Callable[[T], T]
    #: Returns the diagonal, shaped like the input, if available.
    diagonal: Optional[Callable[[], T]]

    def __init__(self):
        self.forward = lambda x: x
        self.adjoint = lambda x: x
        self.diagonal = None

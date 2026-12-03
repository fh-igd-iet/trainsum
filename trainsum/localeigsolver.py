from typing import Protocol, Sequence
from .backend import ArrayLike
from .implicitmatrix import ImplicitMatrix


class LocalEigSolverResult[T: ArrayLike](Protocol):
    """Protocol for the result of a local eigenvalue solver."""

    #: The eigenvector corresponding to the computed eigenvalue.
    array: T

    #: The computed eigenvalue.
    value: float | complex


class LocalEigSolver[T: LocalEigSolverResult](Protocol):
    """Protocol for a local eigenvalue solver."""

    def __call__[S: ArrayLike](
        self, mat: ImplicitMatrix[S], guess: S, /, *, states: Sequence[S] = []
    ) -> T:
        """
        Solve an eigenvalue problem for a linear map with an initial guess and optional states to orthogonalize against.
        """
        ...

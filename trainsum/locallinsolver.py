from typing import Protocol, Optional
from .implicitmatrix import ImplicitMatrix
from .backend import ArrayLike


class LocalLinSolverResult[T: ArrayLike](Protocol):
    """Protocol for the result of a local linear solver."""

    #: The solution array.
    array: T

    #: The residuals of the linear solver.
    residuals: list[float]


class LocalLinSolver[T: LocalLinSolverResult](Protocol):
    """Protocol for a local linear solver."""

    def __call__[S: ArrayLike](
        self, mat: ImplicitMatrix[S], rhs: S, guess: Optional[S] = None, /
    ) -> T:
        """
        Solve a linear problem for a linear map with a right-hand side and an optional initial guess.
        """
        ...

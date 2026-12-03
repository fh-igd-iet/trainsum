from typing import Protocol, Sequence
from .backend import ArrayLike
from .implicitmatrix import ImplicitMatrix


class LocalGeneralizedEigSolverResult[T: ArrayLike](Protocol):
    """Protocol for the result of a local generalized eigenvalue solver."""

    #: The eigenvector corresponding to the computed eigenvalue.
    array: T

    #: The computed eigenvalue.
    value: float | complex


class LocalGeneralizedEigSolver[T: LocalGeneralizedEigSolverResult](Protocol):
    """Protocol for a local generalized eigenvalue solver ``H x = E M x``."""

    def __call__[S: ArrayLike](
        self,
        mat: ImplicitMatrix[S],
        guess: S, /, *,
        mass: ImplicitMatrix[S] | None = None,
        states: Sequence[S] = [],
    ) -> T:
        """
        Solve ``mat x = value * mass x`` with an initial guess and optional
        states to deflate against in the ``mass`` inner product.

        If ``mass`` is ``None`` the standard problem ``mat x = value x`` is solved.
        """
        ...

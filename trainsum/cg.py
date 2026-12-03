from typing import Any, Optional
from dataclasses import dataclass
import time
from math import sqrt

from .backend import ArrayLike, namespace_of_arrays
from .utils import check_pos, check_non_neg
from .implicitmatrix import ImplicitMatrix


@dataclass
class CGResult[T: ArrayLike]:
    #: Approximate solution of ``A x = b``.
    array: T

    #: Time taken to compute the solution.
    time: float

    #: Convergence history of the residual norms ``||b - A x||``.
    #: These are the recurrence values unless ``true_residuals`` is set.
    residuals: list[float]

    #: Number of iterations actually performed.
    nsteps: int

    #: Reason the iteration stopped.
    reason: str

    #: Whether the Jacobi preconditioner was applied.
    preconditioned: bool = False


@dataclass
class CG:
    """
    Conjugate gradient solver for Hermitian positive-definite systems.

    Solves

        A x = b

    using an implicit forward operator. The operator must be Hermitian
    (symmetric for real-valued operators) and positive definite; the adjoint
    is never applied, since ``A**H == A`` is assumed.

    For non-Hermitian or rectangular problems, use ``LSQR`` instead.

    With ``precondition`` set, the diagonal ``mat.diagonal()`` is used as a
    Jacobi preconditioner. If it is unavailable or not strictly positive, the
    plain iteration is used. The iteration stops when ``||r|| <= atol + btol * ||b||``
    where ``r = b - A x``.
    """

    #: Maximum number of CG iterations.
    nsteps: int = 100

    #: Absolute tolerance.
    atol: float = 1e-8

    #: Relative tolerance on ``||b||``.
    btol: float = 1e-8

    #: If given, recompute the true residual every ``true_residuals``
    #: iterations instead of using the cheap recurrence value.
    #: Each recomputation costs one extra forward application.
    true_residuals: Optional[int] = None

    #: Use the diagonal of the operator as a Jacobi preconditioner.
    precondition: bool = False

    def __setattr__(self, name: str, value: Any) -> None:
        if name == "nsteps":
            check_pos(name, value)
        elif name in ("atol", "btol"):
            check_non_neg(name, value)
        elif name == "true_residuals" and value is not None:
            check_pos(name, value)
        super().__setattr__(name, value)

    def __call__[T: ArrayLike](
        self,
        mat: ImplicitMatrix[T],
        rhs: T,
        guess: Optional[T] = None,
        /,
    ) -> CGResult[T]:
        """
        Solve a Hermitian positive-definite system using conjugate gradients.
        """
        forward = mat.forward
        stamp = time.time()
        xp = namespace_of_arrays(rhs)

        residuals: list[float] = []

        inv_diag = None

        def finish(solution: T, reason: str, steps: int) -> CGResult[T]:
            return CGResult(
                array=solution,
                time=time.time() - stamp,
                residuals=residuals,
                nsteps=steps,
                reason=reason,
                preconditioned=inv_diag is not None,
            )

        # ------------------------------------------------------------------
        # Initialisation
        # ------------------------------------------------------------------
        if guess is None:
            solution = xp.zeros_like(rhs)
            residual = xp.asarray(rhs, copy=True)
        else:
            self._check_guess(rhs, guess)
            solution = xp.asarray(guess, copy=True)

            forward_solution = forward(solution)
            self._check_forward_result(rhs, forward_solution)
            residual = rhs - forward_solution

        rhs_norm = self._norm(rhs)
        residual_norm = self._norm(residual)
        residuals.append(residual_norm)

        scale = rhs_norm if rhs_norm > 0.0 else 1.0
        res_tol = self.atol + self.btol * scale

        if residual_norm <= res_tol:
            return finish(solution, "residual tolerance", 0)

        inv_diag = self._inverse_diagonal(mat, rhs) if self.precondition else None
        if inv_diag is None:
            precond = lambda r: r
            gamma = residual_norm * residual_norm
        else:
            precond = lambda r: inv_diag * r
            gamma = self._inner(residual, precond(residual))

        direction = xp.asarray(precond(residual), copy=True)

        step = 0
        reason = "maximum iterations"

        # ------------------------------------------------------------------
        # Main loop
        # ------------------------------------------------------------------
        for step in range(1, self.nsteps + 1):
            forward_direction = forward(direction)
            self._check_forward_result(rhs, forward_direction)

            # p^H A p is real and positive for a Hermitian positive-definite
            # operator; a non-positive value signals a violated assumption.
            curvature = self._inner(direction, forward_direction)

            if curvature <= 0.0:
                reason = "non-positive curvature"
                break

            alpha = gamma / curvature

            solution = solution + alpha * direction
            residual = residual - alpha * forward_direction

            if (
                self.true_residuals is not None
                and step % self.true_residuals == 0
            ):
                forward_solution = forward(solution)
                self._check_forward_result(rhs, forward_solution)
                residual = rhs - forward_solution

            preconditioned = precond(residual)
            gamma_next = self._inner(residual, preconditioned)
            residual_norm = (
                self._norm(residual)
                if inv_diag is not None
                else sqrt(gamma_next) if gamma_next > 0.0 else 0.0
            )
            residuals.append(residual_norm)

            if residual_norm <= res_tol:
                reason = "residual tolerance"
                break

            if gamma == 0.0:
                reason = "residual breakdown"
                break

            beta = gamma_next / gamma
            direction = preconditioned + beta * direction
            gamma = gamma_next

        return finish(solution, reason, step)

    # ----------------------------------------------------------------------
    # Helpers
    # ----------------------------------------------------------------------
    @staticmethod
    def _inverse_diagonal[T: ArrayLike](
        mat: ImplicitMatrix[T], rhs: T
    ) -> Optional[T]:
        """Inverse of the operator diagonal, or ``None`` if not usable."""
        if mat.diagonal is None:
            return None
        diag = mat.diagonal()
        if diag.shape != rhs.shape:
            raise ValueError("diagonal() must have the same shape as rhs.")
        xp = namespace_of_arrays(diag)
        diag = xp.real(diag)
        if not bool(xp.all(diag > 0.0)) or not bool(xp.all(xp.isfinite(diag))):
            return None
        return 1.0 / diag

    @staticmethod
    def _inner(first: ArrayLike, second: ArrayLike) -> float:
        """Return the real part of the Euclidean inner product."""
        xp = namespace_of_arrays(first)
        product = xp.real(xp.conj(first) * second)
        return float(xp.sum(product))

    @classmethod
    def _norm(cls, array: ArrayLike) -> float:
        """Return the Euclidean norm of an Array API array."""
        total = cls._inner(array, array)
        return sqrt(total) if total > 0.0 else 0.0

    @staticmethod
    def _compatible(xp: Any, first: Any, second: Any) -> bool:
        """True if both dtypes promote to a common type."""
        try:
            xp.result_type(first, second)
        except (TypeError, ValueError):
            return False
        return True

    @classmethod
    def _check_shared(
        cls, reference: ArrayLike, result: ArrayLike, label: str
    ) -> None:
        xp = namespace_of_arrays(reference)
        if result.device != reference.device:
            raise ValueError(f"{label} must be on the same device.")
        if not cls._compatible(xp, result.dtype, reference.dtype):
            raise ValueError(f"{label} must have compatible dtypes.")

    @classmethod
    def _check_guess(cls, rhs: ArrayLike, guess: ArrayLike) -> None:
        if guess.shape != rhs.shape:
            raise ValueError("guess must have the same shape as rhs.")
        cls._check_shared(rhs, guess, "guess and rhs")

    @classmethod
    def _check_forward_result(
        cls, rhs: ArrayLike, result: ArrayLike
    ) -> None:
        if result.shape != rhs.shape:
            raise ValueError("forward(x) must have the same shape as rhs.")
        cls._check_shared(rhs, result, "forward(x) and rhs")

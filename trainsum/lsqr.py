from typing import Any, Optional
from dataclasses import dataclass
import time
from math import sqrt

from .backend import ArrayLike, namespace_of_arrays
from .utils import check_pos, check_non_neg
from .implicitmatrix import ImplicitMatrix


@dataclass
class LSQRResult[T: ArrayLike]:
    #: Least-squares solution.
    array: T

    #: Time taken to compute the solution.
    time: float

    #: Convergence history of the residual norms ``||b - A x||``.
    #: These are LSQR's recurrence estimates unless ``true_residuals`` is set.
    residuals: list[float]

    #: Convergence history of ``||A**H (b - A x)||``.
    normal_residuals: list[float]

    #: Number of iterations actually performed.
    nsteps: int

    #: Reason the iteration stopped.
    reason: str


@dataclass
class LSQR:
    """
    LSQR solver for linear least-squares problems.

    Solves

        min_x ||A x - b||_2

    using implicit forward and adjoint operators.

    The adjoint operator must implement the conjugate transpose of the
    forward operator. For real-valued operators, this is the transpose.

    Stopping criteria
    -----------------
    The iteration stops when either

        ||r||   <= atol + btol * ||b||                 (consistent system)
        ||A^H r|| <= atol * ||b||                      (least-squares solution)

    where ``r = b - A x``. Both norms are obtained from LSQR's recurrences
    and cost no extra operator applications.
    """

    #: Maximum number of LSQR iterations.
    nsteps: int = 100

    #: Absolute tolerance.
    atol: float = 1e-8

    #: Relative tolerance on ``||b||`` for the residual test.
    btol: float = 1e-8

    #: If given, recompute the true residual every ``true_residuals``
    #: iterations instead of using the cheap recurrence estimate.
    #: Each recomputation costs one extra forward application.
    true_residuals: Optional[int] = None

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
    ) -> LSQRResult[T]:
        """
        Solve a linear least-squares problem using LSQR.

        Parameters
        ----------
        mat
            Implicit matrix providing ``forward(x) = A @ x`` and
            ``adjoint(y) = A**H @ y``.
        rhs
            Right-hand side in the range of ``mat.forward``.
        guess
            Optional initial solution. If omitted, a zero vector is used and
            its shape is inferred by applying ``mat.adjoint`` to ``rhs``.

        Returns
        -------
        LSQRResult
            The approximate solution, elapsed time and convergence history.
        """
        forward, adjoint = mat.forward, mat.adjoint
        stamp = time.time()
        xp = namespace_of_arrays(rhs)

        residuals: list[float] = []
        normal_residuals: list[float] = []

        def finish(solution: T, reason: str, steps: int) -> LSQRResult[T]:
            return LSQRResult(
                array=solution,
                time=time.time() - stamp,
                residuals=residuals,
                normal_residuals=normal_residuals,
                nsteps=steps,
                reason=reason,
            )

        # ------------------------------------------------------------------
        # Initialisation
        # ------------------------------------------------------------------
        if guess is None:
            adjoint_rhs = adjoint(rhs)
            self._check_adjoint_result(rhs, adjoint_rhs)
            solution = xp.zeros_like(adjoint_rhs)
            zero_start = True
        else:
            adjoint_rhs = None
            zero_start = False
            solution = xp.asarray(guess, copy=True)

        # u = b - A x_0
        if zero_start:
            u = rhs
        else:
            forward_solution = forward(solution)
            self._check_forward_result(rhs, forward_solution)
            u = rhs - forward_solution

        rhs_norm = self._norm(rhs)
        beta = self._norm(u)

        residuals.append(beta)

        # Tolerances; fall back to absolute tests if ||b|| == 0.
        scale = rhs_norm if rhs_norm > 0.0 else 1.0
        res_tol = self.atol + self.btol * scale
        nrm_tol = self.atol * scale

        if beta <= res_tol:
            normal_residuals.append(0.0)
            return finish(solution, "residual tolerance", 0)

        u = u / beta

        # Reuse adjoint(rhs) when the start vector is zero, since then
        # u = rhs / beta and adjoint is linear.
        if zero_start:
            v = adjoint_rhs / beta
        else:
            v = adjoint(u)
        self._check_adjoint_output(solution, v)

        alpha = self._norm(v)
        normal_residuals.append(alpha * beta)

        # A^H r = 0: the current iterate already solves the normal equations.
        if alpha <= nrm_tol:
            return finish(solution, "normal-equation tolerance", 0)

        v = v / alpha
        w = xp.asarray(v, copy=True)

        phibar = beta
        rhobar = alpha

        # Breakdown threshold, scaled by the first Lanczos coefficients.
        floor = self.atol * max(alpha, beta) if self.atol > 0.0 else 0.0

        step = 0
        reason = "maximum iterations"

        # ------------------------------------------------------------------
        # Main loop
        # ------------------------------------------------------------------
        for step in range(1, self.nsteps + 1):
            # --- Golub-Kahan bidiagonalisation -----------------------------
            forward_v = forward(v)
            self._check_forward_result(rhs, forward_v)

            u_next = forward_v - alpha * u
            beta = self._norm(u_next)

            if beta > floor:
                u_next = u_next / beta

                v_next = adjoint(u_next)
                self._check_adjoint_output(solution, v_next)

                v_next = v_next - beta * v
                alpha_next = self._norm(v_next)

                if alpha_next > floor:
                    v_next = v_next / alpha_next
                else:
                    alpha_next = 0.0
                    v_next = xp.zeros_like(v)
            else:
                # Exact Golub-Kahan breakdown: the system is consistent and
                # the projected problem is solved after this update.
                beta = 0.0
                alpha_next = 0.0
                v_next = xp.zeros_like(v)

            # --- Givens rotation eliminating beta --------------------------
            rho = sqrt(rhobar * rhobar + beta * beta)
            if rho == 0.0:
                reason = "zero pivot"
                break

            c = rhobar / rho
            s = beta / rho
            theta = s * alpha_next
            rhobar_next = -c * alpha_next
            phi = c * phibar
            phibar = s * phibar

            # --- Solution and search-direction update ----------------------
            solution = solution + (phi / rho) * w
            w = v_next - (theta / rho) * w

            # --- Convergence monitoring ------------------------------------
            # phibar is LSQR's estimate of ||b - A x||; phibar * alpha_next *
            # |c| is the exact value of ||A^H (b - A x)||.
            residual_norm = phibar
            if (
                self.true_residuals is not None
                and step % self.true_residuals == 0
            ):
                residual_norm = self._norm(rhs - forward(solution))

            normal_residual = phibar * alpha_next * abs(c)

            residuals.append(residual_norm)
            normal_residuals.append(normal_residual)

            if residual_norm <= res_tol:
                reason = "residual tolerance"
                break
            if normal_residual <= nrm_tol:
                reason = "normal-equation tolerance"
                break
            if beta == 0.0 or alpha_next == 0.0:
                reason = "bidiagonalization breakdown"
                break

            u = u_next
            v = v_next
            alpha = alpha_next
            rhobar = rhobar_next

        return finish(solution, reason, step)

    # ----------------------------------------------------------------------
    # Helpers
    # ----------------------------------------------------------------------
    @staticmethod
    def _norm(array: ArrayLike) -> float:
        """Return the Euclidean norm of an Array API array."""
        xp = namespace_of_arrays(array)
        squared = xp.real(xp.conj(array) * array)
        total = float(xp.sum(squared))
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
    def _check_forward_result(
        cls, rhs: ArrayLike, result: ArrayLike
    ) -> None:
        if result.shape != rhs.shape:
            raise ValueError("forward(x) must have the same shape as rhs.")
        cls._check_shared(rhs, result, "forward(x) and rhs")

    @classmethod
    def _check_adjoint_result(
        cls, rhs: ArrayLike, result: ArrayLike
    ) -> None:
        cls._check_shared(rhs, result, "adjoint(rhs) and rhs")

    @classmethod
    def _check_adjoint_output(
        cls, solution: ArrayLike, result: ArrayLike
    ) -> None:
        if result.shape != solution.shape:
            raise ValueError(
                "adjoint(y) must have the same shape as the solution."
            )
        cls._check_shared(solution, result, "adjoint(y) and the solution")

from typing import Any, Sequence, Callable
from dataclasses import dataclass
from copy import deepcopy
import time

from .utils import inner
from .matrixeigenvaluedecomposition import MatrixEigenvalueDecomposition
from .eighsolver import EigHSolver
from .backend import DType, Device, ArrayLike, namespace_of_arrays, size, to_device
from .implicitmatrix import ImplicitMatrix


class DavidsonData[T: ArrayLike]:
    """State of the generalized Davidson iteration.

    All vectors in ``basis`` are orthonormal with respect to the mass matrix,
    i.e. ``inner(basis[i], mass_basis[j]) == delta_ij``.
    """

    device: Device
    dtype: DType
    max_subspace: int
    restart_dim: int
    frozen: list[T]
    frozen_mass: list[T]
    basis: list[T]
    ham_basis: list[T]
    mass_basis: list[T]
    eigvec: T
    eigval: float | complex

    def __init__(
        self,
        max_subspace: int,
        restart_dim: int | None,
        guess: T,
        states: Sequence[T],
    ) -> None:
        self._check_input(guess, states)
        self.device = guess.device
        self.dtype = guess.dtype

        limit = max(2, size(guess) - len(states))
        self.max_subspace = max(2, min(max_subspace, limit))
        self.restart_dim = (
            max(1, self.max_subspace // 2)
            if restart_dim is None
            else max(1, min(restart_dim, self.max_subspace - 1))
        )

        self.frozen = []
        self.frozen_mass = []
        self.basis = []
        self.ham_basis = []
        self.mass_basis = []
        self.eigvec = deepcopy(guess)
        self.eigval = 0.0

    def _check_input(self, guess: T, states: Sequence[T]) -> None:
        if not all(guess.device == state.device for state in states):
            raise ValueError("All inputs must be on the same device")
        if not all(guess.dtype == state.dtype for state in states):
            raise ValueError("All inputs must have the same dtype")


@dataclass(kw_only=True)
class DavidsonResult[T: ArrayLike]:
    #: Eigenvector, normalized such that ``x^H M x == 1``
    array: T
    #: Eigenvalue
    value: float | complex
    #: Time taken to compute the eigenvector and eigenvalue.
    time: float
    #: Convergence history of the eigenvalues at each step.
    eps: list[float | complex]
    #: Final relative residual norm ``||H x - value * M x||``.
    residual: float = 0.0
    #: Number of applications of the left hand linear map.
    matvecs: int = 0
    #: Number of applications of the right hand linear map.
    massvecs: int = 0
    #: Whether the residual threshold was reached.
    converged: bool = False


@dataclass
class Davidson:
    """
    Generalized Davidson eigenvalue solver for ``H x = E M x`` with thick restarts.

    The right hand side ``M`` must be Hermitian positive definite and is supplied
    as a second :class:`ImplicitMatrix`. The search space is kept orthonormal in
    the ``M`` inner product, so the projected problem stays a standard Hermitian
    eigenvalue problem and Ritz vectors can be recycled on restart for free.
    """

    #: Maximum number of iterations (each costs one H and one M application)
    nsteps: int = 200

    #: Maximum size of the search space before a thick restart is triggered
    subspace: int = 20

    #: Ritz vectors retained on a thick restart; defaults to ``subspace // 2``
    restart_dim: int | None = None

    #: Convergence threshold on the relative residual norm
    eps: float = 1e-8

    #: Optional stop on eigenvalue stagnation between consecutive iterations
    eps_value: float | None = None

    #: Optional preconditioner approximating ``(H - theta M)^-1 r``
    precond: Callable[[Any, float | complex], Any] | None = None

    #: Tolerance below which a vector is treated as linearly dependent
    tol: float = 1e-12

    #: Eigenvalue solver for the projected matrix
    solver: MatrixEigenvalueDecomposition = EigHSolver()

    def __setattr__(self, name: str, value: Any) -> None:
        if name in ("nsteps", "subspace") and value <= 0:
            raise ValueError(f"{name} must be a positive number above zero.")
        elif name == "restart_dim" and value is not None and value <= 0:
            raise ValueError(f"{name} must be a positive number above zero.")
        elif name in ("eps", "tol") and value < 0.0:
            raise ValueError(f"{name} must be a positive number.")
        elif name == "eps_value" and value is not None and value < 0.0:
            raise ValueError(f"{name} must be a positive number.")
        super().__setattr__(name, value)

    def __call__[T: ArrayLike](
        self,
        ham: ImplicitMatrix,
        guess: T, /, *,
        states: Sequence[T] = [],
        mass: ImplicitMatrix | None = None,
    ) -> DavidsonResult[T]:
        """
        Solve ``ham x = value * mass x`` with an initial guess and a set of states
        to deflate against in the ``mass`` inner product.
        """
        self._check_input(guess, states)
        stamp = time.time()

        data = DavidsonData(self.subspace, self.restart_dim, guess, states)
        counts = [0, 0]  # [H applications, M applications]

        def apply_ham(vec: T) -> T:
            counts[0] += 1
            return ham.forward(vec)

        def apply_mass(vec: T) -> T:
            if mass is None:
                return deepcopy(vec)
            counts[1] += 1
            return mass.forward(vec)

        # M-orthonormalize the frozen states; these are constraints only,
        # so they never require an application of the left hand map
        for state in states:
            vec = deepcopy(state)
            self._m_orthogonalize(vec, data.frozen, data.frozen_mass)
            self._m_orthogonalize(vec, data.frozen, data.frozen_mass)
            mvec = apply_mass(vec)
            norm = abs(inner(vec, mvec)) ** 0.5
            if norm > self.tol:
                data.frozen.append(vec / norm)
                data.frozen_mass.append(mvec / norm)

        # initial trial vector
        v0 = deepcopy(guess)
        self._m_orthogonalize(v0, data.frozen, data.frozen_mass)
        self._m_orthogonalize(v0, data.frozen, data.frozen_mass)
        mv0 = apply_mass(v0)
        norm = abs(inner(v0, mv0)) ** 0.5
        if norm <= self.tol:
            mg = apply_mass(guess)
            denom = inner(guess, mg)
            value = inner(guess, apply_ham(guess)) / denom if abs(denom) > self.tol else 0.0
            return DavidsonResult(
                array=guess,
                value=value,
                time=time.time() - stamp,
                eps=[value],
                matvecs=counts[0],
                massvecs=counts[1],
            )

        data.basis.append(v0 / norm)
        data.mass_basis.append(mv0 / norm)
        data.ham_basis.append(apply_ham(data.basis[0]))

        eps: list[float | complex] = []
        residual = float("inf")
        converged = False

        for _ in range(self.nsteps):
            theta, x, hx, mx, r = self._rayleigh_ritz(data)
            data.eigval, data.eigvec = theta, x
            eps.append(theta)

            scale = max(abs(theta), 1.0)
            residual = abs(inner(r, r)) ** 0.5 / scale
            if residual < self.eps:
                converged = True
                break
            if (
                self.eps_value is not None
                and len(eps) > 1
                and abs(eps[-1] - eps[-2]) < self.eps_value
            ):
                converged = True
                break

            # expansion direction
            t = self.precond(r, theta) if self.precond is not None else deepcopy(r)

            if len(data.basis) >= data.max_subspace:
                self._thick_restart(data)

            # M-orthogonalize against constraints and search space (DGKS: twice)
            for _pass in range(2):
                self._m_orthogonalize(t, data.frozen, data.frozen_mass)
                self._m_orthogonalize(t, data.basis, data.mass_basis)

            mt = apply_mass(t)
            t_norm = abs(inner(t, mt)) ** 0.5
            if t_norm <= self.tol:
                break

            data.basis.append(t / t_norm)
            data.mass_basis.append(mt / t_norm)
            data.ham_basis.append(apply_ham(data.basis[-1]))

        theta, x, _, _, _ = self._rayleigh_ritz(data)
        return DavidsonResult(
            array=x,
            value=theta,
            time=time.time() - stamp,
            eps=eps if eps else [theta],
            residual=residual,
            matvecs=counts[0],
            massvecs=counts[1],
            converged=converged,
        )

    def _projected_matrix[T: ArrayLike](self, data: DavidsonData[T]) -> ArrayLike:
        """Build ``V^H H V``, which is Hermitian since ``V`` is M-orthonormal."""
        xp = namespace_of_arrays(data.basis[0])
        n = len(data.basis)
        is_complex = xp.isdtype(data.dtype, "complex floating")

        sub_mat = xp.zeros((n, n), dtype=data.dtype)
        for i in range(n):
            for j in range(i, n):
                val = inner(data.basis[i], data.ham_basis[j])
                sub_mat[i, j] = val
                if i != j:
                    sub_mat[j, i] = xp.conj(val) if is_complex else val
        return sub_mat

    def _rayleigh_ritz[T: ArrayLike](
        self, data: DavidsonData[T]
    ) -> tuple[float | complex, T, T, T, T]:
        xp = namespace_of_arrays(data.basis[0])
        eigvals, eigvecs = self.solver(self._projected_matrix(data))

        if xp.isdtype(eigvals.dtype, "complex floating"):
            theta = complex(eigvals[0])
        else:
            theta = float(eigvals[0])

        coeffs = to_device(eigvecs[:, 0], data.device)
        x = self._combine(coeffs, data.basis)
        hx = self._combine(coeffs, data.ham_basis)
        mx = self._combine(coeffs, data.mass_basis)
        return theta, x, hx, mx, hx - theta * mx

    def _thick_restart[T: ArrayLike](self, data: DavidsonData[T]) -> None:
        """
        Shrink the search space to the lowest ``restart_dim`` Ritz vectors.

        No new applications of either map are needed: the actions of ``H`` and
        ``M`` on a Ritz vector are the same linear combinations of the stored
        ``ham_basis`` and ``mass_basis``. The retained vectors remain
        M-orthonormal because the projected matrix is Hermitian.
        """
        _, eigvecs = self.solver(self._projected_matrix(data))
        k = min(data.restart_dim, len(data.basis) - 1)

        basis, ham_basis, mass_basis = [], [], []
        for c in range(k):
            coeffs = to_device(eigvecs[:, c], data.device)
            basis.append(self._combine(coeffs, data.basis))
            ham_basis.append(self._combine(coeffs, data.ham_basis))
            mass_basis.append(self._combine(coeffs, data.mass_basis))

        data.basis, data.ham_basis, data.mass_basis = basis, ham_basis, mass_basis

    def _combine[T: ArrayLike](self, coeffs: ArrayLike, vecs: Sequence[T]) -> T:
        out = coeffs[0] * vecs[0]
        for i in range(1, len(vecs)):
            out = out + coeffs[i] * vecs[i]
        return out

    def _m_orthogonalize[T: ArrayLike](
        self, vec: T, basis: Sequence[T], mass_basis: Sequence[T]
    ) -> None:
        """Project ``vec`` out of ``basis`` in the M inner product.

        Uses the cached ``M b`` so that no extra applications of ``M`` are needed:
        ``<b, vec>_M = b^H M vec = inner(M b, vec)``.
        """
        for b, mb in zip(basis, mass_basis):
            vec -= inner(mb, vec) * b

    def _check_input[T: ArrayLike](self, guess: T, states: Sequence[T]) -> None:
        if any(orth.shape != guess.shape for orth in states):
            raise ValueError(
                "Orthogonal states must have the same dimensions as the initial state"
            )

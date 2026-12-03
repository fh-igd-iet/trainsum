from .backend import namespace_of_arrays, ArrayLike

def gram_svd[T: ArrayLike](mat: T, cutoff: float, max_rank: int) -> tuple[T, T, T]:
    """
    SVD via Gram matrix (eigendecomposition), for small min(mat.shape).
    Works for real/complex and for both tall and wide matrices.
    Returns U, s, Vh such that mat ≈ U @ diag(s) @ Vh.
    """
    xp = namespace_of_arrays(mat)
    m, n = mat.shape
    k = min(m, n)

    if m <= n:
        gram = mat @ mat.conj().T
        eigvals, U = xp.linalg.eigh(gram)

        idx = xp.argsort(eigvals, descending=True)
        eigvals = eigvals[idx]
        U = U[:, idx]

        eigvals[eigvals < 0] = 0
        s = xp.sqrt(eigvals)

        # Rank selection
        r = int(xp.sum(s > cutoff))
        r = max(1, min(r, max_rank, k))

        s_r = s[:r]
        U_r = U[:, :r]

        # V^H = Σ^{-1} U^H M
        inv_s = xp.where(s_r > 1e-12, 1.0 / s_r, 0.0)
        tmp = U_r.conj().T @ mat
        Vh_r = (inv_s[:, None] * tmp)

        return U_r, s_r, Vh_r

    else:
        gram = mat.conj().T @ mat
        eigvals, V = xp.linalg.eigh(gram)

        idx = xp.argsort(eigvals, descending=True)
        eigvals = eigvals[idx]
        V = V[:, idx]

        eigvals[eigvals < 0] = 0
        s = xp.sqrt(eigvals)

        r = int(xp.sum(s > cutoff))
        r = max(1, min(r, max_rank, k))

        s_r = s[:r]
        V_r = V[:, :r]

        inv_s = xp.where(s_r > 1e-12, 1.0 / s_r, 0.0)
        tmp = mat @ V_r
        U_r = tmp * inv_s[None, :]

        Vh_r = V_r.conj().T
        return U_r, s_r, Vh_r

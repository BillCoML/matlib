import numpy as np

from linalg.basics import (
    normalize,
    gram_schmidt
)

def qr(V, tol: float = 1e-12):
    '''
    Q is orthonormal, R is upper triangular.
    '''
    U = gram_schmidt(V)

    # Drop zero (or near-zero) columns using a scale-aware norm threshold
    col_norms = np.linalg.norm(U, axis=0)

    if np.any(col_norms <= tol):
        V_fixed = V.copy().astype(float)
        V_fixed[:, col_norms <= tol] = np.random.randn(V.shape[0], np.sum(col_norms <= tol))
        U = gram_schmidt(V_fixed)

    #Normalize
    Q = normalize(U)
    R = Q.T @ V
    R = np.where(np.abs(R) > tol, R, 0)

    return Q, R


def eigenval_qr(A: np.array, max_iter = 5000, atol = 1e-12):
    '''Finding eigenvalues and eigenvectors using QR'''
    A_ = A.copy()
    n = A_.shape[0]
    V  = np.eye(n)

    for _ in range(max_iter):
        mu = A_[-1, -1]
        q, r = qr(A_ - mu * np.eye(n)) #Shifting to accelerate convergence.
        A_ = r @ q + mu * np.eye(n)
        V = V @ q

        off = A_ - np.diag(np.diag(A_))

        if np.linalg.norm(off, ord=np.inf) < atol * max(1, np.linalg.norm(A_, ord=np.inf)):
            return np.diag(A_), V

    raise TimeoutError('Not converged.')


def svd(A: np.array):
    '''Singular Value Decomposition'''
    eigenvals, V = eigenval_qr(A.T @ A)

    #Sort eigenvals
    idx = np.argsort(eigenvals)[::-1]
    eigenvals = eigenvals[idx]
    V = V[:, idx]
    singular_vals = np.sqrt(np.maximum(eigenvals, 0))
    U = A @ V @ np.linalg.inv(np.diag(singular_vals))

    return U, singular_vals, V   


def eigh(A: np.array):
    '''Eigendecomposition'''
    pass
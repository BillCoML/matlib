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
    scale = max(np.linalg.norm(V, axis=0).max(initial=0.0), 1.0)
    U_non_zero = U[:, col_norms > tol * scale]

    #Normalize
    Q = normalize(U_non_zero)
    R = Q.T @ V
    R = np.where(R > tol, R, 0)

    return Q, R


def eigenval_qr(A: np.array, max_iter = 5000, atol = 1e-12):
    '''Finding eigenvalues and eigenvectors using QR'''
    A_ = A.copy()
    n = A_.shape[0]
    V  = np.eye(n)

    for _ in range(max_iter):
        mu = A_[-1, -1]
        q, r = qr(A_ - mu * np.eye(n))
        A_ = r @ q + mu * np.eye(n)
        V = V @ q

        off = A_ - np.diag(np.diag(A_))

        if np.linalg.norm(off, ord=np.inf) < atol * max(1, np.linalg.norm(A_, ord=np.inf)):
            return np.diag(A_), V

    raise TimeoutError('Not converged.')


def svd(A: np.array):
    '''Singular Values Decomposition'''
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
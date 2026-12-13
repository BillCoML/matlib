'''
Markov Chain is a rich topic, generally divided into 2 types:

    1. Discrete Time (DTMC)
    2. Continuous Time (CTMC)
'''

import numpy as np

#. Stationary Distribution (DTMC)
def mc_stationary_discrete(P: np.array, max_iter: int = None):
    '''
    Find stationary distribution in DTMC

    This function can perform either iterative (P^n) if n is set to be any value >= 0.
        Where a very large n is needed to obtain stationary.
        ** We can add Spectral Decomposition for super fast solve, but may have edge cases.

    or Directly calculate stationary distribution (default with n None) by solving system of linear equations. 
    '''

    if max_iter is None:
        n = len(P)
        A = P.T - np.eye(n)
        b = np.zeros(n)
        A[-1, :] = 1
        b[-1] = 1
        pi = np.linalg.solve(A, b)

    else:
        if max_iter is not int and max_iter < 0:
            raise Exception('max iter needs to be a positive integer.')
        pi = P
        for _ in range(max_iter): pi = P @ pi
        pi = pi[0]

    return pi



#. Stationary Distribution (CTMC)
def mc_stationary_continuous(Q: np.array):
    '''pi @ Q = 0 <==> pi @ P(t) = pi for all t'''
    n = len(Q)
    b = np.zeros(n)
    A = Q.T.copy()
    A[-1, :] = 1
    b[-1] = 1
    pi = np.linalg.solve(A, b)
    return pi



#. Transition Probability (DTMC)
def transition_prob_discrete(P: np.array, n_steps: int):
    '''E.g P(X_3 = 2 | X_0 = 1) using transition matrix.'''
    p = np.eye(len(P))

    for _ in range(n_steps):
        p = p @ P

    return p


#. Transition Probability (CTMC)
def transition_prob_continuous(Q: np.array, t: float, max_iter = 1000, atol = 1e-8):
    '''E.g P(X_2.1 = 2 | X_0 = 3)'''
    q = np.eye(len(Q))
    A = np.eye(len(Q))

    for i in range(1, max_iter + 1):
        A = A @ (Q * t) / i
        q += A

        if np.linalg.norm(A, ord=np.inf) < atol:
            print(f'Converged @it', i)
            return q

    raise RuntimeError("Taylor series did not converge.")


    
#. Check if a Markov Chain is reversible (both CTMC and DTMC)
def is_reversible(P: np.array, discrete = True, atol = 1e-8):
    '''Using detailed balance to check for reversibility'''

    #Find stationary distribution
    pi = mc_stationary_discrete(P) if discrete else mc_stationary_continuous(P)

    n = len(P)

    for i in range(n):
        for j in range(i + 1, n):

            if not np.isclose(P[i, j] * pi[i], P[j, i] * pi[j], atol=atol):
                return False

    return True


#. Metropolis-Hastings using Detailed Balance in DTMC





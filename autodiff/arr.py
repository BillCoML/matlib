
import numpy as np
from autodiff.value import *

class arr:
    def __init__(self, values):
        if isinstance(values, arr):
            values = values.data

        values = np.asarray(values, dtype=object)
        self.data = np.empty(values.shape, dtype=object)

        for idx in np.ndindex(values.shape):
            v = values[idx]
            self.data[idx] = (
                v if isinstance(v, Value) else Value(v)
            )

    # Shape information
    @property
    def shape(self):
        return self.data.shape

    @property
    def size(self):
        return self.data.size

    @property
    def ndim(self):
        return self.data.ndim

    @property
    def T(self):
        return arr(self.data.T)

    def __len__(self):
        return len(self.data)

    # Indexing
    def __getitem__(self, idx):
        result = self.data[idx]

        if isinstance(result, np.ndarray):
            return arr(result)

        return result

    # Display numerical values instead of Value objects
    def __repr__(self):
        values = np.empty(self.shape, dtype=float)

        for idx in np.ndindex(self.shape):
            values[idx] = self.data[idx].val

        return f"arr({np.array2string(values)})"

    __str__ = __repr__

    # Elementwise operation helper
    def _binary(self, other, op, reverse=False):
        other = other if isinstance(other, arr) else arr(other)

        a, b = np.broadcast_arrays(self.data, other.data)

        result = np.empty(a.shape, dtype=object)

        for idx in np.ndindex(a.shape):
            if reverse:
                result[idx] = op(b[idx], a[idx])
            else:
                result[idx] = op(a[idx], b[idx])

        return arr(result)

    # Elementwise arithmetic
    def __add__(self, other):
        return self._binary(other, lambda a, b: a + b)

    def __radd__(self, other):
        return self + other

    def __sub__(self, other):
        return self._binary(other, lambda a, b: a - b)

    def __rsub__(self, other):
        return self._binary(other, lambda a, b: a - b, reverse=True)

    def __mul__(self, other):
        return self._binary(other, lambda a, b: a * b)

    def __rmul__(self, other):
        return self * other

    def __truediv__(self, other):
        return self._binary(other, lambda a, b: a / b)

    def __rtruediv__(self, other):
        return self._binary(other, lambda a, b: a / b, reverse=True)

    def __neg__(self):
        return self * -1

    def __pow__(self, p):
        result = np.empty(self.shape, dtype=object)

        for idx in np.ndindex(self.shape):
            result[idx] = self.data[idx] ** p

        return arr(result)

    # Matrix multiplication
    def __matmul__(self, other):
        other = other if isinstance(other, arr) else arr(other)
        return arr(np.matmul(self.data, other.data))

    def __rmatmul__(self, other):
        other = other if isinstance(other, arr) else arr(other)
        return arr(np.matmul(other.data, self.data))

    # Reductions
    def sum(self):
        return sum(self.data.flat, Value(0))

    def mean(self):
        if self.size == 0:
            raise ValueError("Cannot take mean of an empty array")

        return self.sum() / self.size

    # Activation
    def relu(self):
        result = np.empty(self.shape, dtype=object)

        for idx in np.ndindex(self.shape):
            result[idx] = self.data[idx].relu()

        return arr(result)

    # Backpropagation: scalar output only
    def backward(self):
        if self.size != 1:
            raise ValueError(
                "backward() requires exactly one element. "
                "Use sum() or mean() to create a scalar objective."
            )

        self.data.flat[0].backward()

    # Gradient descent update
    def step(self, lr):
        for v in self.data.flat:
            v.val -= lr * v.grad

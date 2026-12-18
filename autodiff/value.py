'''
Single value object
'''

class Value:
    def __init__(self, val, carried_grad = 1, parents = None):
        self.val = val
        self.carried_grad = carried_grad
        self.grad = None
        self.parents = parents if parents is not None else ()

    def __pow__(self, p):
        return Value(
            self.val ** p,
            (p * self.val ** (p - 1),),
            parents=(self,)
        )

    def __mul__(self, other):
        return Value(
            self.val * other.val,
            (other.val, self.val),
            (self, other)
        )

    def __truediv__(self, other):
        other = other if isinstance(other, Value) else Value(other)

        return Value(
            self.val / other.val,
            (1 / other.val, -self.val / other.val**2),
            (self, other)
        )

    def __rtruediv__(self, other):
        return Value(other) / self

    def __add__(self, other):
        return Value(
            self.val + other.val,
            (1, 1),
            (self, other)
        )

    def __sub__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        return Value(
            self.val - other.val,
            (1, -1),
            (self, other)
        )

    def __rsub__(self, other):
        return Value(other) - self


    def backward(self, carry_over = 1):
        if self.grad is None:
            self.grad = 0

        self.grad += carry_over

        if not self.parents:
            return
        
        for p, local_grad in zip(self.parents, self.carried_grad or ()):
            p.backward(carry_over * local_grad)
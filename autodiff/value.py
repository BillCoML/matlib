
class Value:
    def __init__(self, val, carried_grad=(), parents=None):
        self.val = float(val)
        self.carried_grad = carried_grad
        self.parents = parents if parents is not None else ()
        self.grad = 0.0

    @staticmethod
    def _to_value(x):
        return x if isinstance(x, Value) else Value(x)

    # Addition
    def __add__(self, other):
        other = self._to_value(other)
        return Value(
            self.val + other.val,
            (1, 1),
            (self, other)
        )

    def __radd__(self, other):
        return self + other

    # Subtraction
    def __sub__(self, other):
        other = self._to_value(other)
        return Value(
            self.val - other.val,
            (1, -1),
            (self, other)
        )

    def __rsub__(self, other):
        return self._to_value(other) - self

    # Multiplication
    def __mul__(self, other):
        other = self._to_value(other)
        return Value(
            self.val * other.val,
            (other.val, self.val),
            (self, other)
        )

    def __rmul__(self, other):
        return self * other

    # Division
    def __truediv__(self, other):
        other = self._to_value(other)
        return Value(
            self.val / other.val,
            (1 / other.val, -self.val / other.val**2),
            (self, other)
        )

    def __rtruediv__(self, other):
        return self._to_value(other) / self

    # Power
    def __pow__(self, p):
        return Value(
            self.val ** p,
            (p * self.val ** (p - 1),),
            (self,)
        )

    # Negation
    def __neg__(self):
        return self * -1

    # ReLU
    def relu(self):
        return Value(
            max(0, self.val),
            (1.0 if self.val > 0 else 0.0,),
            (self,)
        )

    # Reverse-mode autodiff
    def backward(self):
        topo = []
        visited = set()

        def build_topo(node):
            if node not in visited:
                visited.add(node)

                for parent in node.parents:
                    build_topo(parent)

                topo.append(node)

        build_topo(self)

        # Reset gradients for this backward pass
        for node in topo:
            node.grad = 0.0

        # Seed output gradient
        self.grad = 1.0

        # Traverse graph backwards
        for node in reversed(topo):
            for parent, local_grad in zip(
                node.parents, node.carried_grad
            ):
                parent.grad += node.grad * local_grad

    def __repr__(self):
        return f"Value({self.val:.6f}, grad={self.grad:.6f})"

import numpy as np 

class LinearRegression:
  def __init__(self, weights: list[float] | None, bias: float, inputs: list[list[float]]):
    self.weights = np.array(weights) if weights is not None else np.random.randn(len(inputs[0]))
    self.bias = np.float32(bias)
    self.inputs = np.array(inputs)

  def predict(self, input: list[float]):
    return np.dot(input, self.weights) + self.bias



import numpy as np
from .base import BaseLayer

class Relu(BaseLayer):
  def __init__ (self):
      self.mask = None
      
  def forward(self, x):
      self.mask = (x <= 0)
      out = x.copy()
      out[self.mask] = 0
      return out
      
  def backward(self, dout):
      dx = dout.copy()
      dx[self.mask] = 0
      return dx

class Sigmoid(BaseLayer):
    def __init__ (self):
        self.out = None
        
    def forward(self, x):
        out = 1 / (1 + np.exp(-x))
        self.out = out
        return out
        
    def backward(self, dout):
        dx = dout * self.out * (1.0 - self.out)
        return dx

def softmax(x):
    if x.ndim == 2:
        x = x - np.max(x, axis=1, keepdims=True)
        exp_x = np.exp(x)
        return exp_x / np.sum(exp_x, axis=1, keepdims=True)
    x = x-np.max(x)
    exp_x = np.exp(x)
    return exp_x / np.sum(exp_x)

def cross_entropy_error(y, t):
    if y.ndim == 1:
        y = y.reshape(1, -1)
        t = t.reshape(1, -1)

    batch_size = y.shape[0]

    if t.size == batch_size:
        return -np.sum(np.log(y[np.arange(batch_size), t] + 1e-7)) / batch_size
    else:
        return -np.sum(t * np.log(y + 1e-7)) / batch_size

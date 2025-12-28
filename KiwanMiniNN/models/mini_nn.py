import numpy as np
from collections import OrderedDict

from ..layers import Affine, Relu, Sigmoid, BatchNormalization, Dropout
from ..losses import SoftmaxCrossEntropy

class KiwanMiniNN:
    def __init__(self, layer_sizes, activations):
        assert len(layer_sizes) - 2 == len(activations)

        self.layers = OrderedDict()
        self.params = {}
        self.affine_keys = []
        self.num_affine = len(layer_sizes) - 1


        for i in range(self.num_affine):
            if i < self.num_affine - 1:
                act_name = activations[i].lower()
            else:
                act_name = "linear"
            W, b = self.weight_init(layer_sizes[i], layer_sizes[i+1], act_name)

            self.params[f'W{i+1}'] = W
            self.params[f'b{i+1}'] = b

            affine_key = f'Affine{i+1}'
            self.layers[affine_key] = Affine(W, b)
            self.affine_keys.append(affine_key)

            if i < self.num_affine - 1:
                if act_name == 'relu':
                    self.layers[f'Relu{i+1}'] = Relu()
                elif act_name == 'sigmoid':
                    self.layers[f'Sigmoid{i+1}'] = Sigmoid()
                else:
                    raise ValueError(f"Unsupported activation: {activations[i]}")

        self.lastLayer = SoftmaxCrossEntropy()
    
    def weight_init(self, in_dim, out_dim, act_name="linear"):
        if act_name == "relu":
            scale = np.sqrt(2.0 / in_dim)     #He
        elif act_name == "sigmoid" or act_name == "tanh":
            scale = np.sqrt(1.0 / in_dim)       #Xavier
        else:
            scale = 0.01
            
        W = scale * np.random.randn(in_dim, out_dim)
        b = np.zeros(out_dim)
        return W, b

    
    def predict(self, x, train_flg=True):
        for layer in self.layers.values():
            if isinstance(layer, BatchNormalization) or isinstance(layer,Dropout):
                x= layer.forward(x, train_flg)
            else:
               x = layer.forward(x)
        return x

    def loss(self, x, t):
        y = self.predict(x, train_flg=True)
        return self.lastLayer.forward(y, t)

    def accuracy(self, x, t):
        y = self.predict(x, train_flg=False)
        y_label = np.argmax(y, axis=1)

        if t.ndim != 1:
            t_label = np.argmax(t, axis=1)
        else:
            t_label = t

        return np.sum(y_label == t_label) / float(x.shape[0])

    def gradient(self, x, t):

        self.loss(x, t)

        dout = self.lastLayer.backward(1)

        for layer in reversed(list(self.layers.values())):
            dout = layer.backward(dout)

        grads = {}
        for i, key in enumerate(self.affine_keys, start=1):
            aff = self.layers[key]
            grads[f'W{i}'] = aff.dW
            grads[f'b{i}'] = aff.db

        return grads

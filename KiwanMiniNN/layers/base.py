from abc import ABC, abstractmethod

class BaseLayer(ABC):
    @abstractmethod
    def forward(self, x, *args, **kwargs):
        pass

    @abstractmethod
    def backward(self, dout, *args, **kwargs):
        pass

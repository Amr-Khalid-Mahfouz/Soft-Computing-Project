import numpy as np

class ActivationFunctions:
    @staticmethod
    def sigmoid(x: np.ndarray):
        den = 1 + np.power(np.e, -x)
        return (1 / den)

    @staticmethod
    def sigmoid_backward(x: np.ndarray):
        sig = ActivationFunctions.sigmoid(x)
        return (1 - sig) * (sig)
        
    @staticmethod        
    def relu(x: np.ndarray):
        return np.maximum(0, x)

    @staticmethod        
    def relu_backward(x: np.ndarray):
        return np.where(x < 0, 0, 1)
        
    @staticmethod        
    def tanh(x: np.ndarray):
        return np.tanh(x)

    @staticmethod        
    def tanh_backward(x: np.ndarray):
        return 1 - np.tanh(x) ** 2 # works the same as (sech ** 2), but is "more stable" for some reason
from ActivationFunctions import ActivationFunctions
import numpy as np
from typing import List

class NearualNetwork:
    def __init__(
        self,
        input_size: int,
        output_size: int,
        hidden_layers: List[int],
        activation_function: str = "relu",
        bias: bool = True,
        learning_rate: float = 0.01
    ):
        """
        initializes the neural network architecture.
        Model Assumptions:
            the input data should be in this shape (1, N) where N is the number of features
        
        Resulted Model Architecture:
            first_layer weights -> (input_size, hidden_layers[0] (if given))
            ith_layer weights -> (hidden_layers[i], hidden_layers[i+1])
            final_layer weights -> (output_size, hidden_layers[-1])

        If Bias = True, the initialized biases are like:
            first_layer bias -> (1, hidden_layers[0])
            ith_layer bias -> (1, hidden_layers[i+1])
            final_layer bias -> (1, hidden_layers[-1])
        
        Available Activation Functions: {relu, sigmoid, tanh}, both forward and backward are written
        """
        self.learning_rate = learning_rate
        self.activation_name = activation_function
        self.select_activation(self.activation_name)
        self.initialize_weights(input_size, hidden_layers, output_size)
        self.initialize_bias(input_size, hidden_layers, output_size, bias)
        
    def initialize_weights(self, input_size, hidden_layers, output_size):
        if hidden_layers and len(hidden_layers) == 0:
            limit = float (10 / np.sqrt(input_size))
            self.weights = [np.random.uniform(-limit, limit, size=(input_size, output_size))]
        else:
            limit = float (10 / np.sqrt(input_size))
            first_layer = np.random.uniform(-limit, limit, size=(input_size, hidden_layers[0]))
            self.weights = [first_layer]
            
            for i in range(len(hidden_layers)-1):
                limit = float (10 / np.sqrt(hidden_layers[i]))
                new_weights = np.random.uniform(-limit, limit, size=(hidden_layers[i], hidden_layers[i+1]))
                self.weights.append(new_weights)
            
            limit = float (10 / np.sqrt(hidden_layers[-1]))
            last_layer = np.random.uniform(-limit, limit, (hidden_layers[-1], output_size))
            self.weights.append(last_layer)
    
    def initialize_bias(self, input_size, hidden_layers, output_size, bias):
        if bias == True:
            self.bias = []
            if hidden_layers and len(hidden_layers) == 0:    
                self.bias = [np.zeros((1, output_size))]
            else:
                first_layer = np.zeros((1, hidden_layers[0]))
                self.bias = [first_layer]
            
                for i in range(len(hidden_layers)-1):
                    new_bias = np.zeros((1, hidden_layers[i+1]))
                    self.bias.append(new_bias)
            
                last_layer = np.zeros((1, output_size))
                self.bias.append(last_layer)
        
        else: self.bias = None

    def select_activation(self, activation_function):
        if activation_function == "sigmoid":
            self.activation_function = ActivationFunctions.sigmoid
            self.activation_backward = ActivationFunctions.sigmoid_backward
        elif activation_function == "relu":
            self.activation_function = ActivationFunctions.relu
            self.activation_backward = ActivationFunctions.relu_backward
        elif activation_function == "tanh":
            self.activation_function = ActivationFunctions.tanh
            self.activation_backward = ActivationFunctions.tanh_backward
        else:
            raise ValueError(f"Activation Function {activation_function}, is unavailable.")

    def forward_pass(self):
        pass
    
    def backward_pass(self):
        pass
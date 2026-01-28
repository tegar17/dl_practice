import numpy as np
from random import random

class MLP:
    def __init__(self, num_inputs=3, num_hidden=[3, 5], num_outputs=2):
        self.num_inputs = num_inputs
        self.num_hidden = num_hidden
        self.num_outputs = num_outputs

        layers = [self.num_inputs] + self.num_hidden + [self.num_outputs]

        weights = []

        #initiate size random weights (how many coneection bettwen layers)
        for i in range(len(layers)-1):
            w = np.random.rand(layers[i], layers[i+1])
            weights.append(w)

        self.weights = weights

        activations = []
        for i in range(len(layers)):
            a = np.zeros(layers[i])
            activations.append(a)
        self.activations = activations

        derivatives = []
        for i in range(len(layers)-1):
            b = np.zeros((layers[i], layers[i+1]))
            derivatives.append(b)
        self.derivatives = derivatives
        
    def forward_porp(self, inputs):
        activations = inputs
        self.activations[0] = inputs

        for i, w in enumerate(self.weights):
            #calculate net inputs
            net_inputs = np.dot(activations, w)
            #calculate the activations
            activations = self._sigmoid(net_inputs)
            self.activations[i+1] = activations
        return activations

    def _sigmoid(self, x): 
        return 1/(1 + np.exp(-x))
    
    def back_prop(self, error, verbose=False):
        for i in reversed(range(len(self.derivatives))):
            activations = self.activations[i+1]

            delta = error * self._sigmoid_derivatives(activations)
            delta_reshaped = delta.reshape(delta.shape[0], -1).T

            current_activations = self.activations[i]
            current_activations_reshaped = current_activations.reshape(current_activations.shape[0], -1)

            self.derivatives[i] = np.dot(current_activations_reshaped, delta_reshaped)         
            error = np.dot(delta, self.weights[i].T)

            if verbose:
                print("derivatives for  W{}: {}".format(i, self.derivatives[i]))

        return error
    
    def _sigmoid_derivatives(self, x):
        return x * (1.0 - x)
    
    def gradient_descent(self, learning_reate):
        for i in range(len(self.weights)):

            weights = self.weights[i]
            derivatives = self.derivatives[i]
            weights+= derivatives*learning_reate
        
    def train(self, inputs, targets, epochs, learning_rate):

        for i in range(epochs):
            sum_error = 0
            for input, target in zip(inputs, targets):
                output = self.forward_porp(input)

                error = target - output

                self.back_prop(error)
                
                self.gradient_descent(learning_rate)

                sum_error += self._mse(target, output)
            print("Error: {} at epochs {}".format(sum_error/len(inputs), i))
    
    def _mse(self, target, output):
        return np.average((target-output)**2)

if __name__ == '__main__':
    inputs = np.array([[random() / 2 for _ in range(2)] for _ in range(1000)])
    targets = np.array([[i[0] + i[1]] for i in inputs])
    mlp = MLP(2, [5], 1)

    mlp.train(inputs, targets, 50, 0.1)


    
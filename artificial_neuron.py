import math
def sigmoid(x):
    return 1/(1+math.e**(-x))

def activate(inputs, weights):
    sum = 0 
    for i in range(len(input)):
        sum+= input[i]*weight[i]
    output = sigmoid(sum)
    return output

if __name__ == '__main__':
    input = [0.5, 0.3, 0.2]
    weight = [0.4, 0.7, 0.2]
    output = activate(input, weight)
    print(output)
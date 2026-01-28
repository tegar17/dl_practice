import os
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
import numpy as np
from random import random
from sklearn.model_selection import train_test_split
import tensorflow as tf

def generate_datasets(num_sampels, test_size):
    x = np.array([[random()/2 for _ in range(2)] for _ in range(num_sampels)])
    y = np.array([[i[0] + i[1]] for i in x])

    x_train, x_test, y_train, Y_test = train_test_split(x, y, test_size=test_size)
    return x_train, x_test, y_train, Y_test

if __name__ == "__main__":
    x_train, x_test, y_train, Y_test = generate_datasets(5000, 0.3)

    #Build model
    model  = tf.keras.Sequential([
        tf.keras.layers.Dense(5, input_dim=2, activation='sigmoid'),
        tf.keras.layers.Dense(1, activation='sigmoid')
    ])
    #compile model
    optimizer = tf.keras.optimizers.SGD(learning_rate=0.1)
    model.compile(optimizer=optimizer, loss='MSE')

    #train model
    model.fit(x_train, y_train, epochs=100)

    #evaluate model
    print("\nModel evaluation: ")
    model.evaluate(x_test, Y_test, verbose=1)

    #make prediction
    data = np.array([[0.1, 0.2], [0.2, 0.2]])
    predictions = model.predict(data)
    print("\nPrediction: ")
    for a, b in zip(data, predictions):
        print("{} + {} = {}".format(a[0], a[1], b[0] ))
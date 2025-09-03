'''
HPDC Group Project - Convolutional Neural Network
Aadit Patel

'''

#imports
import numpy as np
import tensorflow as tf
from tensorflow.keras import datasets, layers, models
import matplotlib.pyplot as plt

(train_images, train_labels), (test_images, test_labels) = tf.keras.datasets.cifar10.load_data()

#normalize pixel values
train_images, test_images = train_images/255.0, test_images/255.0

model = models.Sequential()

# --- ReLU is not a layer but applied as the activation function in each conv layer ---
# --- Max pooling conducted after each conv layer ---
#First convolutional layer
model.add(layers.Conv2D(32, (3, 3), activation='relu', input_shape=(32, 32, 3)))
model.add(layers.MaxPooling2D((2, 2)))

#Second convolutional layer
model.add(layers.Conv2D(64, (3, 3), activation='relu'))
model.add(layers.MaxPooling2D((2, 2)))

#Third convolutional layer
model.add(layers.Conv2D(64, (3, 3), activation='relu'))
model.add(layers.MaxPooling2D((2, 2)))

#Flattening layer
model.add(layers.Flatten())

#Connect all the layers
model.add(layers.Dense(64, activation='relu'))

#Softmax layer
model.add(layers.Dense(10, activation='softmax'))

model.compile(optimizer='adam',
              loss='sparse_categorical_crossentropy',
              metrics=['accuracy'])

model.fit(train_images, train_labels, epochs=1, 
          validation_data=(test_images, test_labels))

test_loss, test_acc = model.evaluate(test_images, test_labels)
print(f"Test accuracy: {test_acc}")

predictions = model.predict(test_images)
print('Prediction:\n')
print(predictions)
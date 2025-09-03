'''
HPDC Group Project - Convolutional Neural Network
Aadit Patel

'''

#imports
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.model_selection import train_test_split
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.optimizers import SGD
import os
import numpy as np
from PIL import Image

#datasets
train_dir = 'gtsrb\Train'
test_dir = 'gtsrb\Test'

# Setting variables for later use
data = []
labels = []
classes = 43
cur_path = os.getcwd()

#download images and their labels 
for i in range(classes):
    path = os.path.join('gtsrb/','train',str(i))
    images = os.listdir(path)

    for a in images:
        image = Image.open(path + '/'+ a)
        image = image.resize((30,30))
        image = np.array(image)
        data.append(image)
        labels.append(i)

#lists to NP array
data = np.array(data)
labels = np.array(labels)
#print(data.shape, labels.shape)

#train/test splitting
X_train, X_test, y_train, y_test = train_test_split(data, labels, test_size=0.2, random_state=42)

print(X_train.shape, X_test.shape, y_train.shape, y_test.shape)

#One hot encoding
y_train = to_categorical(y_train, 43)
y_test = to_categorical(y_test, 43)


# --- ReLU used at activation function as described in the paper and max pooling aswell---
model = tf.keras.models.Sequential([
    tf.keras.layers.Conv2D(32, (3, 3), activation='relu', input_shape=(32, 32, 3)),
    tf.keras.layers.MaxPooling2D((2, 2)),
    tf.keras.layers.Conv2D(64, (3, 3), activation='relu'),
    tf.keras.layers.MaxPooling2D((2, 2)),
    tf.keras.layers.Dropout(rate=0.2),
    tf.keras.layers.Conv2D(128, (3, 3), activation='relu'),
    tf.keras.layers.MaxPooling2D((2, 2)),
    tf.keras.layers.Flatten(),
    tf.keras.layers.Dense(128, activation='relu'),
    tf.keras.layers.Dense(43, activation='softmax')
])

# Compile the model
model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

# Train the model
#model.fit(train_generator, epochs=1, validation_data=test_generator)
model.summary()
epochs = 20
model.fit(X_train, y_train, batch_size=128, epochs=epochs, validation_data=(X_test, y_test))

model.save('gtsrb_cnn_model.h5')

#Evaluate model test accuracy
test_loss, test_acc = model.evaluate(X_test, y_test)
print(f"Accuracy of model: {test_acc}")

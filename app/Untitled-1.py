# %%
import numpy as np
from tensorflow.keras.datasets import mnist
from tensorflow.keras import layers, models

# %%
import sys
sys.path.append("..")   # IMPORTANT (so notebook can access utils)

from utils.data_loader import load_operator_data

# %%
op_images, op_labels = load_operator_data("../data")

print("Operator images:", op_images.shape)
print("Operator labels:", op_labels.shape)

# %%
(x_train, y_train), (x_test, y_test) = mnist.load_data()

print(x_train.shape)  # should be (60000, 28, 28)

# %%
# Reduce digits to balance dataset
x_train = x_train[:10000]
y_train = y_train[:10000]

# %%
op_images = np.repeat(op_images, 8, axis=0)
op_labels = np.repeat(op_labels, 8, axis=0)

# %%
op_images = np.repeat(op_images, 8, axis=0)
op_labels = np.repeat(op_labels, 8, axis=0)

# %%
x_train = np.concatenate((x_train, op_images))
y_train = np.concatenate((y_train, op_labels))

# %%
x_train = x_train.reshape(-1, 28, 28, 1)
x_test = x_test.reshape(-1, 28, 28, 1)

# %%
x_train = x_train / 255.0
x_test = x_test / 255.0

# %%
model = models.Sequential([
    layers.Reshape((28,28,1), input_shape=(28,28)),
    layers.Conv2D(32, (3,3), activation='relu'),
    layers.MaxPooling2D(),
    layers.Conv2D(64, (3,3), activation='relu'),
    layers.MaxPooling2D(),
    layers.Flatten(),
    layers.Dense(128, activation='relu'),
    layers.Dense(14, activation='softmax')
])

# %%
model.compile(optimizer='adam',
              loss='sparse_categorical_crossentropy',
              metrics=['accuracy'])

# %%
model.fit(x_train, y_train, epochs=5, validation_data=(x_test, y_test))

# %%
model.save("../model/model.h5")



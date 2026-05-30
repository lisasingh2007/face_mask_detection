# importing necessary libraries
import numpy as np
import matplotlib.pyplot as plt
import os
from PIL import Image

from sklearn.model_selection import train_test_split
from tensorflow import keras
from tensorflow.keras import layers


# loading dataset
with_mask_path = "data/with_mask/"
without_mask_path = "data/without_mask/"

with_mask_files = os.listdir(with_mask_path)
without_mask_files = os.listdir(without_mask_path)

print("With mask images:", len(with_mask_files))
print("Without mask images:", len(without_mask_files))


# creating labels
with_mask_labels = [1] * len(with_mask_files)
without_mask_labels = [0] * len(without_mask_files)

labels = with_mask_labels + without_mask_labels


# loading and processing images
data = []

# with mask images
for img_file in with_mask_files:
    image = Image.open(with_mask_path + img_file)
    image = image.resize((128, 128))
    image = image.convert("RGB")
    data.append(np.array(image))

# without mask images
for img_file in without_mask_files:
    image = Image.open(without_mask_path + img_file)
    image = image.resize((128, 128))
    image = image.convert("RGB")
    data.append(np.array(image))

X = np.array(data)
Y = np.array(labels)

print("X shape:", X.shape)
print("Y shape:", Y.shape)


# train test split
X_train, X_test, Y_train, Y_test = train_test_split(
    X, Y, test_size=0.2, random_state=2
)

# normalize
X_train_scaled = X_train / 255.0
X_test_scaled = X_test / 255.0


# building the CNN model
model = keras.Sequential([
    layers.Conv2D(32, (3,3), activation='relu', input_shape=(128,128,3)),
    layers.MaxPooling2D(2,2),

    layers.Conv2D(32, (3,3), activation='relu'),
    layers.MaxPooling2D(2,2),

    layers.Flatten(),

    layers.Dense(128, activation='relu'),
    layers.Dropout(0.5),

    layers.Dense(64, activation='relu'),
    layers.Dropout(0.5),

    layers.Dense(2, activation='softmax')
])


# compiling the model
model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)


# training the model
history = model.fit(
    X_train_scaled,
    Y_train,
    epochs=10,
    validation_split=0.1,
    verbose=1
)


# evaluation
loss, accuracy = model.evaluate(X_test_scaled, Y_test)
print("\nTest Loss:", loss)
print("Test Accuracy:", accuracy)


# improving the model by adding more dropout and reducing epochs to prevent overfitting
model_new = keras.Sequential([
    layers.Conv2D(32, (3,3), activation='relu', input_shape=(128,128,3)),
    layers.MaxPooling2D(2,2),

    layers.Conv2D(32, (3,3), activation='relu'),
    layers.MaxPooling2D(2,2),

    layers.Flatten(),

    layers.Dense(128, activation='relu'),
    layers.Dropout(0.7),

    layers.Dense(64, activation='relu'),
    layers.Dropout(0.7),

    layers.Dense(2, activation='softmax')
])

model_new.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

history_new = model_new.fit(
    X_train_scaled,
    Y_train,
    validation_split=0.2,
    epochs=5,
    verbose=1
)

loss_new, accuracy_new = model_new.evaluate(X_test_scaled, Y_test)

print("\nImproved Model Results")
print("Test Loss:", loss_new)
print("Test Accuracy:", accuracy_new)

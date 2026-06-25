#!/usr/bin/env python
# coding: utf-8

import os
# Set your Kaggle credentials before importing kagglehub if needed
# os.environ["KAGGLE_USERNAME"] = "your_kaggle_username"
# os.environ["KAGGLE_KEY"] = "your_kaggle_api_key"

import kagglehub
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import LabelBinarizer

# --- Unified Keras 3 / TensorFlow 2.16+ Imports ---
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Conv2D, MaxPool2D, Flatten, Dropout, BatchNormalization
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import ReduceLROnPlateau

# ==========================================================
# 1. FETCH DATASET DIRECTLY FROM KAGGLE
# ==========================================================
print("📥 Fetching dataset directly from Kaggle...")
# Automatically downloads the latest version of the sign-language-mnist dataset
dataset_path = kagglehub.dataset_download("datamunge/sign-language-mnist")
print(f"✅ Dataset downloaded successfully to local cache: {dataset_path}")

# Construct paths dynamically based on the downloaded directory location
train_csv_path = os.path.join(dataset_path, "sign_mnist_train.csv")
test_csv_path = os.path.join(dataset_path, "sign_mnist_test.csv")

# Load Data dynamically without hardcoded absolute drive paths
train_df = pd.read_csv(train_csv_path)
test_df = pd.read_csv(test_csv_path)
print("📊 Data loaded into dataframes successfully.")

# ==========================================================
# 2. DATA PROCESSING & MATRIX MODEL PREPARATION
# ==========================================================

# Visualize label distribution (optional)
plt.figure(figsize=(10, 6))
sns.countplot(x='label', data=train_df)
plt.title("Label Counts in Training Data")
plt.show()

# Separate features and labels
y_train = train_df['label']
y_test = test_df['label']
x_train = train_df.drop('label', axis=1).values
x_test = test_df.drop('label', axis=1).values

# One-hot encode labels
label_binarizer = LabelBinarizer()
y_train = label_binarizer.fit_transform(y_train)
y_test = label_binarizer.transform(y_test)

# Normalize pixel values
x_train = x_train / 255.0
x_test = x_test / 255.0

# Reshape for 2D CNN input layer shapes
x_train = x_train.reshape(-1, 28, 28, 1)
x_test = x_test.reshape(-1, 28, 28, 1)

# Data augmentation mapping setup
datagen = ImageDataGenerator(
    rotation_range=10,
    zoom_range=0.1,
    width_shift_range=0.1,
    height_shift_range=0.1
)
datagen.fit(x_train)

# ==========================================================
# 3. CNN ARCHITECTURE DEFINITION
# ==========================================================
model = Sequential([
    Conv2D(75, (3,3), activation='relu', padding='same', input_shape=(28,28,1)),
    BatchNormalization(),
    MaxPool2D((2,2), padding='same'),
    Conv2D(50, (3,3), activation='relu', padding='same'),
    Dropout(0.2),
    BatchNormalization(),
    MaxPool2D((2,2), padding='same'),
    Conv2D(25, (3,3), activation='relu', padding='same'),
    BatchNormalization(),
    MaxPool2D((2,2), padding='same'),
    Flatten(),
    Dense(512, activation='relu'),
    Dropout(0.3),
    Dense(24, activation='softmax')
])

model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
model.summary()

# Learning rate reduction callback loop
lr_reduction = ReduceLROnPlateau(monitor='val_accuracy', patience=2, factor=0.5, min_lr=1e-5, verbose=1)

# ==========================================================
# 4. TRAIN & EVALUATE RUN MODEL CONFIG
# ==========================================================
history = model.fit(
    datagen.flow(x_train, y_train, batch_size=128),
    epochs=20,
    validation_data=(x_test, y_test),
    callbacks=[lr_reduction]
)

# Evaluate on test split
test_loss, test_acc = model.evaluate(x_test, y_test)
print(f"\n🚀 Final Results -> Test Accuracy: {test_acc * 100:.2f}%")

# Export weight layers file out locally
model.save('smnist.h5')
print("💾 Model saved successfully as 'smnist.h5' in project root.")

# Plot accuracy and loss performance metrics
epochs = range(1, 21)
plt.figure(figsize=(14,5))
plt.subplot(1,2,1)
plt.plot(epochs, history.history['accuracy'], label='Train Acc')
plt.plot(epochs, history.history['val_accuracy'], label='Val Acc')
plt.title('Accuracy Evaluation Matrix')
plt.legend()
plt.subplot(1,2,2)
plt.plot(epochs, history.history['loss'], label='Train Loss')
plt.plot(epochs, history.history['val_loss'], label='Val Loss')
plt.title('Loss Loss Evaluation Matrix')
plt.legend()
plt.show()
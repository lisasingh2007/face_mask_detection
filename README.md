# Face Mask Detection using Deep Learning

## Overview

This project focuses on building a Deep Learning model to classify whether a person is wearing a face mask or not using image data.

The project was developed using Convolutional Neural Networks (CNNs) with TensorFlow and Keras. The model was trained on image datasets containing masked and unmasked faces and achieved strong classification performance.

The project demonstrates practical applications of Computer Vision and Deep Learning in image classification tasks.

---

## Dataset

* **Source:** Kaggle
* **Dataset Type:** Image dataset containing:

  * Faces with masks
  * Faces without masks

The dataset was split into:

* Training data
* Validation data
* Test data

---

## Technologies Used

### Programming Language

* Python

### Libraries & Frameworks

* TensorFlow
* Keras
* NumPy
* Matplotlib
* OpenCV
* Scikit-learn

---

## Project Workflow

### 1. Data Collection & Preprocessing

The image dataset was loaded and preprocessed before training.

Preprocessing steps included:

* Resizing images to a fixed input size
* Converting images into NumPy arrays
* Normalizing pixel values
* Encoding labels
* Splitting data into training and testing sets

This ensured the dataset was suitable for Deep Learning model training.

---

### 2. Data Visualization

Visualized sample images from both classes:

* With Mask
* Without Mask

This helped verify:

* Dataset quality
* Correct labeling
* Image consistency

---

### 3. Model Building

A Convolutional Neural Network (CNN) was implemented using TensorFlow/Keras.

The architecture included:

* Convolutional layers
* Max pooling layers
* Flatten layer
* Dense layers
* Output classification layer

The CNN was designed to automatically extract important facial features from images.

---

### 4. Model Training

The model was trained on the training dataset while monitoring validation performance.

Training included:

* Forward propagation
* Backpropagation
* Loss optimization
* Accuracy evaluation

Performance metrics such as training accuracy and validation accuracy were tracked across epochs.

---

### 5. Model Evaluation

The trained model was evaluated on unseen test images.

Evaluation metrics included:

* Accuracy
* Loss
* Prediction visualization

The model demonstrated strong performance in distinguishing masked and unmasked faces.

---

## Results

* Successfully classified face mask usage from image inputs
* Achieved high validation accuracy during training
* Demonstrated practical implementation of Computer Vision techniques

---

## Skills Demonstrated

* Deep Learning
* Computer Vision
* CNN Architecture
* Image Preprocessing
* TensorFlow/Keras
* Model Evaluation
* Data Visualization

---

## Future Improvements

* Implement real-time face mask detection using webcam input
* Use transfer learning models such as ResNet
* Improve performance using data augmentation
* Deploy the model as a web application using Streamlit or Flask
* Add object detection for multiple faces in real time

---


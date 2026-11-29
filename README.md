# Handwritten Digit Recognizer (CNN)

A Convolutional Neural Network (CNN) trained on the MNIST dataset to classify handwritten digits (`0`–`9`), paired with an interactive Gradio sketchpad UI.

## Overview
- **Architecture:** 2D CNN (`Conv2D` + `MaxPooling2D` + `Flatten` + `Dropout` + `Dense` with `softmax`)
- **Input Format:** `28x28` grayscale images normalized to `0.0–1.0`, reshaped to `(1, 28, 28, 1)`
- **MNIST Test Accuracy:** `99.13%`

## Usage
1. Open the notebook in Google Colab.
2. Run all cells to train or load `digit_recognizer.keras` and launch the Gradio drawing interface.
3. Draw a single digit (`0`–`9`) on the sketchpad to view predicted probabilities.

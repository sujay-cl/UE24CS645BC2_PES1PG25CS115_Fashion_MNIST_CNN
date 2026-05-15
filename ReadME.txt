Project: Convolutional Neural Network from Scratch for Fashion MNIST Classification

1. Project Objective
The objective of this project is to construct a Convolutional Neural Network (CNN) entirely from fundamental mathematical principles and Linear Algebra, without reliance on high-level machine learning frameworks such as TensorFlow or PyTorch. This implementation fulfills the requirements of DLTP Assignment 1.

The network is designed to classify the Fashion MNIST dataset, which consists of 70,000 grayscale images of clothing items, each measuring 28x28 pixels, categorized into 10 distinct classes. By building the forward and backward passes from scratch, this project demonstrates a deep understanding of neural network mechanics, parameter optimization, and gradient-based learning.

2. Technology Stack and Dependencies
To ensure a rigorous "from scratch" implementation, the libraries utilized were strictly limited:
- NumPy (numpy): Utilized for all core mathematical operations. Neural network training relies heavily on matrix multiplication and multidimensional array manipulation.
- Standard Python Libraries (urllib, gzip, os): Utilized to construct a custom data loader to fetch and parse the raw IDX binary files.
- Matplotlib (matplotlib.pyplot): Utilized exclusively for post-training data visualization to plot the model's loss and accuracy metrics over time.

3. Network Architecture and Parameter Analysis
The network architecture contains a total of 13,602 learnable parameters.

     Convolutional Layer (Conv2D)
- Purpose: Slides 8 kernels over the image to detect spatial patterns like edges and textures.
- Rationale: 8 filters provide sufficient feature extraction while remaining computationally feasible for pure Python execution.
- Parameters: 72 (8 filters * 3x3 weights).
- Output Shape: (8, 26, 26).

     ReLU Activation
- Purpose: Introduces non-linearity (f(x) = max(0, x)) to allow the network to learn complex mappings.
- Rationale: ReLU prevents the vanishing gradient problem, ensuring efficient weight updates during backpropagation.

     Max Pooling Layer (MaxPool2D)
- Purpose: Reduces spatial dimensions by keeping the maximum value in 2x2 windows.
- Rationale: Introduces spatial invariance and reduces inputs for the final dense layer to prevent overfitting.
- Output Shape: (8, 13, 13).

     Flatten Layer
- Purpose: Reshapes the 3D feature maps into a 1D vector.
- Rationale: Acts as the bridge between spatial convolutional layers and the classification layer.
- Output Shape: (1, 1352).

     Fully Connected Layer (Dense)
- Purpose: Acts as the final decision-maker to classify features into one of 10 categories.
- Rationale: Every input node is connected to each output node to calculate the probability of each class.
- Parameters: 13,530 ((1352 weights * 10 outputs) + 10 biases).
- Output Shape: (1, 10).

     Output Activation and Loss Function
- Configuration: Softmax activation paired with Cross-Entropy Loss.
- Rationale: Provides a stable gradient (Predictions - Targets) for the start of backpropagation.

    Empirical Results
The model was trained on 1,000 samples for 3 epochs using Stochastic Gradient Descent (SGD).
- Epoch 1: Average Loss: 1.2780, Accuracy: 56.20%
- Epoch 2: Average Loss: 0.7713, Accuracy: 74.60%
- Epoch 3: Average Loss: 0.6012, Accuracy: 81.20%

Execution Instructions
1. Ensure Python 3.x is installed.
2. Install dependencies: pip install numpy matplotlib
3. Execute the core Python script: python cnn.py
4. The script will automatically download the data, train the model, and save a performance graph (training_metrics_smooth.png).


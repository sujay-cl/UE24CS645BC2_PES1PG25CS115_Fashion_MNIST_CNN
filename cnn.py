import numpy as np
import urllib.request
import gzip
import os
import matplotlib.pyplot as plt

# DATA LOADER (No External Libraries except NumPy)
def load_fashion_mnist(download_dir='./data'):
    """Downloads and loads the Fashion MNIST dataset from scratch."""
    base_url = 'https://github.com/zalandoresearch/fashion-mnist/raw/master/data/fashion/'
    files = {
        'x_train': 'train-images-idx3-ubyte.gz',
        'y_train': 'train-labels-idx1-ubyte.gz',
        'x_test': 't10k-images-idx3-ubyte.gz',
        'y_test': 't10k-labels-idx1-ubyte.gz'
    }
    
    if not os.path.exists(download_dir):
        os.makedirs(download_dir)
        
    data = {}
    for name, filename in files.items():
        filepath = os.path.join(download_dir, filename)
        if not os.path.exists(filepath):
            print(f"Downloading {filename}...")
            req = urllib.request.Request(base_url + filename, headers={'User-Agent': 'Mozilla/5.0'})
            with urllib.request.urlopen(req) as response, open(filepath, 'wb') as out_file:
                out_file.write(response.read())
        
        with gzip.open(filepath, 'rb') as f:
            if 'labels' in filename:
                data[name] = np.frombuffer(f.read(), np.uint8, offset=8)
            else:
                data[name] = np.frombuffer(f.read(), np.uint8, offset=16).reshape(-1, 28, 28)
                
    return (data['x_train'], data['y_train']), (data['x_test'], data['y_test'])

# ACTIVATION & LOSS FUNCTIONS
class ReLU:
    def forward(self, input_data):
        self.input = input_data
        return np.maximum(0, input_data)

    def backward(self, output_gradient, learning_rate):
        return output_gradient * (self.input > 0)

class SoftmaxCrossEntropy:
    def forward(self, input_data):
        shifted_logits = input_data - np.max(input_data, axis=-1, keepdims=True)
        exps = np.exp(shifted_logits)
        self.probabilities = exps / np.sum(exps, axis=-1, keepdims=True)
        return self.probabilities

    def loss(self, y_true):
        eps = 1e-15
        return -np.sum(y_true * np.log(self.probabilities + eps)) / y_true.shape[0]

    def backward(self, y_true):
        return (self.probabilities - y_true) / y_true.shape[0]

# LAYER DEFINITIONS
# 
class Conv2D:
    def __init__(self, num_filters, kernel_size=3):
        self.num_filters = num_filters
        self.kernel_size = kernel_size
        self.filters = np.random.randn(num_filters, kernel_size, kernel_size) * 0.1

    def forward(self, input_data):
        self.input = input_data
        h, w = input_data.shape
        out_h = h - self.kernel_size + 1
        out_w = w - self.kernel_size + 1
        
        self.output = np.zeros((self.num_filters, out_h, out_w))
        
        for f in range(self.num_filters):
            for i in range(out_h):
                for j in range(out_w):
                    receptive_field = self.input[i:i+self.kernel_size, j:j+self.kernel_size]
                    self.output[f, i, j] = np.sum(receptive_field * self.filters[f])
                    
        return self.output

    def backward(self, output_gradient, learning_rate):
        d_filters = np.zeros_like(self.filters)
        d_input = np.zeros_like(self.input)
        _, out_h, out_w = output_gradient.shape
        
        for f in range(self.num_filters):
            for i in range(out_h):
                for j in range(out_w):
                    receptive_field = self.input[i:i+self.kernel_size, j:j+self.kernel_size]
                    d_filters[f] += output_gradient[f, i, j] * receptive_field
                    d_input[i:i+self.kernel_size, j:j+self.kernel_size] += output_gradient[f, i, j] * self.filters[f]
                    
        self.filters -= learning_rate * d_filters
        return d_input

class MaxPool2D:
    def __init__(self, pool_size=2):
        self.pool_size = pool_size

    def forward(self, input_data):
        self.input = input_data
        num_filters, h, w = input_data.shape
        out_h = h // self.pool_size
        out_w = w // self.pool_size
        
        self.output = np.zeros((num_filters, out_h, out_w))
        
        for f in range(num_filters):
            for i in range(out_h):
                for j in range(out_w):
                    start_i = i * self.pool_size
                    start_j = j * self.pool_size
                    receptive_field = self.input[f, start_i:start_i+self.pool_size, start_j:start_j+self.pool_size]
                    self.output[f, i, j] = np.max(receptive_field)
                    
        return self.output

    def backward(self, output_gradient, learning_rate):
        d_input = np.zeros_like(self.input)
        num_filters, out_h, out_w = output_gradient.shape
        
        for f in range(num_filters):
            for i in range(out_h):
                for j in range(out_w):
                    start_i = i * self.pool_size
                    start_j = j * self.pool_size
                    receptive_field = self.input[f, start_i:start_i+self.pool_size, start_j:start_j+self.pool_size]
                    
                    max_idx = np.unravel_index(np.argmax(receptive_field), receptive_field.shape)
                    d_input[f, start_i + max_idx[0], start_j + max_idx[1]] = output_gradient[f, i, j]
                    
        return d_input

class Flatten:
    def forward(self, input_data):
        self.input_shape = input_data.shape
        return input_data.flatten().reshape(1, -1)

    def backward(self, output_gradient, learning_rate):
        return output_gradient.reshape(self.input_shape)

class Dense:
    def __init__(self, input_size, output_size):
        self.weights = np.random.randn(input_size, output_size) * np.sqrt(2. / input_size)
        self.biases = np.zeros((1, output_size))

    def forward(self, input_data):
        self.input = input_data
        return np.dot(self.input, self.weights) + self.biases

    def backward(self, output_gradient, learning_rate):
        d_weights = np.dot(self.input.T, output_gradient)
        d_biases = np.sum(output_gradient, axis=0, keepdims=True)
        d_input = np.dot(output_gradient, self.weights.T)
        
        self.weights -= learning_rate * d_weights
        self.biases -= learning_rate * d_biases
        
        return d_input

# TRAINING PIPELINE
def to_categorical(y, num_classes=10):
    one_hot = np.zeros((len(y), num_classes))
    one_hot[np.arange(len(y)), y] = 1
    return one_hot

def train_cnn():
    print("Loading Fashion MNIST dataset (Pure Python)...")
    (x_train, y_train), (x_test, y_test) = load_fashion_mnist()
    
    # Normalize pixel values to 0-1
    x_train = x_train / 255.0
    x_test = x_test / 255.0
    
    y_train_oh = to_categorical(y_train)
    
    # Define Network Architecture
    conv = Conv2D(num_filters=8, kernel_size=3) 
    relu1 = ReLU()
    pool = MaxPool2D(pool_size=2)               
    flatten = Flatten()                         
    dense = Dense(1352, 10)                     
    activation = SoftmaxCrossEntropy()

    epochs = 3
    learning_rate = 0.01
    train_size = 1000 
    
    # Track metrics for plotting
    history_loss = []
    history_acc = []
    
    print(f"Starting training on {train_size} samples for {epochs} epochs...")
    
    for epoch in range(epochs):
        total_loss = 0
        correct_predictions = 0
        
        for i in range(train_size):
            # Forward Pass
            x = x_train[i]
            y = y_train_oh[i:i+1]
            
            out1 = conv.forward(x)
            out2 = relu1.forward(out1)
            out3 = pool.forward(out2)
            out4 = flatten.forward(out3)
            out5 = dense.forward(out4)
            probs = activation.forward(out5)
            
            # Loss and accuracy
            loss = activation.loss(y)
            total_loss += loss
            if np.argmax(probs) == y_train[i]:
                correct_predictions += 1
                
            # Backward Pass
            grad = activation.backward(y)
            grad = dense.backward(grad, learning_rate)
            grad = flatten.backward(grad, learning_rate)
            grad = pool.backward(grad, learning_rate)
            grad = relu1.backward(grad, learning_rate)
            grad = conv.backward(grad, learning_rate)
            
            if (i+1) % 250 == 0:
                print(f"  Step {i+1}/{train_size} - Loss: {total_loss/(i+1):.4f}")
                
        # Calculate and store epoch metrics
        epoch_loss = total_loss / train_size
        epoch_acc = (correct_predictions / train_size) * 100
        
        history_loss.append(epoch_loss)
        history_acc.append(epoch_acc)
        
        print(f"Epoch {epoch+1}/{epochs} completed. Avg Loss: {epoch_loss:.4f}, Accuracy: {epoch_acc:.2f}%")

    # PLOT AND SAVE GRAPHS
    print("Generating and saving performance graphs...")
    plt.figure(figsize=(10, 4))
    
    # Plot 1: Loss
    plt.subplot(1, 2, 1)
    plt.plot(range(1, epochs+1), history_loss, marker='o', color='red')
    plt.title('Training Loss per Epoch')
    plt.xlabel('Epoch')
    plt.ylabel('Average Loss')
    plt.xticks(range(1, epochs+1))
    plt.grid(True, linestyle='--', alpha=0.7)
    
    # Plot 2: Accuracy
    plt.subplot(1, 2, 2)
    plt.plot(range(1, epochs+1), history_acc, marker='o', color='blue')
    plt.title('Training Accuracy per Epoch')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy (%)')
    plt.xticks(range(1, epochs+1))
    plt.grid(True, linestyle='--', alpha=0.7)
    
    plt.tight_layout()
    
    # Save the image
    filename = 'training_metrics.png'
    plt.savefig(filename)
    print(f"Success! Graph saved in your directory as '{filename}'.")

if __name__ == "__main__":
    train_cnn()
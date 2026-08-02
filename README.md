# Handwritten Digit Recognizer using CNN

A complete implementation of a Convolutional Neural Network (CNN) trained on the MNIST dataset to recognize handwritten digits. This project is designed to teach core concepts in deep learning, image processing, and neural networks.

## Project Overview

This project includes:
- **mnist_cnn.py**: Complete training pipeline with visualization
- **predict_digit.py**: Load trained model and make predictions on custom images
- **Educational documentation**: Detailed explanations of concepts

## Prerequisites

```bash
pip install torch torchvision matplotlib numpy pillow
```

## Key Concepts Explained

### 1. MNIST Dataset
- **What it is**: 70,000 images of handwritten digits (0-9)
- **Image size**: 28×28 pixels in grayscale
- **Split**: 60,000 training images, 10,000 test images
- **Normalization**: Normalized to mean=0.1307, std=0.3081 for faster training

### 2. Convolutional Neural Networks (CNNs)

CNNs are specialized neural networks designed for image processing. They work by applying **filters** (small matrices) that slide across the image to extract features.

#### Key Components:

**Convolutional Layers**
- Apply multiple filters to detect features (edges, shapes, patterns)
- In our model: Conv1 (32 filters), Conv2 (64 filters)
- Each filter learns to recognize different patterns
- Kernel size 5×5 captures small local patterns

**Activation Functions (ReLU)**
- Introduces non-linearity to learn complex patterns
- Formula: ReLU(x) = max(0, x)
- Helps model learn non-linear decision boundaries

**Pooling Layers**
- Reduces spatial dimensions (downsampling)
- MaxPool(2,2) takes the maximum value in each 2×2 window
- Reduces computation and helps detect features at different scales
- Makes network more robust to small shifts in images

**Fully Connected Layers**
- Processes flattened features from convolutional layers
- FC1: 3136 → 128 neurons (learns complex relationships)
- FC2: 128 → 10 neurons (outputs for each digit 0-9)

**Dropout**
- Randomly deactivates neurons during training (50% in this model)
- Prevents overfitting by forcing network to learn redundant representations
- Only active during training, disabled during evaluation

### 3. Model Architecture

```
Input (1×28×28)
    ↓
Conv2d(1→32, kernel=5) + ReLU + MaxPool(2,2)
    ↓ [32×14×14]
Conv2d(32→64, kernel=5) + ReLU + MaxPool(2,2)
    ↓ [64×7×7]
Flatten → [3136]
    ↓
FC(3136→128) + ReLU + Dropout(0.5)
    ↓
FC(128→10)
    ↓
Output (10 classes: digits 0-9)
```

### 4. Training Process

**Loss Function**: Cross-Entropy Loss
- Measures difference between predicted and actual probability distributions
- Common choice for multi-class classification

**Optimizer**: Adam
- Adaptive learning rate optimizer
- Better than basic SGD for most applications
- Learning rate: 0.001

**Training Loop**:
1. Forward pass: Input → Network → Output predictions
2. Compute loss: Compare predictions with ground truth
3. Backward pass: Compute gradients using backpropagation
4. Update weights: Adjust parameters to reduce loss
5. Repeat for multiple epochs

### 5. Evaluation Metrics

- **Loss**: How wrong the model's predictions are
- **Accuracy**: Percentage of correct predictions
- **Train vs Test**: Monitor for overfitting

## Running the Project

### Step 1: Train the Model

```bash
python mnist_cnn.py
```

This will:
- Download MNIST dataset (on first run)
- Train the CNN for 10 epochs
- Display training progress
- Save model to `mnist_cnn_model.pth`
- Generate plots showing training progress
- Generate predictions on test samples

**Expected Results**:
- Final Test Accuracy: ~99%
- Training time: ~5-10 minutes (CPU) or ~1-2 minutes (GPU)

### Step 2: Make Predictions

Use the trained model to make predictions:

```bash
python predict_digit.py
```

Or make predictions on custom images:

```python
from predict_digit import predict_from_file

prediction, confidence = predict_from_file('my_digit.png')
print(f"Predicted digit: {prediction} with confidence {confidence*100:.1f}%")
```

## Understanding the Output

### Training Plots
- **Loss curves**: Should decrease over time (network learning)
- **Accuracy curves**: Should increase over time
- **Train vs Test gap**: Small gap indicates good generalization

### Prediction Output
```
Prediction Results:
Predicted Digit: 7
Confidence: 99.87%

All Probabilities:
  0: 0.00%
  1: 0.00%
  ...
  7: 99.87%  ← Highest probability
  ...
  9: 0.01%
```

## Key Learning Points

1. **Feature Learning**: Early convolutional layers learn simple features (edges), later layers learn complex patterns (shapes)

2. **Spatial Hierarchy**: CNNs exploit the spatial structure of images through local connections and parameter sharing

3. **Dimensionality Reduction**: Pooling reduces computation while preserving important information

4. **Regularization**: Dropout prevents overfitting by learning redundant representations

5. **Backpropagation**: Gradients flow backward through all layers, updating weights to minimize loss

## Experiments to Try

1. **Change network architecture**:
   - Add more convolutional layers
   - Change filter sizes and numbers
   - Modify dropout rates

2. **Adjust hyperparameters**:
   - Learning rate (try 0.0001 vs 0.01)
   - Batch size (try 64 vs 256)
   - Number of epochs

3. **Data augmentation**:
   - Add random rotations or shifts
   - Add noise to training data
   - See how it affects generalization

4. **Visualization**:
   - Visualize learned filters in first convolutional layer
   - Visualize feature maps at different layers
   - Create confusion matrix for misclassifications

## Common Issues & Solutions

**Issue**: Out of Memory (OOM)
- **Solution**: Reduce batch_size in hyperparameters section

**Issue**: Training is slow
- **Solution**: Check if using GPU (print shows device type). Install CUDA for faster training

**Issue**: Low accuracy
- **Solution**: Ensure data is normalized correctly, check model architecture matches training script

## Mathematical Background (Optional)

### Convolution Operation
For a single filter:
```
Output[i,j] = ∑∑ Input[i+m, j+n] * Filter[m,n] + bias
```

### ReLU Activation
```
f(x) = max(0, x)
```

### Softmax (converts logits to probabilities)
```
P(class i) = exp(logits[i]) / ∑_j exp(logits[j])
```

### Cross-Entropy Loss
```
Loss = -∑ y_true[i] * log(y_pred[i])
```

## References

- [MNIST Dataset](http://yann.lecun.com/exdb/mnist/)
- [CNN Explanation](https://cs231n.github.io/convolutional-networks/)
- [PyTorch Documentation](https://pytorch.org/docs/stable/index.html)
- [Backpropagation Explained](https://medium.com/analytics-vidhya/backpropagation-explained-6437c3aee894)

## License

This project is for educational purposes.


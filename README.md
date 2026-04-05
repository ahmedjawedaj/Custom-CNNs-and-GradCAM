# AI-600: Deep Learning – Assignment 3

This repository contains the implementation and analysis for **Assignment 3 of AI-600 (Deep Learning)**. It focuses on custom Convolutional Neural Networks (CNNs), the dangers of Shortcut Learning, and Transfer Learning interpretability using GradCAM.

## Repository Contents

*   `Assignment_3.ipynb`: The primary executable Jupyter Notebook containing all model architectures, training loops, validation mapping, and GradCAM visualizations.
*   `cmnist/`: The custom Colored-MNIST dataset tensors (`.pt` files) used to demonstrate and evaluate Shortcut Learning dependencies.

## Key Implementation Details

1.  **Custom CNN constraints:** A strictly bounded Convolutional Neural Network designed to operate under `50,000` parameters.
2.  **Shortcut Learning (C-MNIST):** Evaluating how gradient optimizers default to trivial environmental features (RGB background colors) structurally over complex pattern recognition (digit shape paths) and the accuracy degradation on unbiased sets.
3.  **Transfer Learning (ResNet-18):** Utilizing frozen ImageNet representations and tuning isolated dense heads against the `STL-10` dataset to prevent structural overfitting.
4.  **Interpretability (GradCAM):** Mapping downstream classification gradients dynamically backwards to final-layer convolution hooks to natively highlight model visual attention over spatial structures.

## Dependencies

To run the notebook, ensure your environment has the following installed:
```bash
pip install torch torchvision matplotlib seaborn scikit-learn grad-cam
```

*(Standard datasets like MNIST and STL-10 will be downloaded automatically via `torchvision.datasets` upon execution).*

# Machine Learning Assignment – Deep Neural Networks and Regularization

**Author:** August Johansen  
**Course:** Machine Learning Assignment 3  
**Framework:** TensorFlow / Keras  
**Random Seed:** 42 (for full reproducibility)

---

## Project Structure

```
assignment-3/
│
├── notebooks/
│ ├── Ex1_MNIST_DNN.ipynb
│ ├── Ex2_CIFAR10_DNN.ipynb
│ ├── Ex3_MNIST_AlphaDropout_MC.ipynb
│ ├── Ex4_CIFAR10_Transfer_MobileNetV2.ipynb
│ ├── Ex5_SVHN_DeepCNN.ipynb
│ └── Ex6_SVHN_CNN_SGD_MC.ipynb
│
├── utils/
│ ├── seed.py
│ ├── plots.py
│ └── mc_dropout.py
│
├── outputs/
│ ├── ex1/
│ ├── ex2/
│ ├── ex3/
│ ├── ex4/
│ ├── ex5/
│ └── ex6/
│
└── README.md
```


---

## Overview

This project contains six experiments covering **deep neural networks**, **regularization**, and **transfer learning**.  
All experiments were performed using **TensorFlow 2**, with random seeds fixed at 42 for deterministic reproducibility.

Each notebook includes:
- Data loading and preprocessing  
- Model architecture (per specification)  
- Training and validation (with EarlyStopping when required)  
- Loss plots saved under `/outputs/ex#/loss.png`  
- Final test accuracy reported in Markdown at the end  

---

## Exercises Summary

| Exercise | Dataset | Model Type | Key Features | Test Accuracy |
|-----------|----------|-------------|---------------|----------------|
| **Ex1** | MNIST | DNN | 3×64 ELU layers, He normal, Nadam | **89.50 %** |
| **Ex2** | CIFAR-10 | DNN | 4×256 ELU layers, He normal, Nadam | **36.20 %** |
| **Ex3** | MNIST | DNN + AlphaDropout | SELU + LeCun normal + MC Dropout | **88.00 % / 85.00 % (MC)** |
| **Ex4** | CIFAR-10 | Transfer Learning | MobileNetV2 (frozen base) + Dense(128, ReLU) | **70.60 %** |
| **Ex5** | SVHN | Deep CNN | 4 Conv2D + Dense(256, ReLU), Dropout(0.3) | **75.00 %** |
| **Ex6** | SVHN | CNN + MC Dropout | SGD + Dropout(0.25) + Uncertainty | **63.40 % / 64.00 % (MC)** |

---

## How to Run

### 1. Install Dependencies
Make sure Python 3.10+ and the following packages are installed:
```bash
pip install tensorflow tensorflow-datasets matplotlib numpy scipy jupyter
```

### 2. Launch Jupyter
```bash
jupyter notebook
```

### 3. Open and run any exercise notebook

Each notebook runs independently and saves outputs to the corresponding folder:
```
outputs/ex#/loss.png
outputs/ex#/model.keras
```

### Utility Scripts

utils/seed.py
Sets random seeds for NumPy, TensorFlow, and Python for reproducibility:
```
set_all_seeds(42)
```

utils/plots.py
Plots training/validation loss and saves it to the corresponding outputs/ex# folder.

utils/mc_dropout.py
Performs Monte Carlo Dropout inference by keeping dropout active (training=True) and averaging predictions across multiple stochastic passes.
Returns both mean probabilities and per-sample predictive variance for uncertainty estimation.

### Deliverables

Each notebook ends with:
- Markdown summary section reporting test accuracy and key observations.
- Saved plot of training/validation loss under /outputs/ex#.
- Saved model (model.keras) for reproducibility.

All random seeds are fixed at 42, and all subset sizes follow assignment requirements.

### Summary

This project demonstrates:
- Controlled training of deep neural networks on limited subsets.
- Effects of ELU vs. SELU activation and AlphaDropout regularization.
- Monte Carlo Dropout for uncertainty estimation.
- Transfer learning benefits using MobileNetV2 pretrained on ImageNet.
- Comparative performance of Adam vs. SGD optimizers on image datasets.
# Boston House Prices Prediction - Deep Learning Regression

This repository contains a Deep Learning regression project built with **TensorFlow** and **Keras** to predict house prices using the classic Boston Housing dataset. The project demonstrates advanced model optimization techniques, including network architecture tuning and overfitting mitigation.

## 🚀 Project Overview
Unlike binary classification tasks, this project focuses on **Regression**, where the neural network predicts a continuous numerical value (the median house value). The dataset features 13 distinct socio-economic and structural attributes of houses in Boston across 506 neighborhoods.

## 🛠️ Key Engineering Concepts Applied
* **Feature Scaling:** Handled significant scale discrepancies between features (e.g., crime rate vs. property tax) using `StandardScaler` to ensure stable gradient updates.
* **Architecture Optimization:** Scaled down the network topology into a compact pyramid structure (`24 -> 12 -> 6 -> 1`) to fit the relatively small sample size (404 training samples) and prevent memorize-based overfitting.
* **Early Stopping Callback:** Implemented automated training termination (`EarlyStopping`) monitored via validation loss with `restore_best_weights=True` to harvest the absolute peak performance weights.
* **Loss vs. Metric Discrepancy:** Configured **MSE (Mean Squared Error)** as the internal loss function to penalize extreme outliers heavily during backpropagation, while evaluating progress via **MAE (Mean Absolute Error)** for direct real-world interpretation.

---

## 📊 Model Architecture & Training

```python
model = Sequential([
    Dense(units=24, activation="relu", input_shape=(13,)),
    Dense(units=12, activation="relu"),
    Dense(units=6, activation="relu"),
    Dense(units=1) # Linear output layer for regression
])

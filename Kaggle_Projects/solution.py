import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from tensorflow.keras.callbacks import EarlyStopping

# Kaggle-ın ev qiymətləri datasının mini versiyasını birbaşa URL-dən çəkirik:
url = "https://raw.githubusercontent.com/selva86/datasets/master/BostonHousing.csv"
df = pd.read_csv(url)
print(df.head(3))
print(df.info())
print(df.describe())

X = df.drop(columns=["medv"]).values
y = df["medv"].values

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

scale = StandardScaler()

X_train = scale.fit_transform(X_train)
X_test = scale.transform(X_test)

print(X_train.shape)
print(X_test.shape)

model = Sequential(
    [
        Dense(units=24, activation="relu", input_shape=(13,)),
        Dense(units=12, activation="relu"),
        Dense(units=6, activation="relu"),
        Dense(units=1),
    ]
)

model.compile(optimizer="adam", loss="mse", metrics=["mae"])
model.fit(X_train, y_train, epochs=25, batch_size=10)
loss, mae = model.evaluate(X_test, y_test)
print(loss, mae)


plt.plot(history.history["mae"], label="Train MAE")
plt.plot(history.history["val_mae"], label="Test (Validation) MAE")
plt.xlabel("Epochs")
plt.ylabel("Error (MAE)")
plt.legend()
plt.show()

early_stop = EarlyStopping(monitor="val_loss", patience=15, restore_best_weights=True)

history = model.fit(
    X_train,
    y_train,
    epochs=200,  
    batch_size=10,
    validation_data=(X_test, y_test),
    callbacks=[early_stop]
)

plt.plot(history.history["mae"], label="Train MAE")
plt.plot(history.history["val_mae"], label="Test (Validation) MAE")
plt.xlabel("Epochs")
plt.ylabel("Error (MAE)")
plt.legend()
plt.show()

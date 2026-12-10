# PYTHON 3.11
import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.ensemble import RandomForestClassifier

from xgboost import XGBClassifier

# Imports for CNN
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Conv1D, Flatten, MaxPooling1D, Dropout
from tensorflow.keras.utils import to_categorical

# ---------------------------------------------------------
# 1. Load Dataset & Preprocess
# ---------------------------------------------------------
df = pd.read_csv("dataset.csv")
print("Dataset Head:\n", df.head())

# Input and Output
X = df.drop("LABEL", axis=1)
y = df["LABEL"]

# Label Encoding
label_encoder = LabelEncoder()
y = label_encoder.fit_transform(y)
num_classes = len(label_encoder.classes_)

# Save encoder
joblib.dump(label_encoder, "label_encoder.pkl")

# Feature Scaling
scaler = StandardScaler()
X = scaler.fit_transform(X)
joblib.dump(scaler, "scaler.pkl")

# Train Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nTraining Samples :", len(X_train))
print("Testing Samples :", len(X_test))

# ---------------------------------------------------------
# 2. Random Forest Model
# ---------------------------------------------------------
print("\n" + "="*40)
print("Training Random Forest...")
print("="*40)

rf = RandomForestClassifier(n_estimators=300, max_depth=15, random_state=42)
rf.fit(X_train, y_train)

rf_pred = rf.predict(X_test)
rf_acc = accuracy_score(y_test, rf_pred)

print("Random Forest Accuracy :", rf_acc)
print("\nRandom Forest Classification Report (Precision, Recall, F1-Score):")
print(classification_report(y_test, rf_pred, target_names=label_encoder.classes_))
joblib.dump(rf, "RandomForest_Model.pkl")

# ---------------------------------------------------------
# 3. XGBoost Model
# ---------------------------------------------------------
print("\n" + "="*40)
print("Training XGBoost...")
print("="*40)

xgb = XGBClassifier(
    n_estimators=300,
    learning_rate=0.05,
    max_depth=8,
    objective="multi:softmax",
    num_class=num_classes,
    random_state=42
)
xgb.fit(X_train, y_train)

xgb_pred = xgb.predict(X_test)
xgb_acc = accuracy_score(y_test, xgb_pred)

print("XGBoost Accuracy :", xgb_acc)
print("\nXGBoost Classification Report (Precision, Recall, F1-Score):")
print(classification_report(y_test, xgb_pred, target_names=label_encoder.classes_))
joblib.dump(xgb, "XGBoost_Model.pkl")

# ---------------------------------------------------------
# 4. CNN Model
# ---------------------------------------------------------
print("\n" + "="*40)
print("Training CNN...")
print("="*40)

# Reshape data for 1D CNN (Samples, Features, Channels)
X_train_cnn = X_train.reshape((X_train.shape[0], X_train.shape[1], 1))
X_test_cnn = X_test.reshape((X_test.shape[0], X_test.shape[1], 1))

# Convert labels to categorical (one-hot encoding) for Neural Network
y_train_cnn = to_categorical(y_train, num_classes=num_classes)
y_test_cnn = to_categorical(y_test, num_classes=num_classes)

# Define CNN Architecture
cnn_model = Sequential()
# Note: If you have very few features (<3), remove MaxPooling1D or reduce kernel_size to 1
cnn_model.add(Conv1D(filters=64, kernel_size=2, activation='relu', input_shape=(X_train_cnn.shape[1], 1)))
cnn_model.add(MaxPooling1D(pool_size=2) if X_train_cnn.shape[1] > 2 else Dropout(0.2))
cnn_model.add(Flatten())
cnn_model.add(Dense(64, activation='relu'))
cnn_model.add(Dropout(0.3))
cnn_model.add(Dense(num_classes, activation='softmax'))

cnn_model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

# Train CNN
cnn_model.fit(X_train_cnn, y_train_cnn, epochs=20, batch_size=32, validation_data=(X_test_cnn, y_test_cnn), verbose=1)

# Predict CNN
cnn_pred_probs = cnn_model.predict(X_test_cnn)
cnn_pred = np.argmax(cnn_pred_probs, axis=1)
cnn_acc = accuracy_score(y_test, cnn_pred)

print("\nCNN Accuracy :", cnn_acc)
print("\nCNN Classification Report (Precision, Recall, F1-Score):")
print(classification_report(y_test, cnn_pred, target_names=label_encoder.classes_))
cnn_model.save("CNN_Model.keras")

# ---------------------------------------------------------
# 5. Visualizations: Confusion Matrices
# ---------------------------------------------------------
def plot_confusion_matrix(y_true, y_pred, title, filename, cmap):
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(8,6))
    sns.heatmap(cm, annot=True, fmt="d", cmap=cmap,
                xticklabels=label_encoder.classes_,
                yticklabels=label_encoder.classes_)
    plt.title(title)
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    plt.savefig(filename)
    plt.show()

# Plot all three confusion matrices
plot_confusion_matrix(y_test, rf_pred, "Random Forest Confusion Matrix", "RF_ConfusionMatrix.png", "Blues")
plot_confusion_matrix(y_test, xgb_pred, "XGBoost Confusion Matrix", "XGB_ConfusionMatrix.png", "Greens")
plot_confusion_matrix(y_test, cnn_pred, "CNN Confusion Matrix", "CNN_ConfusionMatrix.png", "Purples")

# ---------------------------------------------------------
# 6. Accuracy Comparison Graph
# ---------------------------------------------------------
plt.figure(figsize=(8,6))

algorithms = ["Random Forest", "XGBoost", "CNN"]
accuracy = [rf_acc*100, xgb_acc*100, cnn_acc*100]

# Define colors for each bar
colors = ['#1f77b4', '#2ca02c', '#9467bd']
bars = plt.bar(algorithms, accuracy, color=colors)

plt.ylabel("Accuracy (%)")
plt.title("Algorithm Comparison (RF vs XGBoost vs CNN)")
plt.ylim(0, 100) # Optional: Sets Y axis from 0 to 100 for better perspective

# Add percentage text on top of bars
for bar in bars:
    h = bar.get_height()
    plt.text(
        bar.get_x() + bar.get_width()/2,
        h + 1, # Slightly above the bar
        f"{h:.2f}%",
        ha="center",
        fontsize=11,
        fontweight='bold'
    )

plt.tight_layout()
plt.savefig("Accuracy_Comparison.png")
plt.show()

print("\nTraining and Evaluation Completed Successfully.")
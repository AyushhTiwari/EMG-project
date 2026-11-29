import numpy as np
import pandas as pd
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score

# ==========================
# Feature Extraction
# ==========================

def MAV(signal):
    return np.mean(np.abs(signal))

def RMS(signal):
    return np.sqrt(np.mean(signal**2))

def WL(signal):
    return np.sum(np.abs(np.diff(signal)))

def ZC(signal):
    count = 0
    for i in range(len(signal)-1):
        if signal[i]*signal[i+1] < 0:
            count += 1
    return count


def extract_features(window):
    features = []

    for ch in range(8):   # 8 channels
        sig = window[:, ch]

        features.append(MAV(sig))
        features.append(RMS(sig))
        features.append(WL(sig))
        features.append(ZC(sig))

    return np.array(features)   # 32 features


# ==========================
# Create Dataset
# ==========================

def create_dataset(class_windows):

    X = []
    y = []

    for label, windows in class_windows.items():

        for window in windows:

            feats = extract_features(window)
            X.append(feats)
            y.append(label)

    return np.array(X), np.array(y)


# ==========================
# Example Dataset Structure
# ==========================

# class_windows dictionary
# Each class has many 128x8 windows

class_windows = {
    1: [np.random.randn(128,8) for _ in range(20)],
    2: [np.random.randn(128,8) for _ in range(20)],
    3: [np.random.randn(128,8) for _ in range(20)],
    4: [np.random.randn(128,8) for _ in range(20)],
    5: [np.random.randn(128,8) for _ in range(20)],
    6: [np.random.randn(128,8) for _ in range(20)],
}


# ==========================
# Prepare Dataset
# ==========================

X, y = create_dataset(class_windows)

# normalize features
scaler = StandardScaler()
X = scaler.fit_transform(X)

# train test split
X_train, X_test, y_train, y_test = train_test_split(X,y,test_size=0.2)

# ==========================
# Train Classifier
# ==========================

model = SVC(kernel='linear')

model.fit(X_train,y_train)

# ==========================
# Test Accuracy
# ==========================

y_pred = model.predict(X_test)

print("Accuracy:",accuracy_score(y_test,y_pred))


# ==========================
# Predict New Input
# ==========================

def predict_gesture(input_window):

    features = extract_features(input_window)
    features = scaler.transform([features])

    prediction = model.predict(features)

    return prediction[0]


# ==========================
# Example Prediction
# ==========================

new_sample = np.random.randn(128,8)

predicted_class = predict_gesture(new_sample)

print("Predicted Gesture Class:",predicted_class)
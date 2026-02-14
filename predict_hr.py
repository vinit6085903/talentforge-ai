import pandas as pd
import tensorflow as tf
from sklearn.preprocessing import StandardScaler, LabelEncoder
import joblib

print(" HR Leave Prediction System\n")

# =========================
# Load trained model
# =========================
model = tf.keras.models.load_model("deep_hr_model.h5")
print(" Model loaded successfully")

# =========================
# IMPORTANT
# same encoder & scaler use karo
# =========================

# dataset load to fit scaler again (simple way)
data = pd.read_csv("leave_big_dataset.csv")

le = LabelEncoder()
data['performance'] = le.fit_transform(data['performance'])

X = data.drop("approved", axis=1)

scaler = StandardScaler()
scaler.fit(X)

# =========================
# User input
# =========================
attendance = int(input("Attendance %: "))
leaves_taken = int(input("Leaves taken: "))
performance = input("Performance (low/average/good/excellent): ")
emergency = int(input("Emergency (1/0): "))
prev_rej = int(input("Previous rejections: "))
leave_days = int(input("Leave days: "))

# encode performance
performance = le.transform([performance])[0]

# dataframe
input_data = pd.DataFrame([[attendance, leaves_taken, performance, emergency, prev_rej, leave_days]],
columns=["attendance","leaves_taken","performance","emergency","previous_rejections","leave_days"])

input_scaled = scaler.transform(input_data)
pred = model.predict(input_scaled)

if pred[0][0] > 0.5:
    print("\n AI Decision: Leave Approved")
else:
    print("\n AI Decision: Leave Rejected")

import pandas as pd
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import classification_report, confusion_matrix
print(" Deep Learning HR AI Model\n")
data = pd.read_csv("leave_big_dataset.csv")
print("Total records:", len(data))
le = LabelEncoder()
data['performance'] = le.fit_transform(data['performance'])
X = data.drop("approved", axis=1)
y = data["approved"]
scaler = StandardScaler()
X = scaler.fit_transform(X)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)
model = tf.keras.Sequential([
    tf.keras.layers.Dense(64, activation='relu', input_shape=(X_train.shape[1],)),
    tf.keras.layers.Dense(32, activation='relu'),
    tf.keras.layers.Dense(16, activation='relu'),
    tf.keras.layers.Dense(1, activation='sigmoid')
])

model.compile(
    optimizer='adam',
    loss='binary_crossentropy',
    metrics=['accuracy']
)
print("\nTraining deep learning model...")
history = model.fit(X_train, y_train, epochs=10, batch_size=64, validation_split=0.2)
train_loss, train_acc = model.evaluate(X_train, y_train, verbose=0)
test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
print("\n🔥 Train Accuracy:", train_acc*100)
print("🔥 Test Accuracy:", test_acc*100)
if train_acc > test_acc + 0.05:
    print("\n⚠ Model is OVERFITTING")
elif test_acc > train_acc:
    print("\n⚠ Model is UNDERFITTING")
else:
    print("\n✅ Model is GOOD FIT (balanced)")
y_pred_prob = model.predict(X_test)
y_pred = (y_pred_prob > 0.5).astype("int32")
print("\n📊 Classification Report:")
print(classification_report(y_test, y_pred))

print("📊 Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))


model.save("deep_hr_model.h5")
print("\nDeep learning model saved")
import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
import joblib
print("========== AI HR LEAVE ANALYSIS ==========\n")
data = pd.read_csv("leave_dataset.csv")
print(" Dataset first 5 rows:")
print(data.head())
print("\n Dataset info:")
print(data.info())
print("\n Missing values:")
print(data.isnull().sum())
print("\n Statistical summary:")
print(data.describe())
le = LabelEncoder()
data['performance'] = le.fit_transform(data['performance'])
print("\n Performance value counts:")
print(data['performance'].value_counts())
X = data.drop("approved", axis=1)
y = data["approved"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print("\n Training RandomForest model...")
model = RandomForestClassifier(n_estimators=200, max_depth=5)
model.fit(X_train, y_train)
train_acc = model.score(X_train, y_train)
test_acc = model.score(X_test, y_test)
print("\n Train accuracy:", train_acc*100)
print(" Test accuracy:", test_acc*100)

scores = cross_val_score(model, X, y, cv=5)
print(" Cross validation accuracy:", scores.mean()*100)
print("\n Feature importance:")
importance = model.feature_importances_
for i,v in enumerate(importance):
    print(f"{X.columns[i]} : {v:.3f}")
joblib.dump(model, "leave_model.pkl")
joblib.dump(le, "label_encoder.pkl")
print("\n Model saved successfully")
print("\n========== AI Leave Prediction ==========")
attendance = int(input("Enter attendance %: "))
leaves_taken = int(input("Leaves already taken: "))
performance = input("Performance (low/average/good/excellent): ")
emergency = int(input("Emergency (1 yes /0 no): "))
prev_rej = int(input("Previous rejections: "))
leave_days = int(input("Leave days: "))
performance = le.transform([performance])[0]
input_data = pd.DataFrame([[attendance, leaves_taken, performance, emergency, prev_rej, leave_days]],
columns=["attendance","leaves_taken","performance","emergency","previous_rejections","leave_days"])
prediction = model.predict(input_data)
print("\n========== RESULT ==========")
if prediction[0] == 1:
    print("AI Decision: Leave Approved")
else:
    print(" AI Decision: Leave Rejected")
from fastapi import FastAPI
import pandas as pd
import tensorflow as tf
from sklearn.preprocessing import LabelEncoder, StandardScaler
from fastapi.middleware.cors import CORSMiddleware
import time

app = FastAPI(title="SmartHR AI API")

# -------------------- MIDDLEWARE --------------------

# CORS middleware (frontend connect karne ke liye)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],   # sab allow (production me specific domain)
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# request timing middleware
@app.middleware("http")
async def add_process_time_header(request, call_next):
    start_time = time.time()
    response = await call_next(request)
    process_time = time.time() - start_time
    response.headers["X-Process-Time"] = str(process_time)
    print(f"Request processed in {process_time:.4f} sec")
    return response

# -------------------- MODEL LOAD --------------------

print(" Loading HR AI model...")
model = tf.keras.models.load_model("deep_hr_model.h5")

data = pd.read_csv("leave_big_dataset.csv")

# encode performance
le = LabelEncoder()
data['performance'] = le.fit_transform(data['performance'])
X = data.drop("approved", axis=1)

scaler = StandardScaler()
scaler.fit(X)

print(" Model loaded successfully")

# -------------------- ROUTES --------------------

@app.get("/")
def home():
    return {"message": "SmartHR AI Leave Prediction API running"}

@app.post("/predict")
def predict_leave(
    attendance: int,
    leaves_taken: int,
    performance: str,
    emergency: int,
    previous_rejections: int,
    leave_days: int
):

    performance = performance.strip().lower()
    perf = le.transform([performance])[0]

    input_data = pd.DataFrame([[attendance, leaves_taken, perf, emergency, previous_rejections, leave_days]],
    columns=["attendance","leaves_taken","performance","emergency","previous_rejections","leave_days"])

    input_scaled = scaler.transform(input_data)

    pred = model.predict(input_scaled)

    if pred[0][0] > 0.5:
        decision = "Approved"
    else:
        decision = "Rejected"

    return {
        "prediction": decision,
        "confidence": float(pred[0][0])
    }

# PYTHON 3.11
import warnings
warnings.filterwarnings("ignore")

import os
import sqlite3
import joblib
import time
import numpy as np
import requests
import smtplib
from email.message import EmailMessage

from flask import (
    Flask, render_template, request, redirect, url_for, 
    session, flash, jsonify
)
from datetime import timedelta
import tensorflow as tf

# FLASK APP
app = Flask(__name__)
app.secret_key = "neurohelp_secret_key"
app.config["PERMANENT_SESSION_LIFETIME"] = timedelta(days=365)

# DATABASE
DB_NAME = "neuro_data.db"

# EMAIL CONFIGURATION (Update with your credentials)
SENDER_EMAIL = "vaishnavi.kulkarni4604@gmail.com"
# APP_PASSWORD = "ylwo nseq awqc nlt"
APP_PASSWORD = "cxen uufi wnjm sosi"
RECEIVER_EMAIL = "vaishnavi.kulkarni1652@gmail.com"

# LOAD MODELS
rf_model = joblib.load("RandomForest_Model.pkl")
xgb_model = joblib.load("XGBoost_Model.pkl")
cnn_model = tf.keras.models.load_model("CNN_Model.keras")

scaler = joblib.load("scaler.pkl")
label_encoder = joblib.load("label_encoder.pkl")

def init_db():
    conn = sqlite3.connect(DB_NAME)
    cur = conn.cursor()
    cur.execute("""CREATE TABLE IF NOT EXISTS patients(
        id INTEGER PRIMARY KEY AUTOINCREMENT, 
        name TEXT, 
        age INTEGER,
        gender TEXT,
        mobile TEXT,
        email TEXT,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    )""")
    cur.execute("""CREATE TABLE IF NOT EXISTS sensor_data(
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        patient_id INTEGER,
        ax REAL, ay REAL, az REAL,
        gx REAL, gy REAL, gz REAL,
        vibration REAL, emg REAL,
        rf_prediction TEXT,
        xgb_prediction TEXT,
        cnn_prediction TEXT,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        FOREIGN KEY(patient_id) REFERENCES patients(id)
    )""")
    conn.commit()
    conn.close()

init_db()

def send_email_alert(patient_name, sensor_data, prediction_result):
    try:
        msg = EmailMessage()
        
        # Dynamic email body that changes based on what the model predicted
        email_body = f"""EMERGENCY ALERT: Abnormal motor activity detected for patient: {patient_name}. 
Immediate attention may be required.

=========================================
DIAGNOSIS RESULT: {prediction_result.upper()}
=========================================

LATEST SENSOR READINGS:
-----------------------------------------
Accelerometer (X, Y, Z) : {sensor_data['ax']:.2f}, {sensor_data['ay']:.2f}, {sensor_data['az']:.2f}
Gyroscope (X, Y, Z)     : {sensor_data['gx']:.2f}, {sensor_data['gy']:.2f}, {sensor_data['gz']:.2f}
Vibration Level         : {sensor_data['vibration']:.2f}
EMG (Muscle Activity)   : {sensor_data['emg']:.2f}
-----------------------------------------

This is an automated message from the NeuroHelp Tremor Analysis System.
Please check on the patient immediately.
"""
        msg.set_content(email_body)
        
        # Dynamic subject line
        msg['Subject'] = f"🚨 URGENT: {prediction_result.upper()} Detected for {patient_name}"
        msg['From'] = SENDER_EMAIL
        msg['To'] = RECEIVER_EMAIL

        server = smtplib.SMTP('smtp.gmail.com', 587)
        server.starttls()
        server.login(SENDER_EMAIL, APP_PASSWORD)
        server.send_message(msg)
        server.quit()
        print(f"Alert Email Sent for {patient_name} with readings included.")
    except Exception as e:
        print(f"Failed to send email: {e}")


@app.route("/")
def home():
    return render_template("index.html")

@app.route("/about")
def about():
    return render_template("about.html")

@app.route("/patient_details", methods=["GET", "POST"])
def patient_details():
    if request.method == "POST":
        name = request.form["name"]
        age = request.form["age"]
        gender = request.form["gender"]
        mobile = request.form["mobile"]
        email = request.form["email"]
        
        conn = sqlite3.connect(DB_NAME)
        cur = conn.cursor()
        cur.execute("INSERT INTO patients (name, age, gender, mobile, email) VALUES (?, ?, ?, ?, ?)",
                    (name, age, gender, mobile, email))
        patient_id = cur.lastrowid
        conn.commit()
        conn.close()
        
        session["patient_id"] = patient_id
        session["patient_name"] = name
        session["last_email_time"] = 0 
        
        return redirect(url_for("prediction"))
        
    return render_template("patient_form.html")

@app.route("/prediction")
def prediction():
    if "patient_id" not in session:
        return redirect(url_for("patient_details"))
    return render_template("prediction.html", patient_name=session["patient_name"])

@app.route("/live_prediction")
def live_prediction():
    if "patient_id" not in session:
        return jsonify({"status":"error", "message":"Patient details required"})
    
    API_URL = "https://aislyntech.com/Api/10-get.php"
    try:
        cache_buster_url = f"{API_URL}?_t={int(time.time() * 1000)}"
        response = requests.get(cache_buster_url, timeout=5)
        result = response.json()
        
        if result and "data" in result and len(result["data"]) > 0:
            data = result["data"][0]
        else:
            return jsonify({"status": "error", "message": "No data available"})

        ax, ay, az = float(data["ax"]), float(data["ay"]), float(data["az"])
        gx, gy, gz = float(data["gx"]), float(data["gy"]), float(data["gz"])
        vibration, emg = float(data["vibration"]), float(data["emg"])

        features = np.array([[ax, ay, az, gx, gy, gz, vibration, emg]])
        scaled_features = scaler.transform(features)
        cnn_features = scaled_features.reshape((1, scaled_features.shape[1], 1))
        
        rf_pred = label_encoder.inverse_transform([rf_model.predict(scaled_features)[0]])[0]
        xgb_pred = label_encoder.inverse_transform([xgb_model.predict(scaled_features)[0]])[0]
        
        cnn_pred_probs = cnn_model.predict(cnn_features, verbose=0)
        cnn_pred = label_encoder.inverse_transform([np.argmax(cnn_pred_probs, axis=1)[0]])[0]

        # NEW LOGIC: Trigger Email Alert if the result is ANYTHING EXCEPT "Normal"
        if "normal" not in xgb_pred.lower():
            current_time = time.time()
            # 3 minute (180 seconds) cooldown so we don't spam the email inbox
            if current_time - session.get("last_email_time", 0) > 180:
                sensor_dict = {
                    'ax': ax, 'ay': ay, 'az': az,
                    'gx': gx, 'gy': gy, 'gz': gz,
                    'vibration': vibration, 'emg': emg
                }
                send_email_alert(session.get("patient_name"), sensor_dict, xgb_pred)
                session["last_email_time"] = current_time

        # Save to DB - PER REQUEST: ONLY STORE XGBOOST VALUES
        conn = sqlite3.connect(DB_NAME)
        conn.execute("""INSERT INTO sensor_data
                     (patient_id, ax, ay, az, gx, gy, gz, vibration, emg, rf_prediction, xgb_prediction, cnn_prediction) 
                     VALUES(?,?,?,?,?,?,?,?,?,?,?,?)""",
                     (session["patient_id"], ax, ay, az, gx, gy, gz, vibration, emg, "-", xgb_pred, "-"))
        conn.commit()
        conn.close()

        return jsonify({
            "status": "success", 
            "AX": ax, "AY": ay, "AZ": az,
            "GX": gx, "GY": gy, "GZ": gz,
            "VIBE": vibration, "EMG": emg,
            "rf_prediction": rf_pred, 
            "xgb_prediction": xgb_pred,
            "cnn_prediction": cnn_pred
        })
        
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)})

@app.route("/clear_patient_data", methods=["POST"])
def clear_patient_data():
    if "patient_id" in session:
        conn = sqlite3.connect(DB_NAME)
        conn.execute("DELETE FROM sensor_data WHERE patient_id=?", (session["patient_id"],))
        conn.commit()
        conn.close()
    return jsonify({"status": "success"})

@app.route("/admin_login", methods=["GET", "POST"])
def admin_login():
    if request.method == "POST":
        if request.form["username"] == "admin123" and request.form["password"] == "admin123":
            session["is_admin"] = True
            return redirect(url_for("admin_dashboard"))
        else:
            flash("Invalid Admin Credentials", "danger")
    return render_template("admin_login.html")

@app.route("/admin_dashboard")
def admin_dashboard():
    if not session.get("is_admin"): return redirect(url_for("admin_login"))
    conn = sqlite3.connect(DB_NAME)
    conn.row_factory = sqlite3.Row
    patients = conn.execute("SELECT * FROM patients ORDER BY created_at DESC").fetchall()
    conn.close()
    return render_template("admin_dashboard.html", patients=patients)

@app.route("/admin/patient/<int:patient_id>")
def admin_patient_view(patient_id):
    if not session.get("is_admin"): return redirect(url_for("admin_login"))
    conn = sqlite3.connect(DB_NAME)
    conn.row_factory = sqlite3.Row
    patient = conn.execute("SELECT * FROM patients WHERE id=?", (patient_id,)).fetchone()
    history = conn.execute("SELECT * FROM sensor_data WHERE patient_id=? ORDER BY id DESC", (patient_id,)).fetchall()
    conn.close()
    return render_template("admin_patient_view.html", patient=patient, history=history)

@app.route("/admin_logout")
def admin_logout():
    session.pop("is_admin", None)
    return redirect(url_for("home"))

if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)
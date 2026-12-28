# ============================================================
# 3_prediction_service.py
# ============================================================

import json
from collections import deque
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
import paho.mqtt.client as mqtt
from pymongo import MongoClient
import os
from dotenv import load_dotenv
from datetime import datetime, timezone

# ── Configuration ─────────────────────────────────────────────
BROKER_HOST    = 'localhost'
BROKER_PORT    = 1883
MODEL_PATH     = 'hf_rf_model.pkl'
FEATURES_PATH  = 'feature_cols.pkl'
load_dotenv()

MONGO_URI = os.environ.get('MONGO_URI')
if not MONGO_URI:
    raise RuntimeError('MONGO_URI not set. Copy .env.example to .env and fill in your credentials.')
DB_NAME        = 'hf_monitoring'
RISK_THRESHOLD = 0.40

# ── Load model ────────────────────────────────────────────────
print('Loading model ...')
model        = joblib.load(MODEL_PATH)
feature_cols = joblib.load(FEATURES_PATH)
print(f'Model ready. Expecting {len(feature_cols)} features.')

# ── MongoDB ───────────────────────────────────────────────────
print('Connecting to MongoDB Atlas ...')
mongo_client = MongoClient(MONGO_URI)
db           = mongo_client[DB_NAME]
pred_col     = db['predictions']
vitals_col   = db['vitals']       # <-- NEW: replaces Node-RED Store Vitals
alerts_col   = db['alerts']       # <-- NEW: replaces Node-RED Store Alerts
print('MongoDB ready.')

# ── Rolling feature engine ────────────────────────────────────
WINDOW = 7

ROLLING_MAP = {
    'heart_rate_bpm':       ('hr_7d_mean_bpm',   'hr_7d_change_bpm'),
    'systolic_bp_mmhg':     ('sbp_7d_mean_mmhg', 'sbp_7d_change_mmhg'),
    'spo2_pct':             ('spo2_7d_mean_pct',  'spo2_7d_change_pct'),
    'respiratory_rate_bpm': ('rr_7d_mean_bpm',   'rr_7d_change_bpm'),
    'weight_kg':            ('weight_7d_mean_kg', 'weight_7d_change_kg'),
}

patient_buffers: dict = {}


def compute_rolling(buf: list) -> dict:
    out = {}
    for vital, (mean_col, change_col) in ROLLING_MAP.items():
        vals = [d[vital] for d in buf if d.get(vital) is not None]
        if len(vals) == 0:
            out[mean_col]   = np.nan
            out[change_col] = np.nan
        else:
            out[mean_col]   = round(sum(vals) / len(vals), 4)
            out[change_col] = round(vals[-1] - vals[0], 4)
    return out


# ── Prediction ────────────────────────────────────────────────
def make_prediction(payload: dict) -> dict:
    row  = {col: payload.get(col, np.nan) for col in feature_cols}
    X    = pd.DataFrame([row])
    prob = float(model.predict_proba(X)[0, 1])
    pred = int(prob >= RISK_THRESHOLD)
    return {
        'patient_id':     payload.get('patient_id'),
        'day_index':      payload.get('day_index'),
        'record_date':    payload.get('record_date'),
        'probability':    round(prob, 4),
        'predicted_risk': pred,
        'risk_label':     'ELEVATED' if pred == 1 else 'LOW',
        'threshold_used': RISK_THRESHOLD,
        'predicted_at':   datetime.now(timezone.utc).isoformat().replace('+00:00', 'Z'),
        'features_used':  {k: row.get(k) for k in feature_cols},   # NEW — for auditability
    }


# ── MQTT callbacks ────────────────────────────────────────────
def on_message(client, userdata, msg):
    try:
        payload = json.loads(msg.payload.decode('utf-8'))
    except (json.JSONDecodeError, UnicodeDecodeError) as e:
        print(f'[WARN] JSON decode error: {e}')
        return

    patient_id = payload.get('patient_id') or msg.topic.split('/')[1]
    day        = payload.get('day_index', '?')

    # ── Save raw vitals to MongoDB (replaces Node-RED Store Vitals) ──
    
    try:
        clean_payload = payload.copy()
        clean_payload.pop('_id', None)   # remove stale _id if present
        vitals_col.insert_one(clean_payload)
    except Exception as e:
        print(f'[WARN] Vitals MongoDB insert failed: {e}')

    # ── Buffer and compute rolling features ──────────────────
    if patient_id not in patient_buffers:
        patient_buffers[patient_id] = deque(maxlen=WINDOW)
    patient_buffers[patient_id].append(payload)
    rolling = compute_rolling(list(patient_buffers[patient_id]))
    payload.update(rolling)

    buf_size = len(patient_buffers[patient_id])
    feature_maturity = 'full' if buf_size >= WINDOW else 'partial'
    try:
        result    = make_prediction(payload)
        result['buffer_size'] = buf_size
        result['feature_maturity'] = 'full' if buf_size >= WINDOW else 'partial'
        out_topic = f'patient/{patient_id}/prediction'
        client.publish(out_topic, json.dumps(result), qos=1)

        # Save prediction
        try:
            pred_col.insert_one(result.copy())
        except Exception as e:
            print(f'[WARN] Prediction MongoDB insert failed: {e}')

        # ── Check thresholds and save alerts (replaces Node-RED Store Alerts) ──
        alerts = check_thresholds(payload, patient_id)
        if alerts:
            alert_doc = {
                'patient_id': patient_id,
                'timestamp':  datetime.now(timezone.utc).isoformat().replace('+00:00', 'Z'),
                'day_index':  day,
                'alerts':     alerts
            }
            try:
                alert_doc.pop('_id', None)
                alerts_col.insert_one(alert_doc)
            except Exception as e:
                print(f'[WARN] Alerts MongoDB insert failed: {e}')

        print(
            f"Day {str(day):>4} | {patient_id:<12} | "
            f"P={result['probability']:.3f} | "
            f"Pred={'RISK' if result['predicted_risk'] else 'safe':>4} | "
            f"buf={buf_size}/{WINDOW}"
        )

    except Exception as e:
        print(f'[ERROR] Prediction failed (day {day}): {e}')


def check_thresholds(v: dict, pid: str) -> list:
    """Mirror of the Node-RED threshold logic, run in Python."""
    alerts = []

    def chk(val, label, low, high, low_type, high_type):
        if val is None or (isinstance(val, float) and np.isnan(val)):
            return
        n = float(val)
        if high is not None and n > high:
            alerts.append({'type': high_type, 'vital': label, 'value': n,
                           'threshold': high, 'direction': 'above',
                           'severity': 'CRITICAL' if n > high * 1.15 else 'WARNING'})
        if low is not None and n < low:
            alerts.append({'type': low_type, 'vital': label, 'value': n,
                           'threshold': low, 'direction': 'below',
                           'severity': 'CRITICAL' if n < low * 0.85 else 'WARNING'})

    chk(v.get('heart_rate_bpm'),       'heart_rate_bpm',       50,  100, 'BRADYCARDIA', 'TACHYCARDIA')
    chk(v.get('spo2_pct'),             'spo2_pct',             95,  None,'LOW_SPO2',    None)
    chk(v.get('systolic_bp_mmhg'),     'systolic_bp_mmhg',     90,  160, 'LOW_SBP',     'HIGH_SBP')
    chk(v.get('diastolic_bp_mmhg'),    'diastolic_bp_mmhg',    60,  100, 'LOW_DBP',     'HIGH_DBP')
    chk(v.get('respiratory_rate_bpm'), 'respiratory_rate_bpm', 10,  24,  'LOW_RR',      'HIGH_RR')
    chk(v.get('body_temperature_c'),   'body_temperature_c',   36,  38.5,'HYPOTHERMIA', 'FEVER')

    wc = v.get('weight_7d_change_kg')
    if wc is not None and not np.isnan(float(wc)) and float(wc) > 2.0:
        alerts.append({'type': 'RAPID_WEIGHT_GAIN', 'vital': 'weight_kg (7d change)',
                       'value': round(float(wc), 2), 'threshold': 2.0,
                       'severity': 'CRITICAL' if float(wc) > 3.5 else 'WARNING'})

    edema = v.get('peripheral_edema_score_0_3')
    if edema is not None and float(edema) >= 2:
        alerts.append({'type': 'HIGH_EDEMA', 'vital': 'peripheral_edema_score_0_3',
                       'value': float(edema), 'threshold': 2,
                       'severity': 'CRITICAL' if float(edema) >= 3 else 'WARNING'})
    return alerts


def on_connect(client, userdata, flags, rc):
    if rc == 0:
        print('Connected to MQTT broker.')
        client.subscribe('patient/+/vitals', qos=1)
        print('Subscribed: patient/+/vitals')
    else:
        print(f'Connection failed: rc={rc}')


# ── Main ──────────────────────────────────────────────────────
mqtt_client = mqtt.Client(client_id='hf-prediction-service')
mqtt_client.on_connect = on_connect
mqtt_client.on_message = on_message

print(f'Connecting to {BROKER_HOST}:{BROKER_PORT} ...')
mqtt_client.connect(BROKER_HOST, BROKER_PORT, keepalive=60)

print('\nPrediction service running. Press Ctrl+C to stop.')
print(f'\n{"Day":>4} | {"Patient":<12} | P(risk) | Predicted | Buffer')
print('─' * 55)

try:
    mqtt_client.loop_forever()
except KeyboardInterrupt:
    print('\n\nStopped by user.')
finally:
    mqtt_client.disconnect()
    mongo_client.close()
    print('Connections closed.')
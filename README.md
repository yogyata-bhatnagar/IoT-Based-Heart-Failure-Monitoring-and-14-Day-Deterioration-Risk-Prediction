# IoT-Based Heart Failure Monitoring and 14-Day Deterioration Risk Prediction

## Overview

Heart failure patients usually see a doctor only occasionally, so warning signs between visits — a rising heart rate, falling oxygen level, rapid weight gain, swelling — can go unnoticed. This project simulates daily vital-sign monitoring over MQTT, applies rule-based alerts for abnormal readings, and uses a machine learning model to predict whether a patient is at increased risk of clinical deterioration within the next 14 days.

**This is a learning/demonstration system using a synthetic dataset and a software simulator — not a medical device, and not a replacement for a doctor.**

## Architecture

```
1_train_model.py  →  trains & saves the ML model (run once)
        ↓
2_simulator.py  →  publishes daily vitals over MQTT (patient/<id>/vitals)
        ↓
MQTT Broker (Aedes, inside Node-RED, localhost:1883)
        ↓                           ↓
Node-RED flow               3_prediction_service.py
(alerts + dashboard +       (ML prediction + MongoDB storage
 MongoDB storage)            for vitals/predictions/alerts)
        ↓
MongoDB Atlas (hf_monitoring: vitals, alerts, predictions)
        ↓
4_offline_analysis.py  →  statistics & plots
```

MQTT topics:
- `patient/+/vitals` — daily readings from the simulator
- `patient/<id>/alerts` — alerts raised by Node-RED
- `patient/<id>/prediction` — risk predictions from the Python service

## Machine Learning

- **Dataset:** 150 days of synthetic readings per patient, labeled `hf_deterioration_within_14d`.
- **Models:** Random Forest (300 trees, max depth 10) and Logistic Regression (C=1.0) as a baseline comparison, both with median imputation and balanced class weights.
- **Split:** Patient-level 80/20 split (not row-level) to avoid leaking a patient's data across train/test.
- **Deployed model:** Random Forest, flagging a patient as at-risk when predicted probability ≥ 0.40 (lowered from 0.50 to reduce missed at-risk cases; tunable).

## Rule-based alerts

| Vital | Normal range | Alert types |
|---|---|---|
| Heart rate | 50–100 bpm | Bradycardia, Tachycardia |
| SpO₂ | ≥95% | Low SpO₂ |
| Systolic BP | 90–160 mmHg | Low SBP, High SBP |
| Diastolic BP | 60–100 mmHg | Low DBP, High DBP |
| Respiratory rate | 10–24 breaths/min | Low RR, High RR |
| Temperature | 36–38.5°C | Hypothermia, Fever |
| Weight change (7d) | ≤2 kg | Rapid weight gain (CRITICAL >3.5 kg) |
| Peripheral edema score | <2 (0–3 scale) | High edema (CRITICAL at 3) |

An alert is CRITICAL when the value is more than 15% beyond the threshold, otherwise WARNING.

## Project structure

```
iot_project/
├── 1_train_model.py              # Trains RF + LR models, saves .pkl files
├── 2_simulator.py                # Publishes a patient's daily vitals via MQTT
├── 3_prediction_service.py       # Subscribes to vitals, runs ML prediction, stores to MongoDB
├── 4_offline_analysis.py         # Generates summary plots from the CSV/MongoDB
├── test_mongo.py                 # Quick MongoDB connectivity check
├── heart_failure_longitudinal_synthetic_150d.csv
├── hf_rf_model.pkl                # Trained Random Forest pipeline
├── feature_cols.pkl               # Feature column list used by the model
├── requirements.txt
├── .env.example                   # Template for required environment variables
├── .gitignore
└── README.md
```

## Setup

1. **Clone and enter the project folder:**
   ```bash
   git clone https://github.com/<your-username>/<repo-name>.git
   cd <repo-name>
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Configure environment variables:**
   Copy `.env.example` to `.env` and fill in your own MongoDB Atlas connection string:
   ```
   MONGO_URI=mongodb+srv://<username>:<password>@<cluster>.mongodb.net/
   ```

4. **Set up Node-RED** with the Aedes MQTT broker node and Node-RED Dashboard, then import and deploy the HF Patient Monitoring flow (subscribes to vitals/predictions, applies alert rules, updates the dashboard, stores vitals/alerts to MongoDB).

## Running the project

Run in this order:

```bash
# 1. Start Node-RED and deploy the flow (provides the MQTT broker on localhost:1883)

# 2. Train the model (only needed once, or whenever the dataset changes)
python 1_train_model.py

# 3. Start the prediction service (subscribes to vitals, publishes predictions, writes to MongoDB)
python 3_prediction_service.py

# 4. In a separate terminal, run the simulator for a chosen patient
python 2_simulator.py --patient HF00715

# 5. Watch the Node-RED dashboard update live with vitals, alerts, and risk predictions

# 6. Once enough data has been collected, generate offline analysis plots
python 4_offline_analysis.py
```

`2_simulator.py` picks a random patient from the dataset if `--patient` is omitted, and accepts `--interval` to control seconds between simulated days (default 4s).

## Limitations

- Dataset is synthetic — scores don't reflect real clinical accuracy.
- Alert thresholds are the same for every patient rather than personalized to baseline.
- Each day is scored independently (using 7-day rolling features) rather than by a sequence model.
- The MQTT broker has no authentication or encryption.
- The simulator strips the true deterioration label from the payload before publishing, except for console display — it is never sent over MQTT.
- The 14-day window and 0.40 threshold are design choices, not clinically validated.

## Future scope

- Validate on real/public clinical data and compare other prediction windows.
- Explore sequence models (e.g. LSTM) over the current per-day feature approach.
- Personalized alert thresholds based on patient baseline.
- Connect real wearables/mobile app instead of the simulator.
- Secure MQTT with TLS + authentication; add SMS/email alerts to doctors.
- Multi-patient dashboard and periodic re-training as new data arrives.

## References

1. OASIS, "MQTT Version 3.1.1," OASIS Standard, Oct. 2014.
2. L. Breiman, "Random forests," *Machine Learning*, vol. 45, no. 1, pp. 5–32, 2001.
3. F. Pedregosa et al., "Scikit-learn: Machine learning in Python," *JMLR*, vol. 12, pp. 2825–2830, 2011.
4. OpenJS Foundation, [Node-RED documentation](https://nodered.org/docs/).
5. MongoDB, Inc., [MongoDB Atlas documentation](https://www.mongodb.com/docs/atlas/).
6. United Nations, "Transforming our world: the 2030 Agenda for Sustainable Development," 2015.
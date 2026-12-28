# 2_simulator.py


import argparse
import json
import random
import time

import numpy as np
import pandas as pd
import paho.mqtt.client as mqtt

BROKER_HOST      = 'localhost'
BROKER_PORT      = 1883
CSV_PATH         = 'heart_failure_longitudinal_synthetic_150d.csv'
DEFAULT_INTERVAL = 4.0   # seconds between simulated days

# Pre-computed rolling features + future label — must NOT be sent over MQTT.
# The prediction service computes rolling features from buffered live readings.
STRIP_FROM_PAYLOAD = {
    'hr_7d_mean_bpm', 'hr_7d_change_bpm',
    'sbp_7d_mean_mmhg', 'sbp_7d_change_mmhg',
    'spo2_7d_mean_pct', 'spo2_7d_change_pct',
    'rr_7d_mean_bpm', 'rr_7d_change_bpm',
    'weight_7d_mean_kg', 'weight_7d_change_kg',
    'hf_deterioration_within_14d',   # future label — not available in real-time
}


def to_json_safe(value):
    """Convert pandas/numpy types to plain Python for JSON serialisation."""
    if pd.isna(value):
        return None
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return round(float(value), 4)
    if isinstance(value, np.bool_):
        return bool(value)
    return value


def on_connect(client, userdata, flags, rc):
    status = 'OK' if rc == 0 else f'FAILED (rc={rc})'
    print(f"MQTT connect: {status}")


def simulate(patient_id: str, interval: float) -> None:
    df    = pd.read_csv(CSV_PATH)
    pdata = (df[df['patient_id'] == patient_id]
             .sort_values('day_index')
             .reset_index(drop=True))

    if pdata.empty:
        sample = list(df['patient_id'].unique()[:8])
        print(f"Patient '{patient_id}' not found.")
        print(f"Sample IDs available: {sample}")
        return

    client = mqtt.Client(client_id=f'hf-sim-{patient_id}')
    client.on_connect = on_connect
    client.connect(BROKER_HOST, BROKER_PORT, keepalive=60)
    client.loop_start()
    time.sleep(0.5)   # wait for connection handshake

    topic = f'patient/{patient_id}/vitals'
    print(f'\n  Patient  : {patient_id}')
    print(f'  Days     : {len(pdata)}')
    print(f'  Topic    : {topic}')
    print(f'  Interval : {interval}s per day')
    print(f'\n{"Day":>4} | {"HR":>4} | {"SpO2":>4} | {"SBP":>3} | '
          f'{"RR":>3} | {"Temp":>5} | Ground Truth (14d)')
    print('─' * 56)

    for _, row in pdata.iterrows():
        # Strip rolling features and future label before publishing
        payload = {k: to_json_safe(v) for k, v in row.items()
                   if k not in STRIP_FROM_PAYLOAD}
        payload['simulated_at'] = time.strftime('%Y-%m-%dT%H:%M:%SZ',
                                                time.gmtime())
        client.publish(topic, json.dumps(payload), qos=1)

        # Console display only — read ground truth from row (not sent over MQTT)
        day  = int(row['day_index'])
        hr   = row.get('heart_rate_bpm',       '?')
        spo2 = row.get('spo2_pct',             '?')
        sbp  = row.get('systolic_bp_mmhg',     '?')
        rr   = row.get('respiratory_rate_bpm', '?')
        temp = row.get('body_temperature_c',   '?')
        gt   = int(row.get('hf_deterioration_within_14d', -1))

        flag = '⚠  RISK' if gt == 1 else '   safe'
        print(f'{day:>4} | {str(hr):>4} | {str(spo2):>4} | {str(sbp):>3} | '
              f'{str(rr):>3} | {str(temp):>5} | {flag}')

        time.sleep(interval)

    client.loop_stop()
    client.disconnect()
    print('\nSimulation complete.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='HF Patient Vitals Simulator')
    parser.add_argument('--patient',  type=str,   default=None)
    parser.add_argument('--interval', type=float, default=DEFAULT_INTERVAL)
    args = parser.parse_args()

    if args.patient is None:
        ids = pd.read_csv(CSV_PATH, usecols=['patient_id'])['patient_id'].unique()
        pid = random.choice(ids)
        print(f'No patient specified — randomly selected: {pid}')
    else:
        pid = args.patient

    simulate(pid, args.interval)
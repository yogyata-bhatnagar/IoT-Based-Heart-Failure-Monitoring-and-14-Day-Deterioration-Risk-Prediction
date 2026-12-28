# 4_offline_analysis.py
# Generates 3 analysis plots directly from the CSV file.
# No MongoDB connection needed.

import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import seaborn as sns

CSV_PATH = 'heart_failure_longitudinal_synthetic_150d.csv'

print('Loading CSV ...')
df = pd.read_csv(CSV_PATH)
print(f'Loaded {len(df)} rows, {df["patient_id"].nunique()} patients.')

sns.set_theme(style='darkgrid')

# ── Plot 1: Vital Trends for one patient ──────────────────────
pid = df['patient_id'].iloc[0]   # pick first patient
p   = df[df['patient_id'] == pid].sort_values('day_index')

fig, axes = plt.subplots(3, 1, figsize=(12, 8), sharex=True)
fig.suptitle(f'Vital Trends — Patient {pid}', fontsize=14)

axes[0].plot(p['day_index'], p['heart_rate_bpm'], color='#e74c3c', label='Heart Rate (bpm)')
axes[0].set_ylabel('HR (bpm)')
axes[0].legend()

axes[1].plot(p['day_index'], p['spo2_pct'], color='#2980b9', label='SpO₂ (%)')
axes[1].set_ylabel('SpO₂ (%)')
axes[1].legend()

axes[2].plot(p['day_index'], p['systolic_bp_mmhg'], color='#27ae60', label='Systolic BP (mmHg)')
axes[2].set_ylabel('SBP (mmHg)')
axes[2].set_xlabel('Day Index')
axes[2].legend()

plt.tight_layout()
plt.savefig('plot_vital_trends.png', dpi=150)
print('Saved: plot_vital_trends.png')
plt.close()

# ── Plot 2: Risk Distribution across all patients ─────────────
risk_counts = df.groupby('patient_id')['hf_deterioration_within_14d'].mean()
risk_pct    = (risk_counts * 100).reset_index()
risk_pct.columns = ['patient_id', 'risk_pct']

plt.figure(figsize=(10, 5))
sns.histplot(risk_pct['risk_pct'], bins=20, color='#e74c3c', kde=True)
plt.title('Distribution of Risk % Across Patients')
plt.xlabel('% of Days Flagged as At-Risk')
plt.ylabel('Number of Patients')
plt.tight_layout()
plt.savefig('plot_risk_distribution.png', dpi=150)
print('Saved: plot_risk_distribution.png')
plt.close()

# ── Plot 3: Alert Frequency by vital ─────────────────────────
thresholds = {
    'heart_rate_bpm':       ('TACHYCARDIA',  100),
    'spo2_pct':             ('LOW_SPO2',      95),
    'systolic_bp_mmhg':     ('HIGH_SBP',     160),
    'respiratory_rate_bpm': ('HIGH_RR',       24),
    'body_temperature_c':   ('FEVER',         38.5),
    'weight_7d_change_kg':  ('RAPID_WT_GAIN',  2.0),
}

alert_counts = {}
for col, (label, threshold) in thresholds.items():
    if col in df.columns:
        alert_counts[label] = int((df[col] > threshold).sum())

alert_df = pd.DataFrame(list(alert_counts.items()), columns=['Alert Type', 'Count'])
alert_df  = alert_df.sort_values('Count', ascending=False)

plt.figure(figsize=(10, 5))
sns.barplot(data=alert_df, x='Alert Type', y='Count', palette='Reds_r')
plt.title('Alert Frequency by Type (across all patients & days)')
plt.xlabel('Alert Type')
plt.ylabel('Number of Occurrences')
plt.tight_layout()
plt.savefig('plot_alert_frequency.png', dpi=150)
print('Saved: plot_alert_frequency.png')
plt.close()

print('\nDone. 3 plots saved in project folder.')
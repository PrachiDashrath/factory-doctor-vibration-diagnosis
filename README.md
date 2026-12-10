# Factory Doctor — Machine Fault Diagnosis from Vibration Signals

**Hack4Hack · Round 1 (48-hour ML challenge)** — classify the health of industrial machines from 1-second accelerometer recordings.

## The Problem

Every machine has an accelerometer bolted to it, recording vibration at **2,048 Hz**. A healthy machine hums; a sick one shakes in a characteristic way. The task: predict one of **5 classes** for each machine.

| Class | Signature in the signal |
|---|---|
| `healthy` | Small vibration at running speed (1X), normal machine tones, noise |
| `imbalance` | Strong, clean sine at 1X (once per turn) |
| `misalignment` | Strong 2X, often 3X, raised 1X |
| `bearing_fault` | Sharp repeating knocks — high-frequency ringing bursts at the bearing fault frequency |
| `looseness` | Many harmonics (2X–10X), sometimes half-orders (0.5X, 1.5X), clipped waveform |

Full details: [PROBLEM_STATEMENT.md](PROBLEM_STATEMENT.md)

## Data

| File | Shape | Description |
|---|---|---|
| `data/train_part0–3.npy` | 4 × (5,000 × 2,048) float16 | Training vibration signals — concatenate in order for the full 20,000 × 2,048 set |
| `data/test_part0–1.npy` | 2 × (5,000 × 2,048) float16 | Test vibration signals (10,000 machines) |
| `data/train_machines.csv` | 20,000 rows | Machine metadata + label, row-aligned with the .npy data |
| `data/test_machines.csv` | 10,000 rows | Machine metadata (no label) |
| `data/bearings.csv` | 6 rows | Fault frequencies per bearing model |
| `data/sample_submission.csv` | 10,000 rows | Required submission format |

Metadata per machine: `machine_type` (pump / fan / compressor / conveyor_motor), `rpm`, `load_pct`, `power_kw`, `bearing_model`, `sensor_mount`, `age_years`. Running-speed frequency = rpm / 60 Hz.

```python
import numpy as np
train = np.concatenate([np.load(f"data/train_part{i}.npy") for i in range(4)])  # (20000, 2048)
test  = np.concatenate([np.load(f"data/test_part{i}.npy")  for i in range(2)])  # (10000, 2048)
```

## Approach

- **Physics-first features:** order-domain analysis keyed to each machine's running speed — harmonic amplitudes (0.5X–10X), spectral band energies, and energy around the bearing fault frequencies from `bearings.csv`, plus time-domain statistics (RMS, kurtosis, crest factor) that catch bearing knocks and looseness clipping
- **Models:** gradient-boosting classifiers on the engineered features, combined into an ensemble (Exp12) with out-of-fold validation
- **Metric:** macro-F1

## Results

- **Best public leaderboard score: 0.9790 macro-F1**
- Exp12 ensemble: 0.9637 local out-of-fold macro-F1 (see `submissions/submission_exp12_ensemble_90_10.csv`)

## Repo Contents

- `notebooks/` — starter notebook and the Day-1 experiment notebooks (`submission_day1_1`, `submission_day1_2`)
- `submissions/` — prediction files produced during the round
- `data/` — full dataset (signals split into <25 MB parts) and metadata

## Author

**Prachi Dashrath** — Mechanical Engineering undergraduate, Cummins College, Pune
[LinkedIn](https://www.linkedin.com/in/prachi-dashrath) · [Portfolio](https://prachidashrath1.wixsite.com/mechit)

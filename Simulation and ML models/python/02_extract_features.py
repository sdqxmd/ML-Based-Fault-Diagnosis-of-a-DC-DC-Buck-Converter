#!/usr/bin/env python3
"""
Stage 3: Windowing & Physics-Informed Feature Engineering
Extracts 22 time-domain, frequency-domain (FFT at 20/40/60 kHz), and physics-residual
features from non-overlapping 2.0 ms windows (400 samples = 40 switching cycles at 20 kHz).

Exact FFT bin alignment:
  fsamp = 200,000 Hz, N = 400 -> df = 500 Hz
  20 kHz -> bin 40, 40 kHz -> bin 80, 60 kHz -> bin 120 (zero spectral leakage).
"""

import os
import numpy as np
import pandas as pd
from scipy.signal import detrend
from scipy.stats import skew, kurtosis


def extract_window_features(vout, iL, vin, duty, Vref=12.0):
    N = len(vout)
    # Detrended AC signals isolate switching ripple from slow transient slopes
    vout_ac = detrend(vout, type="linear")
    iL_ac = detrend(iL, type="linear")

    # Hann-windowed single-sided FFT amplitude spectrum
    win = np.hanning(N)
    scale = 2.0 / np.sum(win)
    v_fft = np.abs(np.fft.rfft(vout_ac * win)) * scale
    i_fft = np.abs(np.fft.rfft(iL_ac * win)) * scale

    # Exact switching harmonic bins (df = 500 Hz -> 20k=40, 40k=80, 60k=120)
    v_20k = float(v_fft[40])
    v_40k = float(v_fft[80])
    v_60k = float(v_fft[120])
    i_20k = float(i_fft[40])

    v_mean = float(np.mean(vout))
    vin_mean = float(np.mean(vin))
    d_mean = float(np.mean(duty))
    d_expected = Vref / max(vin_mean, 1.0)
    d_res = d_mean - d_expected

    return {
        # Time-domain: output voltage
        "vout_mean": v_mean,
        "vout_std": float(np.std(vout)),
        "vout_pp": float(np.ptp(vout)),
        "vout_rms_ac": float(np.sqrt(np.mean(vout_ac ** 2))),
        "vout_skew": float(skew(vout_ac)),
        "vout_kurt": float(kurtosis(vout_ac)),
        # Time-domain: inductor current
        "iL_mean": float(np.mean(iL)),
        "iL_std": float(np.std(iL)),
        "iL_pp": float(np.ptp(iL)),
        "iL_min": float(np.min(iL)),
        "iL_zero_frac": float(np.mean(iL < 0.05)),
        # Time-domain: input voltage & controller duty
        "vin_mean": vin_mean,
        "duty_mean": d_mean,
        "duty_std": float(np.std(duty)),
        "duty_sat_frac": float(np.mean(duty >= 0.94)),
        # Frequency-domain: switching harmonics
        "vout_fft_20k": v_20k,
        "vout_fft_40k": v_40k,
        "vout_fft_60k": v_60k,
        "iL_fft_20k": i_20k,
        # Physics-based residuals & impedance proxy
        "duty_residual": float(d_res),
        "abs_duty_residual": float(abs(d_res)),
        "esr_proxy": float(v_20k / (i_20k + 1e-4)),
    }


def main():
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_dir = os.path.join(base_dir, "data")
    raw_dir = os.path.join(data_dir, "raw")
    meta = pd.read_csv(os.path.join(data_dir, "run_metadata.csv"))

    win_len = 400       # 2.0 ms at 200 kHz (40 switching cycles)
    start_idx = 200     # Start at t = 0.036 s (event injection point)

    records = []
    for _, row in meta.iterrows():
        rid = int(row["run_id"])
        df = pd.read_csv(os.path.join(raw_dir, f"run_{rid:03d}.csv"))
        vout = df["vout_m"].to_numpy()
        iL = df["iL_m"].to_numpy()
        vin = df["vin_m"].to_numpy()
        duty = df["duty"].to_numpy()

        n_wins = (len(df) - start_idx) // win_len  # 9 non-overlapping windows
        for w in range(n_wins):
            s = start_idx + w * win_len
            e = s + win_len
            feats = extract_window_features(vout[s:e], iL[s:e], vin[s:e], duty[s:e])
            feats["run_id"] = rid
            feats["win_idx"] = w
            feats["label"] = int(row["label"])
            feats["fault_name"] = row["fault_name"]
            feats["subtype"] = row["subtype"]
            # First 3 windows (6 ms) after step contain active normal transient response
            feats["is_transient_window"] = int(
                row["subtype"] in ("load_step", "vin_step") and w < 3
            )
            records.append(feats)

    feat_df = pd.DataFrame(records)
    out_path = os.path.join(data_dir, "features.csv")
    feat_df.to_csv(out_path, index=False)
    print(f"Extracted {len(feat_df)} windows x 22 features -> {out_path}")
    print("Class counts:\n", feat_df["fault_name"].value_counts().to_string())
    print(f"Normal transient windows: {feat_df['is_transient_window'].sum()}")


if __name__ == "__main__":
    main()

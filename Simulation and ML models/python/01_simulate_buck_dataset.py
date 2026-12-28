#!/usr/bin/env python3
"""
Stage 2: High-Fidelity Switched-Mode Closed-Loop DC-DC Buck Converter Simulator
Generates 160 labeled runs (40 per class) across a realistic operating envelope
with Gaussian measurement noise, exporting per-run CSVs and run_metadata.csv.

Circuit parameters:
  Vin_nom = 24 V (swept 18-30 V), Vref = 12 V, fs = 20 kHz
  L = 470 uH (RL = 0.08 ohm), C_nom = 220 uF (ESR_nom = 0.05 ohm)
  R_load = 3-12 ohm (1-4 A, 12-48 W, guaranteed CCM)
  Closed-loop PI voltage controller: Kp = 0.02, Ki = 45.0, duty in [0.05, 0.95]
"""

import os
import numpy as np
import pandas as pd


def main():
    rng = np.random.default_rng(42)

    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_dir = os.path.join(base_dir, "data")
    raw_dir = os.path.join(data_dir, "raw")
    os.makedirs(raw_dir, exist_ok=True)

    # Fixed physical & simulation parameters
    Vref = 12.0
    fs = 20e3
    Ts = 1.0 / fs
    L_val = 470e-6
    R_L = 0.08
    R_on = 0.02
    V_D = 0.5
    R_D = 0.02
    Kp = 0.02
    Ki = 45.0

    dt = 0.5e-6          # 0.5 us physics sub-step (100 steps per PWM period)
    T_sim = 0.055        # 55 ms total simulation
    t_start = 0.035      # Discard first 35 ms startup settling
    t_event = 0.036      # Transient / open-switch fault trigger time
    decim = 10           # 10 * 0.5 us = 5 us -> 200 kHz uniform export rate

    # Sensor noise standard deviations (ADC + Hall/divider noise)
    sigma_vout = 0.03    # 30 mV RMS
    sigma_iL = 0.02      # 20 mA RMS
    sigma_vin = 0.05     # 50 mV RMS

    # Build 160-run experimental matrix (40 runs per class)
    rows = []
    run_id = 0

    # Class 0: Normal (20 steady-state, 10 load-step, 10 Vin-step)
    for k in range(1, 41):
        run_id += 1
        Vin_base = rng.uniform(18.0, 30.0)
        R_base = rng.uniform(3.0, 12.0)
        Vin_step = 0.0
        R_step = 0.0
        subtype = "steady"
        if 20 < k <= 30:
            subtype = "load_step"
            sign = rng.choice([-1.0, 1.0])
            R_target = np.clip(R_base * (1.0 + sign * rng.uniform(0.30, 0.50)), 2.5, 14.0)
            R_step = R_target - R_base
        elif k > 30:
            subtype = "vin_step"
            sign = rng.choice([-1.0, 1.0])
            Vin_target = np.clip(Vin_base * (1.0 + sign * rng.uniform(0.15, 0.25)), 16.0, 34.0)
            Vin_step = Vin_target - Vin_base
        rows.append(dict(
            run_id=run_id, label=0, fault_name="normal", subtype=subtype,
            Vin_base=Vin_base, Vin_step=Vin_step, R_base=R_base, R_step=R_step,
            C_val=220e-6, ESR_val=0.05, sw_fault_enable=0, sens_gain=1.0, sens_offset=0.0
        ))

    # Class 1: Open-Switch Fault (MOSFET stuck-open / gate-drive loss at t_event)
    for k in range(1, 41):
        run_id += 1
        rows.append(dict(
            run_id=run_id, label=1, fault_name="open_switch", subtype="gate_loss",
            Vin_base=rng.uniform(18.0, 30.0), Vin_step=0.0,
            R_base=rng.uniform(3.0, 12.0), R_step=0.0,
            C_val=220e-6, ESR_val=0.05, sw_fault_enable=1, sens_gain=1.0, sens_offset=0.0
        ))

    # Class 2: Capacitor Degradation (C drop 20-50%, ESR rise 2.5x-6x)
    for k in range(1, 41):
        run_id += 1
        C_deg = 220e-6 * rng.uniform(0.50, 0.80)
        ESR_deg = 0.05 * rng.uniform(2.5, 6.0)
        rows.append(dict(
            run_id=run_id, label=2, fault_name="cap_degradation", subtype="c_drop_esr_rise",
            Vin_base=rng.uniform(18.0, 30.0), Vin_step=0.0,
            R_base=rng.uniform(3.0, 12.0), R_step=0.0,
            C_val=C_deg, ESR_val=ESR_deg, sw_fault_enable=0, sens_gain=1.0, sens_offset=0.0
        ))

    # Class 3: Output Voltage Sensor Fault (20 gain drift, 20 offset drift)
    for k in range(1, 41):
        run_id += 1
        sg, so = 1.0, 0.0
        if k <= 20:
            subtype = "gain_drift"
            sg = 1.0 + rng.choice([-1.0, 1.0]) * rng.uniform(0.10, 0.22)
        else:
            subtype = "offset_drift"
            so = rng.choice([-1.0, 1.0]) * rng.uniform(0.6, 2.0)
        rows.append(dict(
            run_id=run_id, label=3, fault_name="sensor_fault", subtype=subtype,
            Vin_base=rng.uniform(18.0, 30.0), Vin_step=0.0,
            R_base=rng.uniform(3.0, 12.0), R_step=0.0,
            C_val=220e-6, ESR_val=0.05, sw_fault_enable=0, sens_gain=sg, sens_offset=so
        ))

    meta_df = pd.DataFrame(rows)
    N_runs = len(meta_df)

    # Vectorized parameter arrays across all 160 runs
    Vin_base = meta_df["Vin_base"].to_numpy()
    Vin_step = meta_df["Vin_step"].to_numpy()
    R_base = meta_df["R_base"].to_numpy()
    R_step = meta_df["R_step"].to_numpy()
    C_val = meta_df["C_val"].to_numpy()
    ESR_val = meta_df["ESR_val"].to_numpy()
    sw_fault = meta_df["sw_fault_enable"].to_numpy().astype(bool)
    sens_gain = meta_df["sens_gain"].to_numpy()
    sens_offset = meta_df["sens_offset"].to_numpy()

    # Initialize states near steady-state to keep startup clean & fast
    vC = np.full(N_runs, 12.0)
    iL = 12.0 / R_base
    xI = np.clip(12.0 / Vin_base, 0.1, 0.85)

    n_steps = int(round(T_sim / dt))
    start_step = int(round(t_start / dt))
    n_save = (n_steps - start_step) // decim

    t_out = np.zeros(n_save, dtype=np.float64)
    vout_log = np.zeros((n_save, N_runs), dtype=np.float32)
    iL_log = np.zeros((n_save, N_runs), dtype=np.float32)
    vin_log = np.zeros((n_save, N_runs), dtype=np.float32)
    duty_log = np.zeros((n_save, N_runs), dtype=np.float32)

    save_idx = 0
    for step in range(n_steps):
        t = step * dt
        after_event = (t >= t_event)

        Vin = Vin_base + (Vin_step if after_event else 0.0)
        R_load = R_base + (R_step if after_event else 0.0)

        # Output node voltage with capacitor ESR
        vout_true = (R_load / (R_load + ESR_val)) * (vC + ESR_val * iL)
        vout_fb = sens_gain * vout_true + sens_offset

        # Closed-loop PI controller with clamping anti-windup
        err = Vref - vout_fb
        d_raw = Kp * err + xI
        d = np.clip(d_raw, 0.05, 0.95)
        not_sat = ((d_raw > 0.05) & (d_raw < 0.95)) | ((d_raw <= 0.05) & (err > 0)) | ((d_raw >= 0.95) & (err < 0))
        xI = xI + np.where(not_sat, Ki * err * dt, 0.0)

        # 20 kHz PWM comparator + open-switch fault gating
        phase = (t % Ts) / Ts
        u = phase < d
        if after_event:
            u = u & (~sw_fault)

        # Switched-mode inductor & capacitor ODEs (semi-implicit Euler)
        di_on = (Vin - vout_true - iL * (R_L + R_on)) / L_val
        di_off = np.where(iL > 0.0, (-V_D - vout_true - iL * (R_L + R_D)) / L_val, 0.0)
        iL_next = iL + np.where(u, di_on, di_off) * dt
        iL = np.where(u, iL_next, np.maximum(0.0, iL_next))

        vout_true_next = (R_load / (R_load + ESR_val)) * (vC + ESR_val * iL)
        dvC = (iL - vout_true_next / R_load) / C_val
        vC = np.maximum(0.0, vC + dvC * dt)

        # Log at 200 kHz for t >= t_start
        if step >= start_step and ((step - start_step) % decim == 0) and save_idx < n_save:
            t_out[save_idx] = t
            vout_log[save_idx] = vout_fb
            iL_log[save_idx] = iL
            vin_log[save_idx] = Vin
            duty_log[save_idx] = d
            save_idx += 1

    # Add realistic Gaussian sensor noise
    vout_log += rng.normal(0.0, sigma_vout, size=vout_log.shape).astype(np.float32)
    iL_log += rng.normal(0.0, sigma_iL, size=iL_log.shape).astype(np.float32)
    vin_log += rng.normal(0.0, sigma_vin, size=vin_log.shape).astype(np.float32)

    # Save each run to CSV
    for i in range(N_runs):
        rid = int(meta_df.loc[i, "run_id"])
        df_run = pd.DataFrame({
            "time_s": np.round(t_out, 7),
            "vout_m": np.round(vout_log[:, i], 5),
            "iL_m": np.round(iL_log[:, i], 5),
            "vin_m": np.round(vin_log[:, i], 5),
            "duty": np.round(duty_log[:, i], 5),
        })
        df_run.to_csv(os.path.join(raw_dir, f"run_{rid:03d}.csv"), index=False)

    meta_df["C_uF"] = np.round(meta_df["C_val"] * 1e6, 2)
    meta_df.to_csv(os.path.join(data_dir, "run_metadata.csv"), index=False)

    # Quick sanity check summary by class
    print(f"Generated {N_runs} runs x {n_save} samples ({N_runs * n_save:,} total rows).")
    for cls_id, name in [(0, "normal"), (1, "open_switch"), (2, "cap_degradation"), (3, "sensor_fault")]:
        idx = meta_df.index[meta_df["label"] == cls_id].to_numpy()
        # Check post-event slice (t >= 0.038 s)
        post = t_out >= 0.038
        v_mean = vout_log[post][:, idx].mean()
        v_pp = np.mean(np.ptp(vout_log[post][:, idx], axis=0))
        i_mean = iL_log[post][:, idx].mean()
        d_res = np.mean(np.abs(duty_log[post][:, idx] - Vref / vin_log[post][:, idx]))
        print(f"  Class {cls_id} ({name:15s}): mean_vout={v_mean:5.2f} V, mean_vpp={v_pp:5.3f} V, "
              f"mean_iL={i_mean:4.2f} A, mean_|d-Vref/Vin|={d_res:.4f}")


if __name__ == "__main__":
    main()

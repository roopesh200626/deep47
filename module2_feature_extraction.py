"""
MODULE 2: Tremor Feature Extraction & Motion Analysis
=====================================================
Reads raw_data.csv produced by Module 1 and computes:

  TIME DOMAIN
    mean_x / mean_y       – average position
    std_x  / std_y        – variability (spread) of motion
    amplitude_x / _y      – peak-to-peak displacement
    mean_velocity         – average speed between frames
    mean_acceleration     – average rate of velocity change
    rms_velocity          – root-mean-square velocity

  FREQUENCY DOMAIN (FFT)
    dominant_freq_x / _y  – frequency with highest power (Hz)
    spectral_entropy_x    – disorder/randomness of frequency spectrum
    power_ratio_tremor_x  – ratio of energy in tremor band (3-7 Hz) to total

  LABEL (synthetic for demo)
    label                 – 0 = Normal, 1 = Parkinson's Risk
                            (real projects use clinician annotations)

Saves structured features to data/features.csv.
"""

import os
import numpy as np
import pandas as pd
from scipy import signal
from scipy.stats import entropy
from scipy.fft import rfft, rfftfreq

# ── Config ───────────────────────────────────────────────────────────────────
INPUT_CSV   = os.path.join("data", "raw_data.csv")
OUTPUT_CSV  = os.path.join("data", "features.csv")

# Parkinson tremor is typically 3-7 Hz
TREMOR_BAND = (3.0, 7.0)


# ── Helper functions ──────────────────────────────────────────────────────────

def dominant_frequency(signal_arr: np.ndarray, fs: float) -> float:
    """Return the frequency (Hz) with the highest spectral power."""
    if len(signal_arr) < 4:
        return 0.0
    freqs  = rfftfreq(len(signal_arr), d=1.0 / fs)
    powers = np.abs(rfft(signal_arr)) ** 2
    return float(freqs[np.argmax(powers)])


def spectral_entropy(signal_arr: np.ndarray) -> float:
    """Normalised spectral entropy (0 = single frequency, 1 = white noise)."""
    if len(signal_arr) < 4:
        return 0.0
    powers = np.abs(rfft(signal_arr)) ** 2
    powers = powers / (powers.sum() + 1e-12)        # normalise to prob dist
    return float(entropy(powers + 1e-12))


def power_ratio_in_band(signal_arr: np.ndarray, fs: float,
                         band: tuple[float, float]) -> float:
    """Fraction of spectral power within a given frequency band."""
    if len(signal_arr) < 4 or fs <= 0:
        return 0.0
    freqs  = rfftfreq(len(signal_arr), d=1.0 / fs)
    powers = np.abs(rfft(signal_arr)) ** 2
    mask   = (freqs >= band[0]) & (freqs <= band[1])
    total  = powers.sum() + 1e-12
    return float(powers[mask].sum() / total)


def extract_features(df: pd.DataFrame) -> dict:
    """
    Given a DataFrame with columns [timestamp, x, y],
    compute and return a dict of all features.
    """
    x = df["x"].to_numpy(dtype=float)
    y = df["y"].to_numpy(dtype=float)
    t = df["timestamp"].to_numpy(dtype=float)

    # Sampling rate (median frame interval)
    dt_arr = np.diff(t)
    dt     = float(np.median(dt_arr)) if len(dt_arr) > 0 else 1.0
    fs     = 1.0 / (dt + 1e-12)

    # ── Time domain ──────────────────────────────────────────────────────────
    mean_x   = float(np.mean(x))
    mean_y   = float(np.mean(y))
    std_x    = float(np.std(x))
    std_y    = float(np.std(y))
    amp_x    = float(np.ptp(x))          # peak-to-peak
    amp_y    = float(np.ptp(y))

    # velocity  = distance between consecutive points / time
    dx = np.diff(x); dy = np.diff(y)
    vel = np.sqrt(dx**2 + dy**2) / (dt_arr + 1e-12)
    mean_vel = float(np.mean(vel)) if len(vel) else 0.0
    rms_vel  = float(np.sqrt(np.mean(vel**2))) if len(vel) else 0.0

    # acceleration = rate of change of velocity
    acc          = np.diff(vel) / (dt_arr[:-1] + 1e-12) if len(vel) > 1 else np.array([0.0])
    mean_acc     = float(np.mean(np.abs(acc)))

    # ── Frequency domain ─────────────────────────────────────────────────────
    dom_freq_x   = dominant_frequency(x, fs)
    dom_freq_y   = dominant_frequency(y, fs)
    spec_ent_x   = spectral_entropy(x)
    power_ratio  = power_ratio_in_band(x, fs, TREMOR_BAND)

    return {
        "mean_x":              mean_x,
        "mean_y":              mean_y,
        "std_x":               std_x,
        "std_y":               std_y,
        "amplitude_x":         amp_x,
        "amplitude_y":         amp_y,
        "mean_velocity":       mean_vel,
        "rms_velocity":        rms_vel,
        "mean_acceleration":   mean_acc,
        "dominant_freq_x":     dom_freq_x,
        "dominant_freq_y":     dom_freq_y,
        "spectral_entropy_x":  spec_ent_x,
        "power_ratio_tremor_x": power_ratio,
    }


def generate_synthetic_dataset(n_normal: int = 60,
                                n_parkinsons: int = 60) -> pd.DataFrame:
    """
    Generate a synthetic labelled dataset for training/demo purposes.

    In a real project you would record multiple subjects and label them
    clinically. Here we simulate:
      Normal      → low-frequency, low-amplitude motion
      Parkinson's → higher frequency (3-7 Hz), higher amplitude
    """
    rng = np.random.default_rng(42)
    records = []

    def make_sample(label: int) -> dict:
        n    = rng.integers(150, 300)            # random number of frames
        t    = np.linspace(0, 10, n)
        fs_t = n / 10.0

        if label == 0:   # Normal
            freq = rng.uniform(0.5, 2.0)
            amp  = rng.uniform(0.005, 0.020)
        else:            # Parkinson's
            freq = rng.uniform(3.0, 7.0)
            amp  = rng.uniform(0.030, 0.090)

        noise = rng.normal(0, amp * 0.1, n)
        x = 0.5 + amp * np.sin(2 * np.pi * freq * t) + noise
        y = 0.5 + amp * np.cos(2 * np.pi * freq * t) + noise

        df_tmp = pd.DataFrame({"timestamp": t, "x": x, "y": y})
        feats  = extract_features(df_tmp)
        feats["label"] = label
        return feats

    for _ in range(n_normal):
        records.append(make_sample(0))
    for _ in range(n_parkinsons):
        records.append(make_sample(1))

    df = pd.DataFrame(records).sample(frac=1, random_state=42).reset_index(drop=True)
    return df


def run_extraction():
    """
    1. If raw_data.csv exists → extract features from real recording.
    2. Always generate synthetic dataset for training.
    3. Save features.csv.
    """
    os.makedirs("data", exist_ok=True)

    # ── Process real recording if available ──────────────────────────────────
    if os.path.exists(INPUT_CSV):
        print(f"[INFO] Loading real recording from {INPUT_CSV} ...")
        df_raw = pd.read_csv(INPUT_CSV)
        if df_raw.empty:
            print("[WARN] raw_data.csv is empty — skipping real recording.")
        else:
            feats = extract_features(df_raw)
            print("\n── Extracted Features (real recording) ─────────────────")
            for k, v in feats.items():
                print(f"  {k:<30s}= {v:.6f}")
            print()
    else:
        print(f"[INFO] {INPUT_CSV} not found. Run Module 1 first to record real data.")

    # ── Generate synthetic training dataset ──────────────────────────────────
    print("[INFO] Generating synthetic labelled dataset (60 Normal + 60 Parkinson's)...")
    df_features = generate_synthetic_dataset()
    df_features.to_csv(OUTPUT_CSV, index=False)
    print(f"[OK] Saved {len(df_features)} samples → {OUTPUT_CSV}")

    # Quick summary
    print("\n── Dataset Summary ──────────────────────────────────────────────")
    print(df_features.describe().round(4).to_string())
    print(f"\n  Label counts:\n{df_features['label'].value_counts().to_string()}")


if __name__ == "__main__":
    run_extraction()

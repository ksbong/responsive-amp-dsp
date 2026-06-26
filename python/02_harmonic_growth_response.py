import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import butter, lfilter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "figures"
FIG_DIR.mkdir(exist_ok=True)

fs = 44100
duration = 1.0
t = np.linspace(0, duration, int(fs * duration), endpoint=False)


def highpass(x: np.ndarray, cutoff: float) -> np.ndarray:
    b, a = butter(1, cutoff / (fs / 2), btype="highpass")
    return lfilter(b, a, x)


def lowpass(x: np.ndarray, cutoff: float) -> np.ndarray:
    b, a = butter(1, cutoff / (fs / 2), btype="lowpass")
    return lfilter(b, a, x)


def target_system(x: np.ndarray) -> np.ndarray:
    # Circuit-ish target:
    # bass cut before clipping + strong asymmetric nonlinear stage + darker tone filter
    z = highpass(x, cutoff=180.0)
    z = 1.3 * np.tanh(4.5 * z) + 0.15 * np.tanh(9.0 * np.maximum(z, 0.0))
    z = lowpass(z, cutoff=4200.0)
    return z


def model_system(x: np.ndarray) -> np.ndarray:
    # Simpler model:
    # different filtering and weaker clipping
    z = highpass(x, cutoff=90.0)
    z = np.tanh(3.0 * z)
    z = lowpass(z, cutoff=6500.0)
    return z


def measure_harmonics(y: np.ndarray, f0: float, fs: int, max_harmonic: int = 8):
    # Remove initial filter transient
    y = y[int(0.1 * fs):]

    window = np.hanning(len(y))
    yw = y * window

    spectrum = np.fft.rfft(yw)
    freqs = np.fft.rfftfreq(len(yw), d=1 / fs)
    mag = np.abs(spectrum)

    harmonics = []

    for k in range(1, max_harmonic + 1):
        fk = k * f0

        if fk >= fs / 2:
            harmonics.append(np.nan)
            continue

        idx = np.argmin(np.abs(freqs - fk))
        harmonics.append(mag[idx])

    harmonics = np.array(harmonics, dtype=float)

    fundamental = harmonics[0]
    harmonic_energy = np.nansum(harmonics[1:] ** 2)

    thd_linear = np.sqrt(harmonic_energy) / (fundamental + 1e-12)
    thd_db = 20 * np.log10(thd_linear + 1e-12)

    return harmonics, thd_linear, thd_db


# Fixed test frequency.
# 440 Hz is useful because it is guitar-relevant and has harmonics well below Nyquist.
f0 = 440.0

# Input amplitude sweep.
# This simulates weak picking, medium picking, hard picking, or guitar volume changes.
alphas = np.array([0.05, 0.08, 0.1, 0.15, 0.2, 0.3, 0.4, 0.55, 0.7, 0.85, 1.0, 1.2])

target_thd_linear = []
model_thd_linear = []

target_thd_db = []
model_thd_db = []

for alpha in alphas:
    x = alpha * np.sin(2 * np.pi * f0 * t)

    y_target = target_system(x)
    y_model = model_system(x)

    _, thd_t_lin, thd_t_db = measure_harmonics(y_target, f0, fs)
    _, thd_m_lin, thd_m_db = measure_harmonics(y_model, f0, fs)

    target_thd_linear.append(thd_t_lin)
    model_thd_linear.append(thd_m_lin)

    target_thd_db.append(thd_t_db)
    model_thd_db.append(thd_m_db)

target_thd_linear = np.array(target_thd_linear)
model_thd_linear = np.array(model_thd_linear)

target_thd_db = np.array(target_thd_db)
model_thd_db = np.array(model_thd_db)

# Harmonic Growth Response Error
# Use linear THD for metric because dB is logarithmic.
e_hgr = np.mean(np.abs(target_thd_linear - model_thd_linear))

# Slope-based response error
target_slope = np.diff(target_thd_linear) / np.diff(alphas)
model_slope = np.diff(model_thd_linear) / np.diff(alphas)
e_hgr_slope = np.mean(np.abs(target_slope - model_slope))

# dB curve difference for readability
e_hgr_db = np.mean(np.abs(target_thd_db - model_thd_db))

print(f"E_HGR_linear       = {e_hgr:.6f}")
print(f"E_HGR_slope_linear = {e_hgr_slope:.6f}")
print(f"E_HGR_dB           = {e_hgr_db:.6f} dB")

plt.figure(figsize=(8, 5))
plt.plot(alphas, target_thd_db, marker="o", label="Target system")
plt.plot(alphas, model_thd_db, marker="o", label="Model system")
plt.xlabel("Input gain alpha")
plt.ylabel("THD (dB)")
plt.title("Harmonic Growth Response")
plt.grid(True)
plt.legend()
plt.tight_layout()

out_path = FIG_DIR / "harmonic_growth_response.png"
plt.savefig(out_path, dpi=200)
print(f"Saved figure: {out_path}")

plt.show()

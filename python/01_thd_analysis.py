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
    # Remove initial transient caused by filters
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

    thd = np.sqrt(harmonic_energy) / (fundamental + 1e-12)
    thd_db = 20 * np.log10(thd + 1e-12)

    return harmonics, thd_db


test_freqs = np.array([80, 110, 160, 220, 330, 440, 660, 880, 1200, 1600, 2200, 3200, 4400])
input_amp = 0.4

target_thd = []
model_thd = []

for f0 in test_freqs:
    x = input_amp * np.sin(2 * np.pi * f0 * t)

    y_target = target_system(x)
    y_model = model_system(x)

    _, thd_target = measure_harmonics(y_target, f0, fs)
    _, thd_model = measure_harmonics(y_model, f0, fs)

    target_thd.append(thd_target)
    model_thd.append(thd_model)

target_thd = np.array(target_thd)
model_thd = np.array(model_thd)

thd_error = np.mean(np.abs(target_thd - model_thd))

print(f"Mean THD error = {thd_error:.6f} dB")

plt.figure(figsize=(8, 5))
plt.semilogx(test_freqs, target_thd, marker="o", label="Target system")
plt.semilogx(test_freqs, model_thd, marker="o", label="Model system")
plt.xlabel("Input sine frequency (Hz)")
plt.ylabel("THD (dB)")
plt.title("THD Characteristic with Filtered Nonlinear Systems")
plt.grid(True, which="both")
plt.legend()
plt.tight_layout()

out_path = FIG_DIR / "thd_characteristic_filtered.png"
plt.savefig(out_path, dpi=200)
print(f"Saved figure: {out_path}")

plt.show()

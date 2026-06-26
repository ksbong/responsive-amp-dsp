import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "figures"
FIG_DIR.mkdir(exist_ok=True)

fs = 44100
duration = 2.0
t = np.linspace(0, duration, int(fs * duration), endpoint=False)

# Synthetic guitar-like decaying signal
x = (
    np.sin(2 * np.pi * 110 * t)
    + 0.5 * np.sin(2 * np.pi * 220 * t)
    + 0.25 * np.sin(2 * np.pi * 330 * t)
)

x *= np.exp(-2.5 * t)
x /= np.max(np.abs(x))


def rms(signal: np.ndarray) -> float:
    return float(np.sqrt(np.mean(signal ** 2)))


def target_system(x: np.ndarray) -> np.ndarray:
    # Target: stronger nonlinear saturation
    drive = 4.0
    return np.tanh(drive * x)


def model_system(x: np.ndarray) -> np.ndarray:
    # Model: weaker approximation
    drive = 2.8
    return np.tanh(drive * x)


alphas = np.array([0.1, 0.2, 0.4, 0.6, 0.8, 1.0, 1.2])

target_rms = []
model_rms = []

for alpha in alphas:
    x_alpha = alpha * x

    y_target = target_system(x_alpha)
    y_model = model_system(x_alpha)

    target_rms.append(rms(y_target))
    model_rms.append(rms(y_model))

target_rms = np.array(target_rms)
model_rms = np.array(model_rms)

# Dynamic Gain Response Error
e_dgr = np.mean(np.abs(target_rms - model_rms))

# Slope-based Dynamic Gain Response Error
target_slope = np.diff(target_rms) / np.diff(alphas)
model_slope = np.diff(model_rms) / np.diff(alphas)
e_dgr_slope = np.mean(np.abs(target_slope - model_slope))

print(f"E_DGR       = {e_dgr:.6f}")
print(f"E_DGR_slope = {e_dgr_slope:.6f}")

plt.figure(figsize=(7, 5))
plt.plot(alphas, target_rms, marker="o", label="Target system")
plt.plot(alphas, model_rms, marker="o", label="Model system")
plt.xlabel("Input gain alpha")
plt.ylabel("Output RMS")
plt.title("Dynamic Gain Response")
plt.legend()
plt.grid(True)
plt.tight_layout()

out_path = FIG_DIR / "dynamic_gain_response.png"
plt.savefig(out_path, dpi=200)
print(f"Saved figure: {out_path}")

plt.show()

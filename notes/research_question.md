# Research Question

Can a circuit-informed neural DSP model reproduce nonlinear guitar amp/pedal behavior with lower computational cost and better dynamic response preservation than a purely black-box model?

## Core idea

Instead of modeling the entire amplifier as a black-box neural network, we decompose the system into interpretable DSP blocks:

1. nonlinear clipping stage
2. tone/filter stage
3. small neural residual module
4. cabinet/EQ stage

The final model will be implemented as a real-time Rust audio processor.

## Main evaluation

- waveform error
- spectral/STFT loss
- harmonic distortion profile
- transient response
- envelope response
- dynamic response to input level
- CPU usage
- latency
- memory allocation in audio callback

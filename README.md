# Tube Oxide

Circuit-informed Neural DSP project for response-preserving guitar amp simulation.

## Core idea

This project aims to model nonlinear guitar amp/effect behavior using:

- circuit-informed DSP blocks
- neural residual modeling
- responsiveness preservation metrics
- real-time Rust implementation

## First target

Before building a full amp simulator, we define and test responsiveness metrics.

The first metric is Dynamic Gain Response Error.

Input gain alpha is varied, and the output RMS response of a target nonlinear system and a model system are compared.

## MVP

- generate or load clean guitar signal
- apply nonlinear target system
- apply simpler model system
- compute dynamic gain response curves
- visualize responsiveness error

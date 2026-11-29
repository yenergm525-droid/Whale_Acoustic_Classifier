# Whale Species Classification Through Acoustic Signal Processing

## Overview

Developed a Python-based audio signal processing pipeline to analyze and distinguish vocalizations from three whale species: sperm whales, humpback whales, and blue whales.

The project uses acoustic feature extraction and signal analysis techniques to characterize whale vocalizations and evaluate similarities between species.

## Technical Approach

- **Audio Preprocessing:** Normalized audio recordings and optimized sample rates up to 65 kHz to minimize aliasing and unwanted noise.
- **Feature Extraction:** Extracted 20 Mel-Frequency Cepstral Coefficients (MFCCs), power spectral density (PSD), and spectral characteristics.
- **Signal Analysis:** Generated spectrograms and analyzed frequency-domain characteristics of whale vocalizations.
- **Classification:** Applied Euclidean distance and Kullback-Leibler divergence to compare extracted acoustic features.

## Technologies & Tools

- Python
- NumPy
- SciPy
- Librosa
- Matplotlib
- Digital Signal Processing (DSP)

## Project Documentation

The complete technical report, including methodology, analysis, and results, is available in the `Report/` directory.

## My Contributions

Designed and implemented the audio preprocessing and feature extraction pipeline, performed acoustic signal analysis, and evaluated similarity measures across whale vocalizations.

## Future Improvements

- Expand the dataset with additional recordings.
- Evaluate alternative classification algorithms.
- Improve classification accuracy through feature selection and model optimization.

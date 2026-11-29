# Whale Species Classification Through Acoustic Signal Processing

**Python | Digital Signal Processing | Feature Extraction | Acoustic Analysis**

Developed an automated whale species classification system using digital signal processing techniques to analyze and distinguish vocalizations from **Sperm Whales, Humpback Whales, and Blue Whales**.

The system extracts acoustic features from audio recordings and compares unknown vocalizations against a reference database using statistical similarity metrics.

---

## Project Overview

The objective of this project was to develop a signal-processing pipeline capable of identifying an unknown whale vocalization by analyzing its acoustic characteristics.

A database of 12 recordings (4 per species) was used to extract and compare frequency-domain and cepstral features. Multiple similarity metrics were evaluated to determine which species most closely matched an unknown input recording.

**The system successfully identified a test recording as a Blue Whale**, matching its known species identity.

## Technical Approach

### 1. Audio Preprocessing

- Normalized audio recordings to a range of -1 to 1 to account for differences in recording amplitude.
- Resampled audio to 65 kHz to capture frequencies up to 30 kHz while providing margin above the Nyquist requirement.
- Applied a low-pass filter at 30 kHz to limit unwanted higher-frequency content.
- Accounted for Blue Whale's infrasonic vocalizations by analyzing recordings sped up by a factor of 8.

### 2. Feature Extraction

Three acoustic representations were implemented to characterize differences between whale vocalizations.

| Technique | Purpose |
|---|---|
| Magnitude Spectrum | Analyzed frequency-domain amplitude characteristics using Fourier analysis. |
| Power Spectral Density (PSD) | Examined the distribution of signal power across frequency. |
| Mel-Frequency Cepstral Coefficients (MFCCs) | Extracted cepstral features to characterize acoustic patterns. |

**MFCC Configuration:**
- 20 cepstral coefficients.
- Mel filter bank for perceptually scaled frequency analysis.
- Logarithmic scaling and Discrete Cosine Transform (DCT).

### 3. Signal Analysis

Recordings were segmented into frames of 4,096 samples with 50% overlap.

This provided a frequency resolution of approximately 15.8 Hz at a 65 kHz sampling frequency.

Spectrograms, magnitude responses, PSD distributions, and MFCC plots were generated to visualize and evaluate differences between species.

### 4. Similarity Analysis & Classification

Two distance-based comparison techniques were implemented:

- **Kullback-Leibler (KL) Divergence:** Used to compare normalized magnitude and PSD distributions, evaluating how closely the unknown recording's frequency characteristics matched the reference recordings.
- **Euclidean Distance:** Used to compare MFCC feature vectors, with normalized scores to provide an interpretable similarity measure.

The resulting comparison scores were combined to evaluate the closest species match.

---

## Classification Results

An unknown whale recording was evaluated against all three reference species.

**Final Classification: Blue Whale**

| Comparison Method | Blue Whale Score | Identified Species |
|---|---:|---|
| Euclidean Distance | 49.189% | Blue Whale |
| KL Divergence | 57.884% | Blue Whale |

Both scoring approaches identified the unknown recording as a Blue Whale, consistent with its known identity.

These results demonstrate the feasibility of using multiple acoustic features and similarity metrics for species identification within the tested dataset.

---

## Technologies & Engineering Concepts

**Programming & Tools**
- Python
- NumPy / SciPy
- Audio Signal Processing
- Data Visualization

**Electrical Engineering Concepts**
- Digital Signal Processing (DSP)
- Fourier Transform
- Frequency-Domain Analysis
- Power Spectral Density
- Mel-Frequency Cepstral Coefficients
- Statistical Distance Metrics
- Sampling Theory and Nyquist Criterion

---

## Project Documentation

The complete technical report includes the mathematical foundations, signal-processing methodology, spectrograms, feature comparisons, and classification results.

[**View Full Technical Report (PDF)**](Report/Whale_Species_Analyzer.pdf)

---

## Future Improvements

- Expand the reference dataset to include more recordings per species.
- Evaluate classification performance across a larger set of unknown recordings.
- Investigate additional acoustic features and feature-weighting techniques.
- Explore alternative classification algorithms to improve robustness and generalization.

---

**Project:** ECE 3171 – Analog and Discrete Signals and Systems  
**Semester:** Winter 2025–2026

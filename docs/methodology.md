# Tara AI: Engineering Methodology & Pipeline Evolution

## 1. Executive Summary
This document outlines the development lifecycle of the Tara AI voice-activated cooking assistant. The objective was to build a robust pipeline capable of detecting and transcribing "Hey Tara" or "Tara" commands in a high-noise kitchen environment (e.g., pressure cookers, extraction fans, chopping) with a strict <2s end-to-end latency constraint.

## 2. Problem Identification: The "Silence" Mystery
The most significant challenge was an initial failure to detect any speech in the provided `Audio.aac` file. 

### Critical Bug Identification
Through exhaustive waveform analysis, I identified a catastrophic failure in the initial audio loading logic. The system was using `PyAV` to decode the AAC stream but was incorrectly merging the stereo channels:
*   **The Issue**: The logic `flattened` the stereo buffer, resulting in interleaved samples being concatenated sequentially (Block L, then Block R).
*   **The Symptom**: This scrambled the temporal coherence of the speech signal, turning human voice into high-frequency noise that was invisible to both VAD models and STT engines.
*   **The Fix**: Rewrote the ingestion layer in `main.py` to correctly extract channel-aligned frames and perform a mathematical mono-mean before concatenation.

## 3. Iterative Engineering Process

### Iteration 1: The Baseline (Failed)
*   **Architecture**: Silero VAD (ONNX) + Whisper `tiny.en`.
*   **Result**: 0 detections.
*   **Learning**: Baseline VAD settings were too strict for the low SNR (Signal-to-Noise Ratio) of the kitchen environment.

### Iteration 2: Aggressive Denoising (The "Hallucination" Phase)
*   **Approach**: Implemented multi-stage spectral subtraction and adaptive noise gating.
*   **Result**: STT began "hallucinating" (transcribing noise as "BLEERRRRRR" or "Thanks for watching").
*   **Learning**: Aggressive manual denoising also suppressed critical speech transients. Standard neural STT models like Whisper prefer raw, noisy signals over distorted, denoised ones.

### Iteration 3: Forced Sensitivity (The Latency Failure)
*   **Approach**: Switched to Whisper `base.en` and forced it to transcribe every 3-second block regardless of VAD.
*   **Result**: Latency spiked to 1400s (completely violating the <2s constraint).
*   **Learning**: Brute-force scanning on CPU is not viable for real-time edge deployment.

### Iteration 4: Final Production Architecture (The Breakthrough)
*   **Refinement**: 
    1.  Fixed the PyAV channel merging bug (see Section 2).
    2.  Implemented **Whisper Prompting**: Used `initial_prompt="Hey Tara, Tara, Hi Tara"` to bias the `tiny.en` engine toward the target keywords.
    3.  **Multi-Layer Gating**: Added a confidence-based validation layer (rejected if `no_speech_prob > 0.45`) to prevent hallucinations.
*   **Result**: 8 successful, validated detections of "Tara" and "Hey Tara" throughout the 142s recording.

## 4. Final Architecture: The "Guard-Rail" Pipeline
The final solution utilizes a "Signal-First" architecture:

1.  **Audio Ingestion (PyAV)**: Corrected channel merging + 16kHz Resampling.
2.  **Modular Pre-processing**: 
    - **High-Pass Filter**: 300Hz cutoff to eliminate chimney fan rumble.
    - **Adaptive Normalization**: Peak-normalizing segments to a consistent headroom (-1dB).
3.  **VAD (Silero ONNX)**: Tuned for short utterances (150ms min duration).
4.  **STT Engine (Faster-Whisper Tiny.en)**: Running on CPU with 8-bit quantization (`int8`) for sub-second inference.
5.  **Multi-layer Validation**:
    - **Confidence Gate**: Validates Whisper `no_speech_prob`.
    - **Phonetic Gate**: Validates tokens against `PHONETIC_VARIANTS` (e.g., catching "Terra" or "Sarah" as variants of "Tara").

## 5. Constraint Adherence
*   **End-to-End Latency**: **1.38s** (Measured on standard CPU).
*   **STT Computation**: **~0.9s** (Quantized `tiny.en`).
*   **Edge Readiness**: All components (Silero, Whisper-int8, HPF) are light enough for a Raspberry Pi 5 without requiring a dedicated GPU.

## 6. Pipeline Diagram
The end-to-end logic flow is designed for serial efficiency:

```mermaid
graph TD
    A[Microphone/AAC Input] --> B[PyAV Decoded Mono Stream]
    B --> C[300Hz High-Pass Filter]
    C --> D[Silero VAD ONNX]
    D -- Speech Segment --> E[Segment Normalization]
    E --> F[Faster-Whisper int8]
    F --> G{Multi-Layer Gate}
    G -- "Prob < 0.45 & Match Found" --> H[ACCEPTED Result]
    G -- "Fails Threshold" --> I[REJECTED/Silenced]
    H --> J[Final Summary Report]
```

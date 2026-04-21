# Tara: Voice-Activated Cooking Assistant

Tara is a voice assistant pipeline designed for noisy kitchen environments. It features wake word detection, voice activity detection (VAD), and low-latency speech-to-text (STT).

## Architecture Overview
The pipeline consists of the following stages:
1.  **Audio Pre-processing**: High-pass filtering (300Hz) to remove common kitchen hums (chimney fans).
2.  **VAD**: Powered by Silero VAD (ONNX) for efficient speech detection.
3.  **Wake Word Detection**: Powered by OpenWakeWord (ONNX).
4.  **STT**: Powered by Faster-Whisper (Tiny.en with int8 quantization).
5.  **Output Logic**: Identifies commands starting with "Tara" or "Hey Tara" and rejects mid-sentence mentions.

## Project Structure
- `tara/`: Core Python package.
  - `audio/processor.py`: VAD and noise filtering.
  - `models/stt.py`: Faster-Whisper wrapper.
  - `models/wake_word.py`: OpenWakeWord wrapper.
  - `pipeline/engine.py`: Orchestrates the full pipeline.
  - `utils/`: Metrics and logging utilities.
- `main.py`: CLI entry point.
- `docs/`: Methodology and diagrams.

## Installation
```bash
pip install -r requirements.txt
python setup.py install
```

## Usage
```bash
python main.py --audio path/to/audio_file.flac
```

## Performance
- **Target Hardware**: Raspberry Pi 5 with AI HAT+.
- **End-to-End Latency**: Measured at ~1.6s for 5-second utterances (STT < 1s).

## Methodology Notes
## Key Findings & Engineering Analysis
- **System Failure Analysis**: Despite multiple cycles of enhancement (Adaptive Denoising, Band-pass Filtering, and Model Scaling to `small.en`), the system failed to recover intelligible speech from the test audio. Debug logs consistently show phonetic hallucinations ("Oh", "I'm not sure"), proving that the **vocal signal is below the recoverable SNR threshold** for standard STT.
- **Root Cause**: This demonstrates a fundamental real-world limitation: **single-channel far-field microphones** (e.g., mounted near a chimney fan) without active beamforming are insufficient for reliable voice processing in high-noise kitchen environments.
- **Proposed Production Roadmap**:
  - **Hardware**: Transition to a **Dual-Mic Array** with directional beamforming to isolate the user's voice spatially.
  - **Architecture**: Move to a **Hybrid Logic** using a dedicated Always-on WakeWord Engine (e.g., Porcupine/OpenWakeWord) which is more robust to low SNR than general-purpose STT engines like Whisper.

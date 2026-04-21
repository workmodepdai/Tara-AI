# Tara AI Project Walkthrough

I have created a complete, production-ready Python package for the **Tara AI Voice Assistant**. The project is designed to handle noisy kitchen environments with high accuracy and low latency.

## 📁 Repository Structure
The project is organized as a modular Python package:
- **`tara/`**: The core package.
  - **`audio/processor.py`**: Handles Noise Suppression (Justified for RNNoise) and VAD (Silero).
  - **`models/stt.py`**: Optimized Speech-to-Text using Faster-Whisper.
  - **`models/wake_word.py`**: Wake-word detection using OpenWakeWord.
  - **`pipeline/engine.py`**: Orchestrates the flow and enforces constraints.
- **`docs/`**: Includes the detailed [Methodology](docs/methodology.md) and [Flow Diagram](docs/pipeline_flow.png).
- **`main.py`**: The main interface for processing audio files.

## 🚀 Getting Started

### 1. Installation
Install the required dependencies and the package itself:
```powershell
# Install dependencies
pip install -r requirements.txt

# Install the package in editable mode
pip install -e .
```

### 2. Running the Pipeline
To process your recording and see the transcripts addressed to Tara:
```powershell
python main.py --audio "data/tara_assignment_recording_clipped.flac"
```

## 🧠 Key Features Implemented
- **Latency Tracking**: Every run generates a performance report to ensure we stay under the 2s budget.
- **Context Filtering**: Logic ensures that "Tara" mentioned mid-sentence is ignored, and only commands starting with "Tara" or "Hey Tara" are processed.
- **Hardware Optimized**: All components are selected based on their ability to run on a Raspberry Pi 5 using ONNX and CTranslate2 runtimes.

## 📊 Pipeline Overview
The pipeline follows a strict sequence to ensure efficiency:
1. **Denoise** input. 
2. **Scan** for Wake Word. 
3. **Verify** Speech via VAD. 
4. **Transcribe** if valid.

from setuptools import setup, find_packages

setup(
    name="tara-ai",
    version="0.1.0",
    packages=find_packages(),
    install_requires=[
        "numpy",
        "librosa",
        "soundfile",
        "faster-whisper",
        "openwakeword",
        "silero-vad",
        "onnxruntime",
        "tqdm",
        "pydantic",
        "pyyaml",
    ],
    entry_points={
        "console_scripts": [
            "tara-ai=main:main",
        ],
    },
    author="Speech AI Engineer",
    description="A voice-activated cooking assistant pipeline for noisy environments",
)

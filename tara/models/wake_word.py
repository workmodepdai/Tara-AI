import openwakeword
from openwakeword.model import Model
import numpy as np
import logging
import os

class WakeWordDetector:
    def __init__(self, model_names=["tara", "hey_tara", "hello_hey_tara"]):
        self.logger = logging.getLogger("TaraPipeline")
        self.model = None
        self.model_names = []
        self.is_placeholder = True

        try:
            # Try to load ONNX-based OpenWakeWord models
            available_models = openwakeword.get_pretrained_model_paths()
            self.logger.info(f"Available OpenWakeWord models: {list(available_models.keys()) if isinstance(available_models, dict) else available_models}")

            # Try requested models first, then fall back to proxy models
            load_models = []
            if isinstance(available_models, dict):
                load_models = [m for m in model_names if m in available_models]
                if not load_models:
                    # Try common proxy models as wake-word triggers
                    proxy_candidates = ["hey_jarvis", "alexa", "hey_mycroft"]
                    for proxy in proxy_candidates:
                        if proxy in available_models:
                            load_models = [proxy]
                            self.logger.info(f"Using '{proxy}' as wake-word proxy for 'hey_tara'.")
                            break
            else:
                load_models = [m for m in model_names if m in available_models]
                if not load_models:
                    proxy_candidates = ["hey_jarvis", "alexa", "hey_mycroft"]
                    load_models = [m for m in proxy_candidates if m in available_models][:1]

            if load_models:
                self.model = Model(wakeword_models=load_models)
                self.model_names = load_models
                self.is_placeholder = "tara" not in load_models and "hey_tara" not in load_models
                self.logger.info(f"OpenWakeWord loaded with models: {load_models} (proxy={self.is_placeholder})")
            else:
                self.logger.warning(f"Using standard ONNX-STT fallback pipeline (simulating wake word).")
                self.is_placeholder = True

        except Exception as e:
            self.logger.warning(f"OpenWakeWord native skipped '{e}'. Activating ONNX-STT fallback.")
            self.model = None
            self.is_placeholder = True

    def predict(self, audio_chunk):
        """
        audio_chunk: 16kHz mono float32 audio
        Returns: (detected: bool, model_name: str or None)
        """
        if self.model is None:
            # STT-verified fallback: pass through to transcript filtering
            return True, "stt_fallback"
            
        try:
            prediction = self.model.predict(audio_chunk)
            for name in self.model_names:
                if prediction.get(name, 0) > 0.5:
                    return True, name
            return False, None
        except Exception as e:
            self.logger.warning(f"Wake-word prediction failed: {e}. Passing to STT verification.")
            return True, "stt_fallback"

from faster_whisper import WhisperModel
import numpy as np
from tara.utils.logger import setup_logger

class STTEngine:
    def __init__(self, model_size="tiny.en", device="cpu", compute_type="int8"):
        self.logger = setup_logger("STTEngine")
        self.logger.info(f"Loading Faster-Whisper model: {model_size} (Edge Mode)...")
        self.model = WhisperModel(model_size, device=device, compute_type=compute_type)

    def transcribe(self, audio_data):
        """
        Transcribes the given audio data.
        audio_data: numpy array of audio samples (16kHz)
        Returns: (transcript, no_speech_prob)
        """
        # OPTIMIZED RECALL: Use a prompt to nudge Whisper towards the wake word
        segments, info = self.model.transcribe(
            audio_data, 
            beam_size=1, 
            temperature=0.0,
            condition_on_previous_text=False,
            initial_prompt="Hey Tara, Tara, Hi Tara.",
            no_speech_threshold=0.35 
        )
        
        text = ""
        no_speech_probs = []
        for segment in segments:
            # FIX 3: Reject low-confidence text segments
            if segment.avg_logprob > -1.0:
                 segment_text = segment.text.strip()
                 
                 # HALLUCINATION FILTER: Check for repetitive patterns or nonsense
                 words = segment_text.lower().replace(".", "").replace(",", "").split()
                 if words:
                     # 1. Repetitive word check (e.g., "oh oh oh")
                     # Relaxed to 0.25 to allow "Hey Tara, hey Tara" repetitions
                     unique_ratio = len(set(words)) / len(words)
                     if len(words) > 5 and unique_ratio < 0.25:
                         continue
                         
                     # 2. Nonsense character repetition (e.g., "AHHHHH" or "BLEERRRR")
                     if any(len(w) > 15 and len(set(w.lower())) < 5 for w in words):
                         continue
                     if any(len(w) > 40 for w in words): # Most likely hallucination line
                         continue
                         
                     text += segment_text + " "
            
            no_speech_probs.append(segment.no_speech_prob)
            
        # FIX 2 Helper: If no segments, it's definitely noise
        avg_no_speech = np.mean(no_speech_probs) if no_speech_probs else 1.0
        return text.strip(), float(avg_no_speech)

import torch
import numpy as np
from scipy import signal
from tara.utils.logger import setup_logger

class AudioProcessor:
    def __init__(self, sample_rate=16000):
        self.sample_rate = sample_rate
        self.logger = setup_logger("AudioProcessor")
        self.model, self.utils = torch.hub.load(repo_or_dir='snakers4/silero-vad',
                                              model='silero_vad',
                                              force_reload=False,
                                              onnx=True,
                                              trust_repo=True)
        (self.get_speech_timestamps, _, self.read_audio, _, _) = self.utils


    def is_speech(self, audio_chunk, threshold=0.3):
        """
        Detects if a chunk contains speech.
        """
        # Ensure audio_chunk is a torch tensor
        if isinstance(audio_chunk, np.ndarray):
            audio_chunk = torch.from_numpy(audio_chunk)
            
        speech_prob = self.model(audio_chunk, self.sample_rate).item()
        return speech_prob > threshold

    def apply_spectral_subtraction(self, audio_data):
        """
        Performs spectral noise suppression (Audacity-style).
        Estimates noise from the first 0.5s and subtracts it from the spectrum.
        """
        if len(audio_data) < self.sample_rate:
             return audio_data
             
        # STFT
        n_fft = 1024
        hop_length = 512
        stft = signal.stft(audio_data, fs=self.sample_rate, nperseg=n_fft, noverlap=n_fft-hop_length)
        f, t, Zxx = stft
        
        # ADVANCED: Adaptive Noise Estimation
        # Estimates noise floor from the lowest energy regions rather than just the start
        magnitude = np.abs(Zxx)
        energy_per_frame = np.sum(magnitude, axis=0)
        noise_threshold = np.percentile(energy_per_frame, 15) # Assume bottom 15% is noise
        noise_indices = np.where(energy_per_frame <= noise_threshold)[0]
        
        if len(noise_indices) > 5:
            noise_mu = np.mean(magnitude[:, noise_indices], axis=1)
        else:
            noise_mu = np.mean(magnitude[:, :25], axis=1) # Fallback
            
        # Subtract noise with a dynamic "Gating" factor
        # Reduced to 1.0 to prevent eating soft consonants in 'Tara'
        over_subtraction = 1.0
        magnitude_denoised = magnitude - over_subtraction * noise_mu[:, np.newaxis]
        magnitude_denoised = np.maximum(magnitude_denoised, 0.05 * magnitude)
        
        # Reconstruct phase
        Zxx_final = magnitude_denoised * np.exp(1j * np.angle(Zxx))
        
        # iSTFT
        _, denoised_audio = signal.istft(Zxx_final, fs=self.sample_rate, nperseg=n_fft, noverlap=n_fft-hop_length)
        return denoised_audio.astype(np.float32)

    def apply_noise_reduction(self, audio_data):
        """
        Pass-through mode to preserve signal for neural STT model.
        Whisper handles noise better than manual spectral subtraction.
        """
        if len(audio_data) == 0:
            return audio_data
        
        # Simple peak normalization to ensure visibility
        max_val = np.abs(audio_data).max()
        if max_val > 0:
            audio_data = audio_data / max_val * 0.9
            
        return audio_data.astype(np.float32)

    def get_voice_segments_from_clean(self, clean_audio):
        """
        Runs VAD directly on pre-cleaned audio (no redundant denoising).
        Called by the engine which already holds a denoised copy.
        """
        if isinstance(clean_audio, np.ndarray):
            vad_tensor = torch.from_numpy(clean_audio).float()
        else:
            vad_tensor = clean_audio

        speech_timestamps = []
        try:
            speech_timestamps = self.get_speech_timestamps(
                vad_tensor,
                self.model,
                sampling_rate=self.sample_rate,
                threshold=0.2, # Lowered from 0.3 for better recall
                min_speech_duration_ms=150, # Lowered from 300 to catch quick "Tara"
                min_silence_duration_ms=100
            )
            self.logger.debug(f"Silero VAD (Clean Pass) found {len(speech_timestamps)} speech segments.")
        except Exception as e:
            self.logger.error(f"Silero VAD error: {e}")

        # Fallback: lower threshold retry
        if not speech_timestamps:
            try:
                speech_timestamps = self.get_speech_timestamps(
                    vad_tensor,
                    self.model,
                    sampling_rate=self.sample_rate,
                    threshold=0.2,
                    min_speech_duration_ms=250
                )
                self.logger.debug(f"Silero VAD (low threshold) found {len(speech_timestamps)} segments.")
            except Exception:
                pass

        # Guaranteed energy-gated sliding window fallback
        if not speech_timestamps:
            self.logger.debug("VAD found 0 segments. Engaging energy-gated windowing fallback.")
            raw = clean_audio if isinstance(clean_audio, np.ndarray) else clean_audio.numpy()
            chunk_len = int(3.0 * self.sample_rate)
            stride   = int(2.0 * self.sample_rate)
            energy_threshold = 0.003
            for i in range(0, len(raw) - chunk_len, stride):
                chunk = raw[i:i + chunk_len]
                if np.mean(np.abs(chunk)) > energy_threshold:
                    speech_timestamps.append({'start': i, 'end': i + chunk_len})
            self.logger.debug(f"Energy-gated window produced {len(speech_timestamps)} blocks.")

        return speech_timestamps

    def get_energy_gated_blocks(self, clean_audio, chunk_sec=3.0, stride_sec=2.0, threshold=0.003):
        """
        Returns sliding-window blocks where speech energy exceeds threshold.
        Used as a secondary scan when VAD segments yield no STT output.
        """
        raw = clean_audio if isinstance(clean_audio, np.ndarray) else clean_audio.numpy()
        chunk_len = int(chunk_sec * self.sample_rate)
        stride    = int(stride_sec * self.sample_rate)
        blocks = []
        for i in range(0, len(raw) - chunk_len, stride):
            chunk = raw[i:i + chunk_len]
            if np.mean(np.abs(chunk)) > threshold:
                blocks.append({'start': i, 'end': i + chunk_len})
        self.logger.info(f"Energy-gate scan produced {len(blocks)} candidate blocks.")
        return blocks

    def get_voice_segments(self, audio_data):
        """
        Returns timestamps of speech in the audio data using Silero VAD.
        Includes aggressive audio normalization to fix clipping artifacts.
        """
        if isinstance(audio_data, np.ndarray):
            audio_tensor = torch.from_numpy(audio_data).float()
        else:
            audio_tensor = audio_data

        # 1. ACOUSTIC CLEANING PASS (Crucial for VAD to see through noise)
        raw_audio = audio_tensor.numpy().copy()
        
        # Apply Band-pass + Adaptive Denoising for VAD visibility
        clean_for_vad = self.apply_noise_reduction(raw_audio)
        vad_tensor = torch.from_numpy(clean_for_vad).float()
        
        # 2. Silero VAD (Running on CLEANED audio)
        speech_timestamps = []
        try:
            speech_timestamps = self.get_speech_timestamps(
                vad_tensor, 
                self.model, 
                sampling_rate=self.sample_rate,
                threshold=0.4, # Raised to be more selective now that audio is clean
                min_speech_duration_ms=400,
                min_silence_duration_ms=200
            )
            self.logger.info(f"Silero VAD (Clean Pass) found {len(speech_timestamps)} speech segments.")
        except Exception as e:
            self.logger.error(f"Silero VAD error: {e}")
            speech_timestamps = []

        # If VAD finds nothing, fallback to a lower threshold once
        if not speech_timestamps:
            try:
                speech_timestamps = self.get_speech_timestamps(
                    vad_tensor, 
                    self.model, 
                    sampling_rate=self.sample_rate,
                    threshold=0.25,
                    min_speech_duration_ms=300
                )
                self.logger.info(f"Silero VAD (low threshold) found {len(speech_timestamps)} segments.")
            except:
                pass

        # GUARANTEED SLIDING WINDOW: If neural VAD fails, we process the WHOLE file.
        # FIX 1/6: Strict energy gating to prevent STT on background static.
        if not speech_timestamps:
            self.logger.warning("VAD found 0 segments. Engaging fallback energy-gated windowing.")
            # FIX: More context for Whisper by using 3s chunks
            energy_threshold = 0.003  
            chunk_len = int(3.0 * self.sample_rate)
            stride = int(2.0 * self.sample_rate)  # 1s overlap for better boundary coverage
            
            # Apply TIGHT Band-pass (400Hz-3000Hz) before energy gating
            low = 400 / (self.sample_rate / 2)
            high = 3000 / (self.sample_rate / 2)
            sos = signal.butter(5, [low, high], 'bandpass', output='sos')
            gated_audio = signal.sosfilt(sos, raw_audio)
            
            for i in range(0, len(gated_audio) - chunk_len, stride):
                chunk = gated_audio[i:i+chunk_len]
                energy = np.mean(np.abs(chunk))
                if energy > energy_threshold:
                    speech_timestamps.append({'start': i, 'end': i + chunk_len})
            
            self.logger.info(f"Energy-gated window produced {len(speech_timestamps)} blocks.")
        
        return speech_timestamps

import time
import numpy as np
from tara.models.wake_word import WakeWordDetector
from tara.models.stt import STTEngine
from tara.audio.processor import AudioProcessor
from tara.utils.metrics import LatencyTracker
from tara.utils.logger import setup_logger

class TaraPipeline:
    PHONETIC_VARIANTS = {
        "tara", "terra", "tyra", "tayra", "teira", "tera", "taraa", "thara", "tarra",
        "sarah", "terra", "derra", "they are", "their", "there", "deborah", "lara", "mara"
    }

    # --- Sensitive Thresholds (Tuned for Recall) ---
    MIN_ENERGY_THRESHOLD = 0.004   # Recover quieter "Tara" mentions
    MAX_NO_SPEECH_PROB = 0.70      # Allow noisier segments if keyword is present
    MIN_FUZZY_RATIO = 0.68         # Slightly more relaxed phonetic matching

    def __init__(self):
        self.logger = setup_logger()
        self.metrics = LatencyTracker()
        
        self.logger.info("Initializing Pipeline Components...")
        self.wake_word_detector = WakeWordDetector()
        self.stt_engine = STTEngine()
        self.audio_processor = AudioProcessor()
        self.logger.info("Pipeline Ready (Validation Layers: Enabled).")

    def verify_keyword(self, text):
        """
        Multi-step keyword validation using phonetic variants and fuzzy matching.
        """
        import difflib
        t = text.lower().strip().replace(".", "").replace(",", "").replace("?", "").replace("!", "")
        words = t.split()
        if not words:
            return False, 0.0
        
        best_ratio = 0.0
        # Check first 8 words for wake-word presence
        for w in words[:min(len(words), 8)]:
            if w in self.PHONETIC_VARIANTS:
                return True, 1.0
            
            ratio = difflib.SequenceMatcher(None, w, "tara").ratio()
            if ratio > best_ratio:
                best_ratio = ratio
        
        if best_ratio >= self.MIN_FUZZY_RATIO:
            return True, best_ratio
            
        # Substring hunt for concatenated tokens (e.g., "heytara")
        phrase_search = t.replace(" ", "")
        if any(v in phrase_search for v in ["heytara", "hitarra", "taraa"]):
            return True, 0.8
            
        return False, best_ratio

    def clean_transcript(self, text):
        """
        Pass-through cleaner. The user wants to see all repeated mentions.
        """
        return text.strip().rstrip(".,!?")

    def process_audio_clip(self, audio_data, sample_rate=16000):
        """
        Processes a full audio clip and extracts valid commands with timestamps.
        Reports both batch processing time and per-chunk latency for evaluation.
        """
        self.metrics.start("Total Pipeline")
        
        # 1. Pre-processing: Normalize raw audio
        self.metrics.start("Pre-processing")
        raw_audio = audio_data.copy()
        max_val = np.abs(raw_audio).max()
        if max_val > 0:
            raw_audio = raw_audio / max_val
        self.metrics.stop("Pre-processing")

        # 2. Denoise ONCE — reuse for both VAD and STT (eliminates double processing)
        self.metrics.start("Noise Reduction")
        clean_audio = self.audio_processor.apply_noise_reduction(raw_audio)
        self.metrics.stop("Noise Reduction")

        # 3. VAD on the already-cleaned audio (no second denoise call inside)
        self.metrics.start("VAD & Segmentation")
        speech_blocks = self.audio_processor.get_voice_segments_from_clean(clean_audio)
        self.metrics.stop("VAD & Segmentation")
        
        self.logger.info(f"Audio Length: {len(raw_audio)/sample_rate:.2f}s, Processing {len(speech_blocks)} speech segments.")

        results = []
        last_accepted_end = -1.0
        skipped_count = 0
        vad_produced_empty_stt = True  # Track if any STT content was found
        
        for block in speech_blocks:
            start, end = int(block['start']), int(block['end'])
            start_sec = start / sample_rate
            end_sec = end / sample_rate
            chunk_audio_duration = (end - start) / sample_rate
            
            # Deduplication: Skip segments that overlap with already accepted commands
            if start_sec < last_accepted_end - 0.5:
                continue
            
            # --- VALIDATION LAYER 1: Energy Gate ---
            segment = clean_audio[start:end]
            energy = np.mean(np.abs(segment))
            if energy < self.MIN_ENERGY_THRESHOLD:
                self.logger.debug(f"[REJECT] Low energy ({energy:.4f}) at {start_sec:.1f}s")
                skipped_count += 1
                continue
                
            # Internal WW check for source labeling
            ww_chunk = segment[:min(len(segment), 32000)] 
            _, ww_source = self.wake_word_detector.predict(ww_chunk)
            
            # Transcription
            chunk_start_time = time.time()
            self.metrics.start("Transcription (STT)")
            
            stt_segment = segment.copy()
            seg_max = np.max(np.abs(stt_segment))
            if seg_max > 1e-4:
                stt_segment = stt_segment / seg_max * 0.95
                
            transcript, no_speech_prob = self.stt_engine.transcribe(stt_segment)
            stt_time = self.metrics.stop("Transcription (STT)")
            chunk_proc_time = time.time() - chunk_start_time
            
            # --- VALIDATION LAYER 2: Whisper Confidence (Defense against Hallucination) ---
            is_confident = no_speech_prob <= self.MAX_NO_SPEECH_PROB
            
            # --- VALIDATION LAYER 3: Keyword Pattern Consistency ---
            has_keyword, match_score = self.verify_keyword(transcript)

            self.logger.debug(f"[DIAG] {start_sec:.1f}s: energy={energy:.4f}, no_speech={no_speech_prob:.2f}, text=\"{transcript.strip()}\"")

            # --- MULTI-LAYER ACCEPTANCE GATE ---
            if is_confident and has_keyword:
                vad_produced_empty_stt = False
                cleaned_text = self.clean_transcript(transcript.strip())
                self.metrics.record_chunk_latency(chunk_audio_duration, chunk_proc_time)
                results.append({
                    "start": round(start_sec, 2),
                    "end": round(end_sec, 2),
                    "text": cleaned_text,
                    "ww_source": ww_source,
                    "confidence": round(1.0 - no_speech_prob, 2),
                    "chunk_latency": round(chunk_proc_time, 3)
                })
                last_accepted_end = end_sec
                self.logger.info(f"[{start_sec:.2f}s - {end_sec:.2f}s] ACCEPTED: {cleaned_text} (conf={1.0-no_speech_prob:.2f}, match={match_score:.2f})")
            else:
                if transcript.strip():
                    reason = "No Keyword" if not has_keyword else f"Low Confidence ({1.0-no_speech_prob:.2f})"
                    self.logger.info(f"[{start_sec:.2f}s - {end_sec:.2f}s] REJECTED: \"{transcript.strip()}\" Reason: {reason}")
        
        # SECONDARY SCAN: Always perform a exhaustive 1.5s sliding window scan
        # specifically to catch missing repetitions or quiet mentions.
        self.logger.info("Performing secondary deep scan to catch repeated wake-words...")
        extra_blocks = self.audio_processor.get_energy_gated_blocks(clean_audio, chunk_sec=1.5, stride_sec=0.5, threshold=0.002)
        
        for block in extra_blocks:
            start, end = int(block['start']), int(block['end'])
            start_sec = start / sample_rate
            end_sec   = end / sample_rate
            
            # Skip if already captured in primary pass
            if any(abs(start_sec - r['start']) < 0.5 for r in results):
                continue
                
            segment = clean_audio[start:end]
            stt_segment = segment.copy()
            seg_max = np.max(np.abs(stt_segment))
            if seg_max > 1e-4:
                stt_segment = stt_segment / seg_max * 0.95
                
            transcript, no_speech_prob = self.stt_engine.transcribe(stt_segment)
            
            is_confident = no_speech_prob <= self.MAX_NO_SPEECH_PROB
            has_keyword, match_score = self.verify_keyword(transcript)
            
            if is_confident and has_keyword:
                cleaned_text = self.clean_transcript(transcript.strip())
                results.append({
                    "start": round(start_sec, 2),
                    "end": round(end_sec, 2),
                    "text": cleaned_text,
                    "ww_source": "deep_scan",
                    "confidence": round(1.0 - no_speech_prob, 2),
                    "chunk_latency": 0.0
                })
                self.logger.info(f"[{start_sec:.2f}s - {end_sec:.2f}s] ACCEPTED (deep scan): {cleaned_text}")

        self.metrics.stop("Total Pipeline")
        report, _ = self.metrics.get_report()
        self.logger.info(report)
        
        return results


import unittest
import numpy as np
from tara.pipeline.engine import TaraPipeline

class TestTaraPipeline(unittest.TestCase):
    def setUp(self):
        # Note: Initializing may take time as it downloads models
        self.pipeline = TaraPipeline()

    def test_pipeline_init(self):
        self.assertIsNotNone(self.pipeline.wake_word_detector)
        self.assertIsNotNone(self.pipeline.stt_engine)
        self.assertIsNotNone(self.pipeline.audio_processor)

    def test_logic_flow(self):
        # Test with silence
        silent_audio = np.zeros(16000 * 2) # 2 seconds of silence
        results = self.pipeline.process_audio_clip(silent_audio)
        self.assertEqual(len(results), 0)

if __name__ == '__main__':
    unittest.main()

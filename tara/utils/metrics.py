import time

class LatencyTracker:
    def __init__(self):
        self.start_times = {}
        self.durations = {}
        self.chunk_latencies = []  # Per-chunk STT latency tracking

    def start(self, stage):
        self.start_times[stage] = time.time()

    def stop(self, stage):
        if stage in self.start_times:
            duration = time.time() - self.start_times[stage]
            self.durations[stage] = self.durations.get(stage, 0) + duration
            return duration
        return 0

    def record_chunk_latency(self, chunk_duration_sec, processing_time_sec):
        """Records per-chunk latency for real-time simulation reporting."""
        self.chunk_latencies.append({
            "audio_duration": chunk_duration_sec,
            "processing_time": processing_time_sec,
            "rtf": processing_time_sec / chunk_duration_sec if chunk_duration_sec > 0 else 0
        })

    def get_report(self):
        # Exclude 'Total Pipeline' from the sub-stage sum as it represents the E2E time
        stages_total = sum(v for k, v in self.durations.items() if k != "Total Pipeline")
        total_e2e = self.durations.get("Total Pipeline", stages_total)
        
        report = "\n--- Latency Report ---\n"
        for stage, duration in self.durations.items():
            report += f"{stage}: {duration:.4f}s\n"
        report += f"End-to-End Batch Processing Time: {total_e2e:.4f}s\n"

        # Per-chunk latency report (real-time simulation)
        if self.chunk_latencies:
            avg_proc = sum(c["processing_time"] for c in self.chunk_latencies) / len(self.chunk_latencies)
            avg_audio = sum(c["audio_duration"] for c in self.chunk_latencies) / len(self.chunk_latencies)
            avg_rtf = sum(c["rtf"] for c in self.chunk_latencies) / len(self.chunk_latencies)
            max_proc = max(c["processing_time"] for c in self.chunk_latencies)

            report += "\n--- Per-Chunk Latency (Real-Time Simulation) ---\n"
            report += f"Chunks Processed: {len(self.chunk_latencies)}\n"
            report += f"Avg Audio Chunk Duration: {avg_audio:.2f}s\n"
            report += f"Avg Per-Chunk Processing Time: {avg_proc:.2f}s\n"
            report += f"Max Per-Chunk Processing Time: {max_proc:.2f}s\n"
            report += f"Avg Real-Time Factor (RTF): {avg_rtf:.2f}x\n"
            report += f"Estimated Per-Utterance Latency: {avg_proc:.2f}s "
            if avg_proc < 2.0:
                report += "[PASS] (<2s target met)\n"
            else:
                report += "[WARN] (>2s target)\n"
            report += "---------------------------------------------------\n"

        report += "----------------------"
        return report, total_e2e

"""Measure whole-device occupancy, including the separately owned vLLM worker."""
import math
import subprocess
import threading


class DeviceMemoryMonitor:
    """Sample physical-device VRAM; disclose that concurrent jobs also contribute."""

    def __init__(self, device):
        """Start before model loading and retain only bounded summary statistics."""
        self.device = device
        self.stop_event = threading.Event()
        self.baseline = None
        self.peak = None
        self.samples = 0
        self.errors = 0
        self.sample()
        self.thread = threading.Thread(target=self.run, daemon=True)
        self.thread.start()

    def sample(self):
        """Query only the explicitly selected device, never enumerate broken devices."""
        try:
            result = subprocess.run(['nvidia-smi', '-i', self.device,
                '--query-gpu=memory.used', '--format=csv,noheader,nounits'],
                capture_output=True, text=True, check=True, timeout=5)
            value = float(result.stdout.strip())
            if not math.isfinite(value) or value < 0:
                raise ValueError('Invalid GPU occupancy')
            if self.baseline is None:
                self.baseline = value
            self.peak = max(self.peak or 0., value)
            self.samples += 1
        except (ValueError, OSError, subprocess.SubprocessError):
            self.errors += 1

    def run(self):
        """Sample periodically until the owner requests cooperative cleanup."""
        while not self.stop_event.wait(1.):
            self.sample()

    def summary(self):
        """Report observed occupancy, not an attributed per-process or true peak bound."""
        return dict(scope='whole_selected_GPU_including_existing_jobs', device=self.device,
            baseline_kind='first_successful_query',
            baseline_used_mib=self.baseline, observed_peak_used_mib=self.peak,
            observed_peak_minus_baseline_mib=(self.peak-self.baseline if self.peak is not None else None),
            samples=self.samples, query_errors=self.errors, interval_seconds=1,
            limitation='Sampled peak may miss transient allocations; other jobs can change during measurement.')

    def close(self):
        """Stop this monitor thread without signaling any GPU process."""
        self.stop_event.set()
        self.thread.join(timeout=6)
        return self.summary()

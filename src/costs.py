import os
import threading
import time
from contextlib import contextmanager

import pynvml


class GpuMemorySampler:
    def __init__(self, interval_s=0.2):
        pynvml.nvmlInit()
        self.handle = pynvml.nvmlDeviceGetHandleByIndex(0)
        self.interval_s = interval_s

    def used_mib(self):
        return pynvml.nvmlDeviceGetMemoryInfo(self.handle).used / 2**20

    @contextmanager
    def measure(self, record):
        idle = self.used_mib()
        peak = [idle]
        stop = threading.Event()

        def loop():
            while not stop.is_set():
                peak[0] = max(peak[0], self.used_mib())
                time.sleep(self.interval_s)

        t = threading.Thread(target=loop, daemon=True)
        start = time.perf_counter()
        t.start()
        try:
            yield record
        finally:
            stop.set()
            t.join()
            peak[0] = max(peak[0], self.used_mib())
            record["wall_s"] = round(time.perf_counter() - start, 3)
            record["gpu_idle_mib"] = round(idle)
            record["gpu_peak_mib"] = round(peak[0])
            record["gpu_peak_minus_idle_mib"] = round(peak[0] - idle)


def dir_size_bytes(path):
    total = 0
    for root, _, files in os.walk(path):
        for f in files:
            total += os.path.getsize(os.path.join(root, f))
    return total


def latency_summary(latencies_s):
    if not latencies_s:
        return {}
    xs = sorted(latencies_s)

    def pct(p):  # nearest rank
        return xs[min(len(xs) - 1, max(0, int(round(p / 100 * len(xs) + 0.5)) - 1))]

    return {"n": len(xs), "mean_s": round(sum(xs) / len(xs), 4),
            "p50_s": round(pct(50), 4), "p95_s": round(pct(95), 4)}

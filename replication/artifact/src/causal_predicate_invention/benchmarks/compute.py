from __future__ import annotations

import gc
import threading
import time
from typing import Any

import psutil
import torch


class ComputeTracker:
    """Sample process-tree resource use and emit low-noise live heartbeats."""

    def __init__(self, label: str, *, interval_seconds: float = 30.0) -> None:
        self.label = label
        self.interval_seconds = max(float(interval_seconds), 1.0)
        self.process = psutil.Process()
        self.started = time.perf_counter()
        self._initial_cpu = self._cpu_seconds()
        self._peak_rss_bytes = 0
        self._samples = 0
        self._stop_event = threading.Event()
        self._thread = threading.Thread(target=self._monitor, daemon=True)
        self._stopped: dict[str, Any] | None = None
        if torch.cuda.is_available():
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        self._sample()
        self._thread.start()

    def _process_tree(self) -> list[psutil.Process]:
        try:
            return [self.process, *self.process.children(recursive=True)]
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            return [self.process]

    def _cpu_seconds(self) -> tuple[float, float]:
        user = 0.0
        system = 0.0
        for process in self._process_tree():
            try:
                times = process.cpu_times()
                user += float(times.user)
                system += float(times.system)
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                continue
        return user, system

    def _sample(self) -> float:
        rss = 0
        for process in self._process_tree():
            try:
                rss += int(process.memory_info().rss)
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                continue
        self._peak_rss_bytes = max(self._peak_rss_bytes, rss)
        self._samples += 1
        return rss / (1024**2)

    def _monitor(self) -> None:
        while not self._stop_event.wait(self.interval_seconds):
            rss_mb = self._sample()
            elapsed = time.perf_counter() - self.started
            gpu_mb = (
                torch.cuda.max_memory_allocated() / (1024**2)
                if torch.cuda.is_available()
                else 0.0
            )
            print(
                f"  [heartbeat] {self.label} elapsed={elapsed:.1f}s "
                f"rss={rss_mb:.1f}MB gpu_alloc_peak={gpu_mb:.1f}MB",
                flush=True,
            )

    def stop(self) -> dict[str, Any]:
        if self._stopped is not None:
            return self._stopped
        self._stop_event.set()
        self._thread.join(timeout=min(self.interval_seconds, 2.0))
        self._sample()
        wall = time.perf_counter() - self.started
        final_user, final_system = self._cpu_seconds()
        user = max(final_user - self._initial_cpu[0], 0.0)
        system = max(final_system - self._initial_cpu[1], 0.0)
        cpu_total = user + system
        self._stopped = {
            "measurement_scope": "runner process and live recursive children",
            "wall_seconds": wall,
            "cpu_user_seconds": user,
            "cpu_system_seconds": system,
            "cpu_total_seconds": cpu_total,
            "cpu_equivalent_cores": cpu_total / wall if wall > 0 else 0.0,
            "peak_rss_mb": self._peak_rss_bytes / (1024**2),
            "resource_samples": self._samples,
            "gpu_peak_allocated_mb": (
                torch.cuda.max_memory_allocated() / (1024**2)
                if torch.cuda.is_available()
                else None
            ),
            "gpu_peak_reserved_mb": (
                torch.cuda.max_memory_reserved() / (1024**2)
                if torch.cuda.is_available()
                else None
            ),
        }
        return self._stopped

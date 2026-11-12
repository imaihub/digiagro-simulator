import multiprocessing
import time
from multiprocessing.synchronize import Event as EventType
from types import TracebackType
from typing import Optional, Self

import torch

from elements.utils.logger import Logger


class Timer:
    """
    Context-manager timer with optional FPS limiting.

    FPS behavior:
    - fps > 0: wait so the full context duration matches the FPS interval
    - fps == 0: no waiting
    - fps < 0: wait indefinitely until FPS is changed or stop_event is set
    """
    def __init__(
        self,
        name: str,
        include_gpu: bool = False,
        wait_time: Optional[float] = None,  # milliseconds
        print_time: bool = False,
        include_cpu_time: bool = False,
        fps: float = 0,
        stop_event: Optional[EventType] = None,
        fps_changed_event: Optional[EventType] = None,
    ) -> None:
        """:param wait_time: Unused legacy override, in milliseconds; FPS timing is derived from `fps` instead."""
        self.logger = Logger.setup_logger()

        self.name = name
        self.include_gpu = include_gpu
        self.print_time_bool = print_time
        self.include_cpu_time = include_cpu_time

        self.start_real: Optional[float] = None
        self.start_cpu: Optional[float] = None
        self.end_real: Optional[float] = None
        self.end_cpu: Optional[float] = None

        self.stop_event: EventType = stop_event or multiprocessing.Event()
        self.fps_changed_event: EventType = fps_changed_event or multiprocessing.Event()

        self.fps = fps
        self.wait_time_ms: Optional[float] = wait_time

        self.set_fps(fps)

    def __enter__(self) -> Self:
        self.start()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        self.stop()

        if self.print_time_bool:
            self.print_time(include_cpu_time=self.include_cpu_time)

        self.wait_until()

    def set_fps(self, fps: float) -> None:
        """
        Update FPS behavior.

        fps > 0  -> wait so each loop takes at least 1 / fps seconds
        fps == 0 -> no waiting
        fps < 0  -> wait indefinitely
        """
        self.fps = fps

        if fps > 0:
            self.wait_time_ms = 1000.0 / float(fps)
        elif fps == 0:
            self.wait_time_ms = 0.0
        else:
            self.wait_time_ms = None

        # Wake wait_until(), because the FPS behavior changed.
        self.fps_changed_event.set()

    def start(self) -> None:
        if self.include_gpu:
            if multiprocessing.parent_process() is None and torch.cuda.is_available():
                torch.cuda.synchronize()

        self.start_real = time.perf_counter()
        self.start_cpu = time.process_time()
        self.end_real = None
        self.end_cpu = None

        # This timer run has consumed the previous FPS-change notification.
        self.fps_changed_event.clear()

    def stop(self) -> None:
        if self.include_gpu and torch.cuda.is_available():
            torch.cuda.synchronize()

        self.end_real = time.perf_counter()
        self.end_cpu = time.process_time()

    def wait_until(self) -> bool:
        """
        Returns:
            True if the wait completed normally.
            False if interrupted by stop_event.
        """
        if self.start_real is None:
            raise RuntimeError("Timer was never started.")

        while not self.stop_event.is_set():
            if self.fps < 0:
                # Infinite wait until FPS changes or stop_event is set.
                self.fps_changed_event.wait(timeout=0.01)

                if self.stop_event.is_set():
                    return False

                if self.fps_changed_event.is_set():
                    self.fps_changed_event.clear()

                    # FPS changed. Re-check loop conditions.
                    continue

            elif self.fps == 0:
                # No waiting.
                return True

            else:
                # FPS > 0: wait until target frame duration is reached.
                target_duration_seconds = 1.0 / float(self.fps)
                elapsed_seconds = time.perf_counter() - self.start_real
                remaining_seconds = target_duration_seconds - elapsed_seconds

                if remaining_seconds <= 0:
                    return True

                # Wake periodically so FPS changes can be picked up.
                woke_from_stop = self.stop_event.wait(timeout=min(remaining_seconds, 0.01))

                if woke_from_stop:
                    return False

                if self.fps_changed_event.is_set():
                    self.fps_changed_event.clear()
                    continue

        return False

    def interrupt_wait(self) -> None:
        self.stop_event.set()
        self.fps_changed_event.set()

    def clear_interrupt(self) -> None:
        self.stop_event.clear()

    def elapsed_real_time(self) -> float:
        if self.start_real is None:
            raise RuntimeError("Timer was never started.")

        if self.end_real is None:
            return time.perf_counter() - self.start_real

        return self.end_real - self.start_real

    def elapsed_cpu_time(self) -> float:
        if self.start_cpu is None:
            raise RuntimeError("Timer was never started.")

        if self.end_cpu is None:
            return time.process_time() - self.start_cpu

        return self.end_cpu - self.start_cpu

    def print_time(self, include_cpu_time: bool = False) -> None:
        real_time = self.elapsed_real_time()
        self.logger.info(f"Real time for {self.name}: {real_time:.4f} seconds")

        if include_cpu_time:
            cpu_time = self.elapsed_cpu_time()
            self.logger.info(f"CPU time for {self.name}: {cpu_time:.4f} seconds")

    def reset(self) -> None:
        self.start_real = None
        self.start_cpu = None
        self.end_real = None
        self.end_cpu = None
        self.fps_changed_event.clear()

    def get_timings(self) -> dict[str, float]:
        return {
            "real_time": self.elapsed_real_time(),
            "cpu_time": self.elapsed_cpu_time(),
        }

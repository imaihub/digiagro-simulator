"""
Zero-copy image transport between simulator processes using POSIX shared memory.

Every simulator component (datasetprovider, device, controller, analyzer, client) runs as a
separate process on the same machine (all gRPC channels are hardcoded to 127.0.0.1, see
elements/ports.py). Instead of JPEG-encoding a frame and copying it through a gRPC message,
a producer writes the raw pixel array into a small pool of named shared-memory segments and
sends only a `FrameHandle` (segment name + shape) over gRPC; the consumer opens the segment
by name and reads the array directly out of shared RAM.

Each hop uses a fixed, well-known segment name pool (not per-frame names) with `slots` buffers
cycled round-robin, so no coordination is needed between writer and reader beyond the handle
sent for each individual frame. This relies on every hop in this app being a blocking, unary
gRPC call with a single frame in flight per producer at a time -- if that assumption ever
changes (e.g. concurrent overlapping requests against the same producer), the slot count needs
to grow accordingly or a per-request segment scheme is needed instead.
"""

import atexit
import sys
from multiprocessing import resource_tracker, shared_memory

import numpy as np

from elements.image_io import decode_image, encode_image


class FrameHandle:
    """Small, picklable description of a frame living in shared memory."""
    def __init__(self, shm_name: str, height: int, width: int, channels: int) -> None:
        self.shm_name = shm_name
        self.height = height
        self.width = width
        self.channels = channels


class SharedFrameWriter:
    """
    Owns a small round-robin pool of named POSIX shared-memory segments and writes
    numpy image arrays into them.
    """
    def __init__(self, name_prefix: str, slots: int = 2) -> None:
        """
        :param name_prefix: Unique prefix for this producer's shared-memory segments,
            for example `"datasetprovider_view"`. Must be unique across the whole
            application since POSIX shared memory is a single global namespace.
        :param slots: Number of buffers to cycle through round-robin.
        """
        self._name_prefix = name_prefix
        self._slots: list[shared_memory.SharedMemory | None] = [None] * slots
        self._next = 0
        atexit.register(self.close)

    def _slot_name(self, index: int) -> str:
        return f"{self._name_prefix}_{index}"

    def _ensure_slot(self, index: int, nbytes: int) -> shared_memory.SharedMemory:
        """Return the slot's segment, (re)creating it if missing, too small, or stale."""
        shm = self._slots[index]

        if shm is not None and shm.size >= nbytes:
            return shm

        if shm is not None:
            shm.close()
            shm.unlink()

        name = self._slot_name(index)

        try:
            shm = shared_memory.SharedMemory(name=name, create=True, size=nbytes)
        except FileExistsError:
            # A previous run of this process was hard-killed (stop_simulator.sh uses
            # `kill -9`, which skips atexit) and left a stale segment behind. Replace it.
            stale = shared_memory.SharedMemory(name=name)
            stale.close()
            stale.unlink()
            shm = shared_memory.SharedMemory(name=name, create=True, size=nbytes)

        self._slots[index] = shm
        return shm

    def write(self, image: np.ndarray) -> FrameHandle:
        """
        Copy `image` into the next shared-memory slot and return a handle to it.

        :param image: A contiguous `uint8` array shaped `(height, width, channels)`.
        :return: Handle describing where the frame was written.
        """
        image = np.ascontiguousarray(image, dtype=np.uint8)
        height, width, channels = image.shape

        index = self._next
        self._next = (self._next + 1) % len(self._slots)

        shm = self._ensure_slot(index, image.nbytes)
        destination = np.ndarray(image.shape, dtype=np.uint8, buffer=shm.buf)
        destination[:] = image

        return FrameHandle(shm_name=shm.name, height=height, width=width, channels=channels)

    def close(self) -> None:
        """Close and unlink every segment this writer owns."""
        for index, shm in enumerate(self._slots):
            if shm is None:
                continue
            shm.close()
            try:
                shm.unlink()
            except FileNotFoundError:
                pass  # Already removed, e.g. by another writer with the same name.
            self._slots[index] = None


def read_frame(shm_name: str, height: int, width: int, channels: int) -> np.ndarray:
    """
    Read a frame previously written by a `SharedFrameWriter` out of shared memory.

    :param shm_name: Name of the shared-memory segment, from a `FrameHandle`.
    :param height: Frame height, from the same `FrameHandle`.
    :param width: Frame width, from the same `FrameHandle`.
    :param channels: Frame channel count, from the same `FrameHandle`.
    :return: A private copy of the frame (safe to keep after the segment is reused).
    """
    shm = shared_memory.SharedMemory(name=shm_name)
    # CPython's resource_tracker registers every SharedMemory open -- including a
    # read-only attach -- for cleanup when *this* process exits, even though this
    # process never created the segment and the writer is still using it. Without
    # this, a reader process exiting (e.g. this script, or a short-lived client)
    # would unlink a segment out from under its actual owner. Fixed upstream via
    # SharedMemory(track=False) in Python 3.13+; this is the standard workaround
    # for older versions. See https://github.com/python/cpython/issues/82300.
    # POSIX-only: on Windows, SharedMemory never registers with resource_tracker
    # in the first place (cleanup there is handle-count-based, not unlink-based),
    # and calling unregister() unconditionally crashes with
    # "ModuleNotFoundError: No module named '_posixsubprocess'" because it tries
    # to spawn resource_tracker's POSIX-only helper process.
    if sys.platform != "win32":
        resource_tracker.unregister(shm._name, "shared_memory")
    try:
        view = np.ndarray((height, width, channels), dtype=np.uint8, buffer=shm.buf)
        return view.copy()
    finally:
        # Only close our handle to the segment -- the writer owns and unlinks it.
        shm.close()


def resolve_image(response) -> np.ndarray:
    """
    Decode an RGB image out of a gRPC response that carries either a
    shared-memory `FrameHandle` (preferred, same-machine) or legacy
    JPEG-encoded `image_data` bytes (cross-machine fallback).

    Works with any generated protobuf message that has an `image_data` bytes
    field and a `shm_handle` submessage with `shm_name`/`height`/`width`/`channels`.

    :param response: gRPC response message.
    :return: Decoded RGB `uint8` image array.
    """
    handle = response.shm_handle

    if handle.shm_name:
        return read_frame(handle.shm_name, handle.height, handle.width, handle.channels)

    return decode_image(buffer=response.image_data, to_rgb=True)


def write_or_encode(
    image: np.ndarray,
    writer: SharedFrameWriter,
    jpeg_quality: int = 90,
) -> tuple[bytes, FrameHandle | None]:
    """
    Write `image` into shared memory, falling back to JPEG bytes on failure
    (for example when producer and consumer are not on the same machine).

    :param image: RGB `uint8` image to send.
    :param writer: This producer's shared-memory writer.
    :param jpeg_quality: JPEG quality used only for the fallback path.
    :return: A `(image_data, frame_handle)` pair; exactly one is meaningful.
    """
    try:
        return b"", writer.write(image)
    except Exception:
        return encode_image(image=image, image_quality=jpeg_quality), None

"""PulseAudio / PipeWire monitor-sink loopback capture for Linux.

Capture is delegated to ``parec`` (``pulseaudio-utils``; PipeWire serves the same protocol through
``pipewire-pulse``). The server resamples and down-mixes to 16 kHz, signed 16-bit, mono, and ``parec``
writes raw PCM to stdout, so nothing is written to disk.

The adapter follows the default output sink: a watchdog polls ``pactl get-default-sink`` and, when the
sink changes (e.g. headphones plugged in), restarts ``parec`` against the new ``<sink>.monitor`` source.
Set ``LAUSCHER_AUDIO_SOURCE`` to pin a specific monitor source and disable tracking.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import os
import shutil
from collections.abc import AsyncIterator

from src.core.interfaces import AudioCaptureError, AudioLoopbackProvider

logger = logging.getLogger(__name__)

SOURCE_OVERRIDE_ENV = "LAUSCHER_AUDIO_SOURCE"
_PACTL_TIMEOUT_SEC = 5.0
_BYTES_PER_SAMPLE = 2  # signed 16-bit


def parse_default_sink(pactl_output: str) -> str | None:
    """Extract the sink name from ``pactl get-default-sink`` output, or None when empty."""
    name = pactl_output.strip()
    return name or None


def monitor_source_for_sink(sink_name: str) -> str:
    """Return the PulseAudio monitor source that mirrors everything played on ``sink_name``."""
    return f"{sink_name}.monitor"


class LinuxAudioLoopbackProvider(AudioLoopbackProvider):
    """Streams the default output sink's monitor as 16 kHz, 16-bit mono PCM via ``parec``."""

    def __init__(
        self,
        *,
        source_override: str | None = None,
        poll_interval_sec: float = 2.0,
        max_consecutive_failures: int = 5,
        restart_backoff_sec: float = 0.2,
        parec_bin: str = "parec",
        pactl_bin: str = "pactl",
    ) -> None:
        self._source_override = source_override or os.environ.get(SOURCE_OVERRIDE_ENV) or None
        self._poll_interval = poll_interval_sec
        self._max_failures = max_consecutive_failures
        self._backoff = restart_backoff_sec
        self._parec_bin = parec_bin
        self._pactl_bin = pactl_bin

        self._running = False
        self._stop_event = asyncio.Event()
        self._restart_requested = False
        self._monitor: str | None = None
        self._proc: asyncio.subprocess.Process | None = None
        self._watch_task: asyncio.Task[None] | None = None
        self._stderr_task: asyncio.Task[None] | None = None
        self._last_stderr: list[str] = []

    @property
    def is_running(self) -> bool:
        return self._running

    async def get_default_source_name(self) -> str | None:
        """Return the monitor source currently being captured (or None if the sink is unknown)."""
        if self._source_override:
            return self._source_override
        try:
            sink = parse_default_sink(await self._run_pactl("get-default-sink"))
        except AudioCaptureError:
            return None
        return monitor_source_for_sink(sink) if sink else None

    async def start(self) -> None:
        if self._running:
            return
        if shutil.which(self._parec_bin) is None:
            raise AudioCaptureError(
                "'parec' was not found. Install PulseAudio utilities "
                "(Fedora/RHEL: pulseaudio-utils; Debian/Ubuntu: pulseaudio-utils) to enable loopback capture."
            )
        self._monitor = await self._resolve_monitor()
        await self._spawn_parec()
        self._running = True
        self._stop_event = asyncio.Event()
        if self._source_override is None:
            self._watch_task = asyncio.create_task(self._watch_default_sink(), name="audio-sink-watch")

    async def stop(self) -> None:
        self._running = False
        self._stop_event.set()
        if self._watch_task is not None:
            # Let the watchdog exit at its next check rather than cancelling a pactl call mid-flight.
            await self._watch_task
            self._watch_task = None
        await self._kill_parec()

    async def stream_chunks(self, chunk_samples: int = 512) -> AsyncIterator[bytes]:
        if chunk_samples <= 0:
            raise ValueError("chunk_samples must be positive")
        nbytes = chunk_samples * self.TARGET_CHANNELS * _BYTES_PER_SAMPLE
        failures = 0

        while self._running:
            proc = self._proc
            if proc is None or proc.stdout is None:
                raise AudioCaptureError("Loopback capture process is not running.")
            try:
                data = await proc.stdout.readexactly(nbytes)
            except asyncio.IncompleteReadError:
                if not self._running:
                    return
                if self._restart_requested:
                    # Deliberate restart after a sink switch: not a failure.
                    self._restart_requested = False
                    failures = 0
                else:
                    failures += 1
                    await proc.wait()
                    if self._stderr_task is not None:
                        # Let the drain task read the final stderr lines before reporting them.
                        await asyncio.wait({self._stderr_task}, timeout=0.5)
                    logger.warning(
                        "parec exited (rc=%s): %s",
                        proc.returncode,
                        " | ".join(self._last_stderr[-3:]) or "no stderr",
                    )
                    if failures >= self._max_failures:
                        raise AudioCaptureError(
                            f"Loopback capture kept failing (rc={proc.returncode}). "
                            f"Last error: {' | '.join(self._last_stderr[-2:]) or 'unknown'}"
                        )
                    await asyncio.sleep(min(self._backoff * (2**failures), 5.0))

                await self._respawn()
                continue

            failures = 0
            yield data

    # ------------------------------------------------------------------ internals

    async def _run_pactl(self, *args: str) -> str:
        try:
            proc = await asyncio.create_subprocess_exec(
                self._pactl_bin,
                *args,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
        except FileNotFoundError as exc:
            raise AudioCaptureError(
                "'pactl' was not found. Install PulseAudio utilities to enable loopback capture."
            ) from exc
        try:
            out, err = await asyncio.wait_for(proc.communicate(), timeout=_PACTL_TIMEOUT_SEC)
        except TimeoutError as exc:
            proc.kill()
            raise AudioCaptureError("'pactl' did not respond; is the audio server running?") from exc
        except asyncio.CancelledError:
            proc.kill()
            raise
        if proc.returncode != 0:
            detail = err.decode(errors="replace").strip() or f"exit code {proc.returncode}"
            raise AudioCaptureError(f"pactl {' '.join(args)} failed: {detail}")
        return out.decode(errors="replace")

    async def _resolve_monitor(self) -> str:
        if self._source_override:
            return self._source_override
        sink = parse_default_sink(await self._run_pactl("get-default-sink"))
        if sink is None:
            raise AudioCaptureError(
                "Could not determine the default output sink. Check that `pactl info` works, "
                f"or set {SOURCE_OVERRIDE_ENV} to a monitor source name."
            )
        return monitor_source_for_sink(sink)

    async def _spawn_parec(self) -> None:
        assert self._monitor is not None
        self._last_stderr = []
        self._proc = await asyncio.create_subprocess_exec(
            self._parec_bin,
            f"--device={self._monitor}",
            "--format=s16le",
            f"--rate={self.TARGET_SAMPLE_RATE}",
            f"--channels={self.TARGET_CHANNELS}",
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        logger.info("Loopback capture started on %s", self._monitor)
        self._stderr_task = asyncio.create_task(self._drain_stderr(self._proc), name="parec-stderr")

    async def _respawn(self) -> None:
        await self._kill_parec()
        if not self._running:
            return
        self._monitor = await self._resolve_monitor()
        await self._spawn_parec()

    async def _kill_parec(self) -> None:
        proc = self._proc
        self._proc = None
        if proc is not None and proc.returncode is None:
            proc.terminate()
            try:
                await asyncio.wait_for(proc.wait(), timeout=2.0)
            except TimeoutError:
                proc.kill()
                await proc.wait()
        if proc is not None:
            await self._close_pipes(proc)
        if self._stderr_task is not None:
            # The drain task ends on EOF once the process is gone; cancel only if it lingers.
            _, pending = await asyncio.wait({self._stderr_task}, timeout=1.0)
            for task in pending:
                task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await task
            self._stderr_task = None

    @staticmethod
    async def _close_pipes(proc: asyncio.subprocess.Process) -> None:
        """Read stdout to EOF so asyncio can close the pipe transport (best effort)."""
        if proc.stdout is None or proc.stdout.at_eof():
            return
        with contextlib.suppress(Exception):  # a concurrent reader or a timeout is harmless here
            await asyncio.wait_for(proc.stdout.read(), timeout=1.0)

    async def _drain_stderr(self, proc: asyncio.subprocess.Process) -> None:
        """Keep parec's stderr pipe from filling up and remember the last lines for diagnostics."""
        assert proc.stderr is not None
        while True:
            line = await proc.stderr.readline()
            if not line:
                return
            text = line.decode(errors="replace").strip()
            if text:
                self._last_stderr = (self._last_stderr + [text])[-5:]
                logger.debug("parec: %s", text)

    async def _watch_default_sink(self) -> None:
        """Restart capture when the default output sink changes (the stream loop does the respawn)."""
        while True:
            try:
                await asyncio.wait_for(self._stop_event.wait(), timeout=self._poll_interval)
                return  # stop() was called
            except TimeoutError:
                pass
            try:
                current = await self._resolve_monitor()
            except AudioCaptureError:
                logger.debug("Default sink lookup failed; keeping the current monitor", exc_info=True)
                continue
            if current == self._monitor:
                continue
            logger.info("Default output changed to %s; switching loopback capture", current)
            self._monitor = current
            self._restart_requested = True
            proc = self._proc
            if proc is not None and proc.returncode is None:
                proc.terminate()

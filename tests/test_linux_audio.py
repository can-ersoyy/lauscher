"""Linux loopback adapter tests using fake ``pactl`` / ``parec`` executables.

The fakes are real subprocesses, so spawn, stdout streaming, sink tracking, and restart logic run
end to end without an audio server. Each fake encodes which monitor it was asked to read as the
sample value it writes (sinkA -> 1, sinkB -> 2), so tests can see which device is being captured.
"""

from __future__ import annotations

import asyncio
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

from src.core.interfaces import AudioCaptureError
from src.platform.linux.audio import (
    SOURCE_OVERRIDE_ENV,
    LinuxAudioLoopbackProvider,
    monitor_source_for_sink,
    parse_default_sink,
)

pytestmark = pytest.mark.skipif(not sys.platform.startswith("linux"), reason="PulseAudio/PipeWire is Linux-only")

FAKE_PACTL = f"""#!{sys.executable}
import os, sys
if sys.argv[1:] == ["get-default-sink"]:
    with open(os.environ["FAKE_SINK_FILE"]) as handle:
        print(handle.read().strip())
    sys.exit(0)
sys.exit(2)
"""

FAKE_PAREC = f"""#!{sys.executable}
import os, struct, sys, time
if os.environ.get("FAKE_PAREC_FAIL"):
    sys.stderr.write("Connection refused\\n")
    sys.exit(1)
device = next(a.split("=", 1)[1] for a in sys.argv[1:] if a.startswith("--device="))
value = 1 if "sinkA" in device else 2
frame = struct.pack("<h", value) * 512
out = sys.stdout.buffer
while True:
    out.write(frame)
    out.flush()
    time.sleep(0.01)
"""


def _write_executable(path: Path, body: str) -> str:
    path.write_text(body)
    path.chmod(0o755)
    return str(path)


@pytest.fixture
def fake_audio(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, str]:
    sink_file = tmp_path / "sink.txt"
    sink_file.write_text("sinkA\n")
    monkeypatch.setenv("FAKE_SINK_FILE", str(sink_file))
    monkeypatch.delenv(SOURCE_OVERRIDE_ENV, raising=False)
    monkeypatch.delenv("FAKE_PAREC_FAIL", raising=False)
    return {
        "pactl": _write_executable(tmp_path / "pactl", FAKE_PACTL),
        "parec": _write_executable(tmp_path / "parec", FAKE_PAREC),
        "sink_file": str(sink_file),
    }


def test_parse_default_sink_strips_whitespace_and_rejects_empty() -> None:
    assert parse_default_sink("  alsa_output.pci-0.analog-stereo \n") == "alsa_output.pci-0.analog-stereo"
    assert parse_default_sink("\n") is None


def test_monitor_source_is_sink_plus_monitor_suffix() -> None:
    assert monitor_source_for_sink("alsa_output.x") == "alsa_output.x.monitor"


async def test_missing_parec_is_reported_as_capture_error(fake_audio: dict[str, str]) -> None:
    audio = LinuxAudioLoopbackProvider(parec_bin="definitely-not-installed-parec", pactl_bin=fake_audio["pactl"])
    with pytest.raises(AudioCaptureError, match="parec"):
        await audio.start()
    assert not audio.is_running


async def test_streams_16khz_mono_pcm_from_default_sink_monitor(fake_audio: dict[str, str]) -> None:
    audio = LinuxAudioLoopbackProvider(
        parec_bin=fake_audio["parec"], pactl_bin=fake_audio["pactl"], poll_interval_sec=0.05
    )
    assert await audio.get_default_source_name() == "sinkA.monitor"
    await audio.start()
    try:
        assert audio.is_running
        stream = audio.stream_chunks(chunk_samples=512)
        chunks = [await asyncio.wait_for(stream.__anext__(), timeout=5) for _ in range(3)]
        assert all(len(chunk) == 512 * 2 for chunk in chunks)  # 512 samples, 2 bytes each
        samples = np.frombuffer(b"".join(chunks), dtype=np.int16)
        assert set(samples.tolist()) == {1}  # everything came from sinkA's monitor
    finally:
        await audio.stop()
    assert not audio.is_running


async def test_follows_default_sink_when_it_changes(fake_audio: dict[str, str]) -> None:
    audio = LinuxAudioLoopbackProvider(
        parec_bin=fake_audio["parec"], pactl_bin=fake_audio["pactl"], poll_interval_sec=0.05
    )
    await audio.start()
    stream = audio.stream_chunks(chunk_samples=512)
    try:
        first = await asyncio.wait_for(stream.__anext__(), timeout=5)
        assert set(np.frombuffer(first, dtype=np.int16).tolist()) == {1}

        Path(fake_audio["sink_file"]).write_text("sinkB\n")  # e.g. headphones plugged in

        async def next_sink_b() -> bytes:
            while True:
                chunk = await stream.__anext__()
                if set(np.frombuffer(chunk, dtype=np.int16).tolist()) == {2}:
                    return chunk

        assert await asyncio.wait_for(next_sink_b(), timeout=5)
    finally:
        await stream.aclose()
        await audio.stop()


async def test_repeated_parec_failure_surfaces_stderr(
    fake_audio: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FAKE_PAREC_FAIL", "1")
    audio = LinuxAudioLoopbackProvider(
        parec_bin=fake_audio["parec"],
        pactl_bin=fake_audio["pactl"],
        max_consecutive_failures=3,
        restart_backoff_sec=0.001,
    )
    await audio.start()
    try:
        with pytest.raises(AudioCaptureError, match="Connection refused"):
            async for _ in audio.stream_chunks():
                pass
    finally:
        await audio.stop()


async def test_source_override_pins_the_monitor_and_skips_sink_lookup(
    fake_audio: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(SOURCE_OVERRIDE_ENV, "sinkB.monitor")
    audio = LinuxAudioLoopbackProvider(parec_bin=fake_audio["parec"], pactl_bin=fake_audio["pactl"])
    assert await audio.get_default_source_name() == "sinkB.monitor"
    await audio.start()
    try:
        stream = audio.stream_chunks()
        chunk = await asyncio.wait_for(stream.__anext__(), timeout=5)
        assert set(np.frombuffer(chunk, dtype=np.int16).tolist()) == {2}
    finally:
        await audio.stop()


@pytest.mark.skipif(shutil.which("pactl") is None, reason="needs a running PulseAudio/PipeWire server")
async def test_live_default_monitor_capture_smoke() -> None:
    """Hits the real audio server when present: the monitor must stream data without playback."""
    audio = LinuxAudioLoopbackProvider()
    try:
        await audio.start()
    except AudioCaptureError:
        pytest.skip("no reachable audio server")
    try:
        stream = audio.stream_chunks()
        chunk = await asyncio.wait_for(stream.__anext__(), timeout=10)
        assert len(chunk) == 512 * 2
    finally:
        await audio.stop()

"""Explicitly approved, local-only English STT input diagnostics."""

import hashlib
import json
import os
import time
from collections.abc import AsyncIterable, AsyncIterator, Callable
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4


def require_english_stt_diagnostics(language: str, approved: bool) -> bool:
    if approved and language != "en":
        raise PermissionError("STT diagnostics are approved for English only")
    return approved


class SttDiagnosticCapture:
    """Persist the exact PCM frame payloads passed to LiveKit's STT stream."""

    def __init__(self, directory: Path) -> None:
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=False)
        self._audio_path = self.directory / "input_frames.pcm"
        self._frames_path = self.directory / "audio_frames.jsonl"
        self._transcriptions_path = self.directory / "transcriptions.jsonl"
        self._audio = self._audio_path.open("xb")
        try:
            self._frames = self._frames_path.open("x", encoding="utf-8", newline="\n")
            self._transcriptions = self._transcriptions_path.open(
                "x", encoding="utf-8", newline="\n"
            )
        except OSError:
            if hasattr(self, "_frames"):
                self._frames.close()
            self._audio.close()
            raise

        self._frame_count = 0
        self._audio_bytes = 0
        self._audio_seconds = 0.0
        self._transcription_count = 0
        self._event_count = 0
        self._last_frame_monotonic_ns: int | None = None
        self._last_frame_duration_s = 0.0
        self._closed = False
        self._status = "recording"
        self._error_type: str | None = None

    @classmethod
    def create_default(cls) -> "SttDiagnosticCapture":
        local_app_data = os.environ.get("LOCALAPPDATA")
        if not local_app_data:
            raise RuntimeError("LOCALAPPDATA is required for local STT diagnostics")
        root = Path(local_app_data) / "VOLTPOINT-Voice-Agent" / "stt-diagnostics"
        resolved_root = root.resolve()
        for variable in ("OneDrive", "Onevoltpointmmercial", "Onevoltpointnsumer"):
            sync_root = os.environ.get(variable)
            if sync_root:
                try:
                    resolved_root.relative_to(Path(sync_root).resolve())
                except ValueError:
                    continue
                raise PermissionError("STT diagnostics cannot be stored in a OneDrive folder")
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
        return cls(resolved_root / f"{stamp}-{uuid4().hex}")

    @staticmethod
    def _timestamp() -> tuple[str, int]:
        monotonic_ns = time.monotonic_ns()
        received_at = datetime.now(UTC).isoformat(timespec="milliseconds")
        return received_at, monotonic_ns

    @staticmethod
    def _write_json_line(file, value: dict[str, object]) -> None:
        file.write(json.dumps(value, ensure_ascii=False, separators=(",", ":")) + "\n")

    def record_frame(self, frame) -> None:
        if self._closed:
            raise RuntimeError("STT diagnostic capture is closed")
        if (
            frame.sample_rate <= 0
            or frame.num_channels <= 0
            or frame.samples_per_channel <= 0
        ):
            raise ValueError("Invalid audio frame format")

        payload = frame.data.cast("B").tobytes()
        if not payload:
            raise ValueError("Empty audio frame")
        received_at, monotonic_ns = self._timestamp()
        duration_s = frame.samples_per_channel / frame.sample_rate
        arrival_interval_ms = None
        expected_interval_ms = None
        if self._last_frame_monotonic_ns is not None:
            arrival_interval_ms = round(
                (monotonic_ns - self._last_frame_monotonic_ns) / 1_000_000, 3
            )
            expected_interval_ms = round(self._last_frame_duration_s * 1000, 3)

        byte_offset = self._audio_bytes
        self._audio.write(payload)
        self._write_json_line(
            self._frames,
            {
                "frame_index": self._frame_count,
                "received_at_utc": received_at,
                "monotonic_ns": monotonic_ns,
                "byte_offset": byte_offset,
                "byte_length": len(payload),
                "sha256": hashlib.sha256(payload).hexdigest(),
                "sample_format": "s16le-interleaved",
                "sample_rate": frame.sample_rate,
                "channels": frame.num_channels,
                "samples_per_channel": frame.samples_per_channel,
                "frame_duration_ms": round(duration_s * 1000, 3),
                "arrival_interval_ms": arrival_interval_ms,
                "expected_interval_ms": expected_interval_ms,
            },
        )
        self._frame_count += 1
        self._audio_bytes += len(payload)
        self._audio_seconds += duration_s
        self._last_frame_monotonic_ns = monotonic_ns
        self._last_frame_duration_s = duration_s

    def record_transcription(self, event) -> None:
        if self._closed:
            raise RuntimeError("STT diagnostic capture is closed")
        transcript = getattr(event, "transcript", "")
        if not isinstance(transcript, str):
            transcript = ""
        received_at, monotonic_ns = self._timestamp()
        language = getattr(event, "language", None)
        self._write_json_line(
            self._transcriptions,
            {
                "event_index": self._event_count,
                "received_at_utc": received_at,
                "monotonic_ns": monotonic_ns,
                "is_final": bool(getattr(event, "is_final", False)),
                "language": language if isinstance(language, str) else None,
                "transcript": transcript,
            },
        )
        self._event_count += 1
        self._transcription_count += 1

    def close(self, *, status: str = "session_closed") -> None:
        if self._closed:
            return
        self._status = status
        self._closed = True
        close_error = None
        for file in (self._audio, self._frames, self._transcriptions):
            try:
                file.flush()
            except OSError as exc:
                if close_error is None:
                    close_error = exc
            try:
                file.close()
            except OSError as exc:
                if close_error is None:
                    close_error = exc
        if close_error is not None:
            self._status = "capture_incomplete"
            self._error_type = type(close_error).__name__
        manifest = {
            "status": self._status,
            "error_type": self._error_type,
            "frame_count": self._frame_count,
            "audio_bytes": self._audio_bytes,
            "audio_duration_s": round(self._audio_seconds, 3),
            "transcription_event_count": self._transcription_count,
            "sample_format": "s16le-interleaved",
            "files": {
                "audio": self._audio_path.name,
                "audio_frames": self._frames_path.name,
                "transcriptions": self._transcriptions_path.name,
            },
        }
        (self.directory / "manifest.json").write_text(
            json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
        )
        if close_error is not None:
            raise close_error

    def abort(self, error_type: str) -> None:
        if self._closed:
            return
        self._error_type = error_type
        self.close(status="capture_incomplete")


async def captured_audio_frames(
    audio: AsyncIterable,
    capture: SttDiagnosticCapture | None,
    on_error: Callable[[Exception], None],
) -> AsyncIterator:
    async for frame in audio:
        if capture is not None:
            try:
                capture.record_frame(frame)
            except (OSError, TypeError, ValueError, RuntimeError) as exc:
                capture = None
                on_error(exc)
        yield frame

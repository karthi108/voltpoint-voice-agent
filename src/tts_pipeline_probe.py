"""One explicitly approved fixed-text TTS request; no LLM, mic or speakers."""
import argparse
import asyncio
import json
import logging
import os
import ssl
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
from agent import _trace_voice_stage, _coalesce_voice_text

TEXT = "This is a fictional charging-station demo. Connector one looks available."


def require_probe_consent(values):
    if values.get("TTS_PIPELINE_PROBE_APPROVED") != "true":
        raise PermissionError("Separate TTS pipeline probe approval required")


def summarize(records):
    return {
        record["stage"]: record
        for record in records if record["event"] == "finished"
    }


async def run_probe(mode):
    import aiohttp
    import certifi
    from livekit.agents import Agent, AgentSession, APIConnectOptions, TurnHandlingOptions, inference
    from livekit.agents import io as agent_io

    records = []
    sink_duration = 0.0
    max_loop_lag = 0.0
    context = ssl.create_default_context(cafile=certifi.where())

    class DiagnosticSink(agent_io.AudioOutput):
        def __init__(self):
            super().__init__(label="No hardware diagnostic sink",
                             capabilities=agent_io.AudioOutputCapabilities(pause=False))
            self.segment_duration = 0.0

        async def capture_frame(self, frame):
            nonlocal sink_duration
            await super().capture_frame(frame)
            if mode == "paced":
                await asyncio.sleep(frame.duration)
            sink_duration += frame.duration
            self.segment_duration += frame.duration

        def flush(self):
            super().flush()
            if self.segment_duration:
                self.on_playback_finished(playback_position=self.segment_duration, interrupted=False)
                self.segment_duration = 0.0

        def clear_buffer(self):
            if self.segment_duration:
                self.on_playback_finished(playback_position=self.segment_duration, interrupted=True)
                self.segment_duration = 0.0

    class ProbeAgent(Agent):
        def __init__(self):
            super().__init__(instructions="Fixed synthetic speech diagnostic.")

        def tts_node(self, text, model_settings):
            observed_text = _trace_voice_stage(text, "tts_text", {"probe": mode},
                                               emit=lambda _, row: records.append(row))
            batches = _trace_voice_stage(_coalesce_voice_text(observed_text), "tts_batches",
                                         {"probe": mode}, emit=lambda _, row: records.append(row))
            audio = Agent.default.tts_node(self, batches, model_settings)
            async def output():
                frames = _trace_voice_stage(audio, "tts_audio", {"probe": mode},
                                            emit=lambda _, row: records.append(row))
                try:
                    async for frame in frames:
                        yield frame
                finally:
                    try:
                        await frames.aclose()
                    finally:
                        try:
                            await batches.aclose()
                        finally:
                            await observed_text.aclose()
            return output()

    async def heartbeat():
        nonlocal max_loop_lag
        while True:
            start = time.perf_counter()
            await asyncio.sleep(0.05)
            max_loop_lag = max(max_loop_lag, time.perf_counter() - start - 0.05)

    options = APIConnectOptions(max_retry=0, timeout=15.0)
    result = dict(mode=mode, model="deepgram/aura-2", voice="athena",
                  input_characters=len(TEXT), microphone=False, speakers=False,
                  llm_requests=0, automatic_retries=0, outcome="not_started")
    tts = None
    session = None
    monitor = asyncio.create_task(heartbeat())
    started = time.perf_counter()
    async with aiohttp.ClientSession(connector=aiohttp.TCPConnector(ssl=context)) as http:
        try:
            tts = inference.TTS(model="deepgram/aura-2", voice="athena", language="en",
                                fallback=[], conn_options=options, http_session=http)
            session = AgentSession(tts=tts, vad=None,
                                   turn_handling=TurnHandlingOptions(
                                       turn_detection="manual", interruption={"enabled": False}),
                                   user_away_timeout=None)
            session.output.audio = DiagnosticSink()
            async with asyncio.timeout(35):
                await session.start(agent=ProbeAgent(), record=False)
                started = time.perf_counter()
                handle = session.say(TEXT, allow_interruptions=False, add_to_chat_ctx=False)
                await handle.wait_for_playout()
                await handle
                if handle.exception() is not None:
                    raise RuntimeError("Speech generation failed")
            result["outcome"] = "completed"
        except Exception as error:
            result["outcome"] = "failed"
            result["error_type"] = type(error).__name__
        finally:
            result["session_elapsed_s"] = round(time.perf_counter() - started, 3)
            if session is not None:
                await session.aclose()
            if tts is not None:
                await tts.aclose()
            monitor.cancel()
            try:
                await monitor
            except asyncio.CancelledError:
                pass
    result["stages"] = summarize(records)
    result["first_audio_s"] = next(
        (row["elapsed_s"] for row in records
         if row["stage"] == "tts_audio" and row["event"] == "first_item"), None)
    result["sink_audio_seconds"] = round(sink_duration, 3)
    result["max_event_loop_lag_s"] = round(max_loop_lag, 3)
    print("PIPELINE_PROBE_RESULT:", json.dumps(result))
    return 0 if result["outcome"] == "completed" else 1


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--mode", choices=("discard", "paced"), default="discard")
    args = parser.parse_args()
    if not args.run:
        print("No request started. Use --run with separate probe consent.")
        return 0
    require_probe_consent(os.environ)
    logging.basicConfig(level=logging.ERROR)
    return asyncio.run(run_probe(args.mode))


if __name__ == "__main__":
    raise SystemExit(main())

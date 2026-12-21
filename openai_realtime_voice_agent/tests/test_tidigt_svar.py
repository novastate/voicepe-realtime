"""Tool timing, the early "jag kollar" (0.23.1) and the silence ack (0.23.2).

The owner, 2026-10-02 17:02: when the agent has to check something in the
backend it goes quiet; a smart agent says it has understood and needs to
check. Two parts: every tool call logs `⏱ tool <name> <ms> ok|fel`, and a
tool still running after EARLY_ACK_MS gets one short spoken acknowledgement
per turn -- never when the model is already talking.
"""
import asyncio
import logging
import re
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import pytest
from pipecat.frames.frames import BotStartedSpeakingFrame, BotStoppedSpeakingFrame
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor


from app.main import Application
from app.phase_emitter import PhaseEmitter, TurnLiveness
from app.providers import GEMINI, OPENAI, ProviderOptions, build_service


@pytest.fixture(autouse=True)
def fyllnadsreplikerna_pa(monkeypatch):
    """The fillers are off by default since 0.27.12; these tests are about them when on."""
    monkeypatch.setenv("EARLY_ACK", "1")

TIMING = re.compile(r"⏱ tool (\S+) (\d+) (ok|fel)$")


def _service(provider):
    if provider == GEMINI:
        opts = ProviderOptions(api_key="AIza-test", model="models/gemini-2.5-flash-native-audio-latest",
                               voice="Charon", instructions="Du är Björn.", language="sv-SE")
    else:
        opts = ProviderOptions(api_key="sk-test", model="gpt-realtime-2", voice="cedar",
                               instructions="Du är Björn.")
    return build_service(provider, opts, [])


async def _call(service, name, handler):
    service.register_function(name, handler)
    results = []

    async def result_callback(result, *a, **k):
        results.append(result)

    params = SimpleNamespace(arguments={}, result_callback=result_callback, function_name=name)
    await service._functions[name].handler(params)
    return results


def _timings(caplog):
    return [m.groups() for r in caplog.records if (m := TIMING.search(r.getMessage()))]


# --- 1. timing -------------------------------------------------------------

@pytest.mark.asyncio
@pytest.mark.parametrize("provider", [OPENAI, GEMINI])
async def test_every_tool_call_logs_one_timing_line(provider, caplog):
    caplog.set_level(logging.INFO)
    service = _service(provider)

    async def slowish(params):
        await asyncio.sleep(0.05)
        await params.result_callback({"ok": True})

    await _call(service, "web_search", slowish)
    lines = _timings(caplog)
    assert len(lines) == 1
    name, ms, status = lines[0]
    assert (name, status) == ("web_search", "ok")
    assert 40 <= int(ms) < 1000


@pytest.mark.asyncio
async def test_failed_tool_logs_fel(caplog):
    caplog.set_level(logging.INFO)
    service = _service(GEMINI)

    async def errors(params):
        await params.result_callback({"error": "HA svarade inte"})

    async def raises(params):
        await params.result_callback({"error": "började"})
        raise RuntimeError("boom")

    await _call(service, "play_media", errors)
    with pytest.raises(RuntimeError):
        await _call(service, "search_home", raises)
    assert [(n, s) for n, _, s in _timings(caplog)] == [("play_media", "fel"), ("search_home", "fel")]


@pytest.mark.asyncio
async def test_handler_exception_before_callback_sends_safe_error_and_logs_only_fel(caplog):
    caplog.set_level(logging.INFO)
    service = _service(GEMINI)

    async def fails(params):
        raise ValueError("hemlig")

    results = await _call(service, "search_home", fails)
    assert len(results) == 1
    assert "ValueError" in results[0]["error"]
    assert "hemlig" not in results[0]["error"]
    assert [(n, s) for n, _, s in _timings(caplog)] == [("search_home", "fel")]
    # The model only gets the type name; the journal keeps the real text and trace, once.
    kastade = [r for r in caplog.records if "search_home kastade" in r.getMessage()]
    assert len(kastade) == 1 and "hemlig" in kastade[0].getMessage() and kastade[0].exc_info


@pytest.mark.asyncio
async def test_handler_exception_after_callback_is_raised_and_callback_is_not_repeated():
    service = _service(GEMINI)

    async def partial_then_fail(params):
        await params.result_callback({"result": "klart"})
        raise RuntimeError("boom")

    service.register_function("play_media", partial_then_fail)
    results = []

    async def result_callback(result, *a, **k):
        results.append(result)

    params = SimpleNamespace(arguments={}, result_callback=result_callback, function_name="play_media")
    with pytest.raises(RuntimeError):
        await service._functions["play_media"].handler(params)
    assert results == [{"result": "klart"}]


@pytest.mark.asyncio
async def test_cancelled_error_propagates_without_callback():
    service = _service(GEMINI)

    async def cancelled(params):
        raise asyncio.CancelledError()

    service.register_function("cancel_me", cancelled)
    results = []

    async def result_callback(result, *a, **k):
        results.append(result)

    params = SimpleNamespace(arguments={}, result_callback=result_callback, function_name="cancel_me")
    with pytest.raises(asyncio.CancelledError):
        await service._functions["cancel_me"].handler(params)
    assert results == []


@pytest.mark.asyncio
async def test_success_logs_ok_without_fel(caplog):
    caplog.set_level(logging.INFO)
    service = _service(GEMINI)

    async def works(params):
        await params.result_callback({"result": "ok"})

    await _call(service, "intent__HassTurnOn", works)
    assert [(n, s) for n, _, s in _timings(caplog)] == [("intent__HassTurnOn", "ok")]


@pytest.mark.asyncio
async def test_tool_finished_runs_in_every_outcome():
    service = _service(GEMINI)
    service.turn_liveness = TurnLiveness()
    service.turn_liveness.tool_finished = Mock(wraps=service.turn_liveness.tool_finished)

    async def before_callback_error(params):
        raise ValueError("hemlig")

    async def after_callback_error(params):
        await params.result_callback({"result": "klart"})
        raise RuntimeError("boom")

    async def cancelled(params):
        raise asyncio.CancelledError()

    async def success(params):
        await params.result_callback({"result": "ok"})

    await _call(service, "fail_before", before_callback_error)
    with pytest.raises(RuntimeError):
        await _call(service, "fail_after", after_callback_error)
    with pytest.raises(asyncio.CancelledError):
        await _call(service, "cancelled", cancelled)
    await _call(service, "success", success)
    assert service.turn_liveness.tool_finished.call_count == 4


# --- 2. early acknowledgement ----------------------------------------------

def _acking_service(provider, monkeypatch, liveness=None):
    monkeypatch.setenv("EARLY_ACK_MS", "50")
    service = _service(provider)
    service.turn_liveness = liveness or TurnLiveness()
    service.early_ack = AsyncMock()
    return service


async def _slow(params):
    await asyncio.sleep(0.2)
    await params.result_callback("svar")


async def _fast(params):
    await params.result_callback("svar")










@pytest.mark.asyncio
async def test_phase_emitter_tells_liveness_the_model_is_talking():
    liveness = TurnLiveness()
    pe = PhaseEmitter(AsyncMock(), idle_debounce_s=0, liveness=liveness)
    pe.push_frame = AsyncMock()
    with patch.object(FrameProcessor, "process_frame", new=AsyncMock()):
        await pe.process_frame(BotStartedSpeakingFrame(), FrameDirection.DOWNSTREAM)
        assert liveness.bot_speaking
        assert not liveness.claim_ack(asyncio.get_running_loop().time())
        await pe.process_frame(BotStoppedSpeakingFrame(), FrameDirection.DOWNSTREAM)
    assert not liveness.bot_speaking
    if pe._idle_task:
        await pe._idle_task
    await pe.close()


@pytest.mark.asyncio
async def test_idle_ends_the_turn_for_acks():
    liveness = TurnLiveness()
    liveness.acked = True
    pe = PhaseEmitter(AsyncMock(), idle_debounce_s=0, liveness=liveness)
    await pe._emit("idle")
    assert liveness.acked is False


def _app(liveness):
    app = object.__new__(Application)
    app._last_early_ack = None
    app._ack_clips = {}
    app.voice = "cedar"
    app.gemini_api_key = app.xai_api_key = ""  # no clip engine: the conductor's clip
    app.enrollment_conductor = SimpleNamespace(_tts=AsyncMock(return_value=b"\0" * 4800))
    app._guarded_say = AsyncMock()
    connection = SimpleNamespace(turn_liveness=liveness, device_id="kontoret", provider=OPENAI)
    return app, connection






# --- 2b. the ack in the answer's voice (0.23.3) -----------------------------
# Owner 2026-10-02 18:12: "Vänta, jag kollar" came in OpenAI's voice, the
# answer in Gemini's Charon -- two people in the room.





def test_gemini_clip_is_resampled_to_what_the_device_plays():
    import numpy as np
    from app.early_ack import to_clip_rate

    one_second_at_16k = np.zeros(16000, dtype=np.int16).tobytes()
    assert len(to_clip_rate(one_second_at_16k, "audio/L16;codec=pcm;rate=16000")) == 48000
    same = b"\1\0" * 100
    assert to_clip_rate(same, "audio/L16;codec=pcm;rate=24000") is same




# --- 2c. semantic "jag kollar" (0.25.6) ---------------------------------------
# Owner 2026-10-02 23:12: the fixed clips sound mechanical; the agent should
# say what it is about to do. The model says it (slow tools' descriptions);
# the clip names the tool's job and only fills in when the model was silent.









# --- 3. silence acknowledgement (0.23.2) -----------------------------------
# Live 2026-10-02 15:19:44, Gemini, "vad blir det för väder i helgen":
# activityEnd 44.05, function call 47.97, tool done 48.18 (0.2 s), first
# audio 49.99. The tool was fast, so the tool ack never fired: 6 s of nothing.

from pipecat.frames.frames import InputAudioRawFrame, UserStartedSpeakingFrame, UserStoppedSpeakingFrame
from pipecat.services.openai.realtime.llm import OpenAIRealtimeLLMService

from app.providers import bana0_hit, bana0_miss


def _silent_service(provider, monkeypatch, liveness=None):
    monkeypatch.setenv("EARLY_ACK_SILENCE_MS", "50")
    service = _acking_service(provider, monkeypatch, liveness)
    service.send_client_event = AsyncMock()
    service.sover = False  # a turn is only answered on an awake engine (0.27.33)
    return service
















def test_dangling_stop_is_not_a_turn_to_ack():
    liveness = TurnLiveness()
    import time
    asked = time.monotonic()
    liveness.no_ack()
    assert not liveness.claim_silence_ack(asked)
    liveness.user_started()  # a real utterance opens a new turn
    assert liveness.claim_silence_ack(time.monotonic())


@pytest.mark.asyncio
async def test_phase_emitter_marks_user_speech_and_dangling_stops():
    liveness = TurnLiveness()
    pe = PhaseEmitter(AsyncMock(), idle_debounce_s=0, liveness=liveness)
    pe.push_frame = AsyncMock()
    pe.note_wake()
    with patch.object(FrameProcessor, "process_frame", new=AsyncMock()):
        await pe.process_frame(UserStoppedSpeakingFrame(), FrameDirection.DOWNSTREAM)
        assert liveness.acked  # dangling: no ack for it
        await pe.process_frame(UserStartedSpeakingFrame(), FrameDirection.DOWNSTREAM)
    assert not liveness.acked and liveness.user_started_at > float("-inf")
    await pe.close()


# --- 4. follow-ups wait longer (0.24.1) ------------------------------------
# The owner, 2026-10-02 21:16: "vänta, jag kollar" is good on the first
# question after the wake word, not on follow-ups in the same conversation
# (the post-reply follow-up window, no new wake) unless the wait is long.



def _followup_liveness():
    """A woken turn that was answered: the next utterance is a follow-up."""
    liveness = TurnLiveness()
    liveness.woke()
    liveness.turn_over()
    return liveness




def test_mic_flush_is_not_a_wake():
    """Only the device's wake marks a woken turn; the flush that closes an
    unused follow-up window must not."""
    emitter = PhaseEmitter(send_phase=None, liveness=_followup_liveness())
    emitter.note_wake()  # what _on_device_mic_flush calls
    assert not emitter._liveness.from_wake()








# --- off by default (the owner 2026-10-07: "Ett ögonblick" sounds odd) -------------




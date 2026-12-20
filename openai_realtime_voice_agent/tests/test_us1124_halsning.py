"""US-1124: the wake word counts as "hej Barbro"; the model greets back at once (one response.create, no tools).
Ported to the one-model engine (openai_realtime) 2026-12-20; the name comes from HALSNING_NAMN. No network."""
import asyncio
from datetime import datetime
from unittest.mock import AsyncMock
from zoneinfo import ZoneInfo

import pytest
from pipecat.services.openai.realtime.llm import OpenAIRealtimeLLMService

from app.halsning import halsningsinstruktion, halsningstext
from app.providers import OPENAI_REALTIME, ProviderOptions, build_service

TZ = ZoneInfo("Europe/Stockholm")


def _kl(h):
    return datetime(2026, 12, 20, h, 5, tzinfo=TZ)


def test_halsningen_varierar_med_tid_pa_dygnet_och_namnet_ar_valfritt():
    assert halsningstext("Henrik", _kl(7)).startswith("God morgon Henrik!")
    assert halsningstext("Henrik", _kl(13)) == "Hej Henrik! Vad kan jag hjälpa dig med?"
    assert "i kväll" in halsningstext("Henrik", _kl(19))
    assert "uppe så sent" in halsningstext("Henrik", _kl(2)) and "så här sent" in halsningstext("Henrik", _kl(23))
    assert halsningstext("", _kl(13)) == "Hej! Vad kan jag hjälpa dig med?"
    assert len({halsningstext("Henrik", _kl(h)) for h in (2, 7, 13, 19, 23)}) == 5


def test_instruktionen_forbjuder_verktyg_och_ger_exakt_text():
    t = halsningsinstruktion("Hej Henrik! Vad kan jag hjälpa dig med?")
    assert "\"Hej Henrik! Vad kan jag hjälpa dig med?\"" in t and "inga verktyg" in t.lower()


def _service(monkeypatch, **env):
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    s = build_service(OPENAI_REALTIME, ProviderOptions(api_key="k", model="gpt-realtime-2", voice="marin", instructions="x"), [])
    s.halsa_vid_start = True
    s.sover = False
    s.sent = []

    async def ws(ev):
        s.sent.append(ev)
    s._ws_send = ws
    monkeypatch.setattr(OpenAIRealtimeLLMService, "_handle_evt_session_updated", AsyncMock())
    monkeypatch.setattr(OpenAIRealtimeLLMService, "_handle_evt_speech_started", AsyncMock())
    s._connect = AsyncMock()
    return s


async def _vakna(s):
    await s._ateranslut(False)            # the wake: what SovlageMixin.vakna calls
    await s._handle_evt_session_updated(None)   # the session is ready


@pytest.mark.asyncio
async def test_hon_halsar_direkt_efter_vackning_med_ett_response_create_utan_verktyg(monkeypatch):
    s = _service(monkeypatch)
    await _vakna(s)
    skapa = [e for e in s.sent if e["type"] == "response.create"]
    assert len(skapa) == 1 and skapa[0]["response"]["tool_choice"] == "none"
    assert "inga verktyg" in skapa[0]["response"]["instructions"].lower() and "Hej Barbro" in skapa[0]["response"]["instructions"]
    await s._handle_evt_session_updated(None)   # a second session.updated is no second greeting
    assert len([e for e in s.sent if e["type"] == "response.create"]) == 1


@pytest.mark.asyncio
async def test_utan_namn_standard_och_namn_via_halsning_namn(monkeypatch):
    s = _service(monkeypatch)
    await _vakna(s)
    assert "Henrik" not in s.sent[0]["response"]["instructions"]
    s = _service(monkeypatch, HALSNING_NAMN="Henrik")
    await _vakna(s)
    assert "Henrik" in s.sent[0]["response"]["instructions"]


@pytest.mark.asyncio
async def test_gamla_namnet_LIVE11_HALSNING_NAMN_gor_inget(monkeypatch):
    s = _service(monkeypatch, LIVE11_HALSNING_NAMN="Henrik")
    await _vakna(s)
    assert "Henrik" not in s.sent[0]["response"]["instructions"]


@pytest.mark.asyncio
async def test_ingen_halsning_med_flaggan_av_eller_utan_koppling(monkeypatch):
    s = _service(monkeypatch, HALSNING="0")
    await _vakna(s)
    assert s.sent == []
    s = _service(monkeypatch)
    s.halsa_vid_start = False                    # the other engines
    await _vakna(s)
    assert s.sent == []
    s = _service(monkeypatch)
    await s._handle_evt_session_updated(None)    # session.updated with no wake (a reconnect mid-conversation)
    assert s.sent == []


@pytest.mark.asyncio
async def test_talar_han_forst_skickas_ingen_halsning(monkeypatch):
    s = _service(monkeypatch)
    await s._ateranslut(False)
    await s._handle_evt_speech_started(None)     # the server heard him before the session was ready
    await s._handle_evt_session_updated(None)
    assert s.sent == []


def _delta(rid):
    from types import SimpleNamespace
    return SimpleNamespace(response_id=rid, delta="AAAA", item_id="i")


@pytest.mark.asyncio
async def test_talar_han_under_halsningen_avbryts_just_den_med_sitt_response_id_en_gang(monkeypatch):
    s = _service(monkeypatch)
    monkeypatch.setattr(OpenAIRealtimeLLMService, "_handle_evt_audio_delta", AsyncMock())
    await _vakna(s)
    await s._handle_evt_audio_delta(_delta("resp_halsning"))     # the greeting starts to play: its id is known
    await s._handle_evt_speech_started(None)
    await s._handle_evt_speech_started(None)
    assert s.sent[1:] == [{"type": "response.cancel", "response_id": "resp_halsning"}]


@pytest.mark.asyncio
async def test_aldrig_ett_response_cancel_utan_id_och_aldrig_efter_att_halsningen_tagit_slut(monkeypatch):
    """A bare cancel could silence the real answer that follows (Codex #164)."""
    from types import SimpleNamespace
    s = _service(monkeypatch)
    monkeypatch.setattr(OpenAIRealtimeLLMService, "_handle_evt_audio_delta", AsyncMock())
    monkeypatch.setattr(OpenAIRealtimeLLMService, "_handle_evt_response_done", AsyncMock())
    await _vakna(s)
    await s._handle_evt_speech_started(None)            # before any audio: nothing to name yet, nothing is sent
    assert [e["type"] for e in s.sent] == ["response.create"]
    await s._handle_evt_audio_delta(_delta("resp_halsning"))   # now its id is known: cancelled, by that id
    assert s.sent[1] == {"type": "response.cancel", "response_id": "resp_halsning"}
    # the greeting finished by itself, then he speaks: the real answer is not touched
    s = _service(monkeypatch)
    await _vakna(s)
    await s._handle_evt_audio_delta(_delta("resp_halsning"))
    await s._handle_evt_response_done(SimpleNamespace(response=SimpleNamespace(id="resp_halsning", usage=None, output=[])))
    await s._handle_evt_speech_started(None)
    assert [e["type"] for e in s.sent] == ["response.create"]
    assert all("response_id" in e for e in s.sent if e["type"] == "response.cancel")


@pytest.mark.asyncio
async def test_tal_efter_avslutad_halsning_avbryter_inget(monkeypatch):
    s = _service(monkeypatch)
    await _vakna(s)
    await s._handle_evt_speech_started(None)
    assert [e["type"] for e in s.sent] == ["response.create"]


def test_kopplingen_slar_pa_halsningen_for_den_enda_modellen():
    import inspect
    from app import main
    assert "service.halsa_vid_start = True" in inspect.getsource(main.Application.create_service)

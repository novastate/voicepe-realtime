"""US-1124: the wake word counts as 'hej Barbro'; the engine greets back at once, without waiting for speech.
Against a fake Live server (no network)."""
import asyncio
import base64
import logging
from datetime import datetime
from zoneinfo import ZoneInfo

import pytest

from app.halsning import halsningsinstruktion, halsningstext
from tests.test_openai_live_11 import (FakeLive, _ljud, _mic, _server, _service, _vant,  # noqa: F401
                                       egna_liggare)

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


async def _vakna(monkeypatch, halsa=True, **env):
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    fake = FakeLive()
    server, url = await _server(fake)
    s = _service(url)
    s._fas_vad = None
    s.halsa_vid_start = halsa
    return fake, server, s


@pytest.mark.asyncio
async def test_hon_halsar_direkt_efter_vackning_utan_att_vanta_pa_tal(monkeypatch):
    fake, server, s = await _vakna(monkeypatch)
    async with server:
        await s.vakna()
        assert await _vant(lambda: fake.of("response.create"))
        item = fake.of("response.item.create")[0]["item"]
        assert item["role"] == "developer" and "Hej Barbro" in item["content"][0]["text"]
        # the item comes first, then the response; no tool, no delegation in the greeting
        typer = [e["type"] for e in fake.seen if e["type"].startswith("response.")]
        assert typer == ["response.item.create", "response.create"]
        assert s._anv_sedan_fonster is True   # a window for his answer, like after any reply
        await s.sova("klar")


@pytest.mark.asyncio
async def test_vackning_till_forsta_ljud_loggas(monkeypatch, caplog):
    caplog.set_level(logging.INFO)
    fake, server, s = await _vakna(monkeypatch)
    async with server:
        await s.vakna()
        assert await _vant(lambda: fake.of("response.create"))
        await fake.send(type="session.output_audio.delta", delta=_ljud())
        assert await _vant(lambda: s._reply_open)
        rad = [r.message for r in caplog.records if "väckning -> första ljud" in r.message]
        assert rad and "skickad -> ljud" in rad[0]
        await s.sova("klar")


@pytest.mark.asyncio
async def test_det_han_sager_under_uppkopplingen_gar_fortfarande_fram(monkeypatch):
    """AC-2: the greeting does not swallow his first words: held audio is sent as before, and the mic keeps streaming."""
    fake, server, s = await _vakna(monkeypatch)
    async with server:
        await s.process_frame(_mic(9), None)
        await s.vakna()
        assert await _vant(lambda: any(base64.b64decode(e["audio"])[:1] == b"\x09"
                                       for e in fake.of("session.input_audio.append")))
        assert fake.of("response.create")
        await fake.send(type="session.output_audio.delta", delta=_ljud())   # the greeting is playing
        assert await _vant(lambda: s._reply_open)
        await s.process_frame(_mic(7), None)   # he talks over it: the mic is streamed, Live's barge-in decides
        assert await _vant(lambda: any(base64.b64decode(e["audio"])[:1] == b"\x07"
                                       for e in fake.of("session.input_audio.append")))
        await s.sova("klar")


@pytest.mark.asyncio
async def test_ingen_halsning_utan_koppling_eller_med_flaggan_av(monkeypatch):
    fake, server, s = await _vakna(monkeypatch, halsa=False)
    async with server:
        await s.vakna()
        await asyncio.sleep(0.2)
        assert not fake.of("response.create") and not fake.of("response.item.create")
        await s.sova("klar")
    fake, server, s = await _vakna(monkeypatch, LIVE11_HALSNING="0")
    async with server:
        await s.vakna()
        await asyncio.sleep(0.2)
        assert not fake.of("response.create")
        await s.sova("klar")


@pytest.mark.asyncio
async def test_ingen_halsning_vid_aterkoppling_mitt_i_samtalet(monkeypatch):
    fake, server, s = await _vakna(monkeypatch)
    async with server:
        s._ateransluten = True
        await s.vakna()
        await asyncio.sleep(0.2)
        assert not fake.of("response.create")
        await s.sova("klar")


@pytest.mark.asyncio
async def test_ingen_halsning_nar_han_redan_talar(monkeypatch):
    fake, server, s = await _vakna(monkeypatch)
    async with server:
        s._fas_talar = True
        await s.vakna()
        await asyncio.sleep(0.2)
        assert not fake.of("response.create")
        await s.sova("klar")


def test_kopplingen_slar_pa_halsningen_for_live11():
    """The handler wiring is what turns it on (kitchen on Gemini is untouched: koppla_live11 is Live 1.1 only)."""
    import inspect
    from app import websocket_handler
    assert "service.halsa_vid_start = True" in inspect.getsource(websocket_handler.koppla_live11)


@pytest.mark.asyncio
async def test_servern_hor_honom_under_halsningen_hon_avbryts_och_hans_tur_besvaras(monkeypatch):
    """P1: speech_started while the greeting is queued or playing -> response.cancel, playback dropped, his turn goes on."""
    fake, server, s = await _vakna(monkeypatch)
    async with server:
        await s.vakna()
        assert await _vant(lambda: fake.of("response.create"))
        await fake.send(type="session.output_audio.delta", delta=_ljud())   # the greeting has begun
        assert await _vant(lambda: s._reply_open)
        await fake.send(type="input_audio_buffer.speech_started")
        assert await _vant(lambda: fake.of("response.cancel"))
        assert await _vant(lambda: not s._reply_open and not s._halsning_aktiv)
        # his words are transcribed and Live answers them: nothing more is cancelled
        await fake.send(type="session.input_transcript.delta", delta="tänd lampan", start_ms=0, end_ms=500)
        await fake.send(type="session.output_audio.delta", delta=_ljud())
        assert await _vant(lambda: s._reply_open)
        await asyncio.sleep(0.1)
        assert len(fake.of("response.cancel")) == 1
        assert any("tänd lampan" in h["text"] for h in s.historik) or "tänd lampan" in s._anv_tur
        await s.sova("klar")


@pytest.mark.asyncio
async def test_lokal_taldetektering_och_transkript_avbryter_ocksa(monkeypatch):
    fake, server, s = await _vakna(monkeypatch)
    async with server:
        await s.vakna()
        assert await _vant(lambda: fake.of("response.create"))
        await fake.send(type="session.input_transcript.delta", delta="hej", start_ms=0, end_ms=200)
        assert await _vant(lambda: fake.of("response.cancel"))
        await s.sova("klar")


@pytest.mark.asyncio
async def test_tal_efter_avslutad_halsning_avbryter_inget(monkeypatch):
    """His answer to the greeting must never cancel Live's reply to it."""
    fake, server, s = await _vakna(monkeypatch)
    async with server:
        await s.vakna()
        assert await _vant(lambda: fake.of("response.create"))
        s._halsning_aktiv = False   # as _end_reply_later does when the greeting has been spoken
        await fake.send(type="input_audio_buffer.speech_started")
        await fake.send(type="session.input_transcript.delta", delta="ja", start_ms=0, end_ms=200)
        await asyncio.sleep(0.2)
        assert not fake.of("response.cancel")
        await s.sova("klar")


@pytest.mark.asyncio
async def test_aterkopplingsflaggan_lases_fore_bufferttomningen(monkeypatch):
    """Risk: the flag may be reset while the held audio is flushed; the greeting decision uses its value at session.started."""
    fake, server, s = await _vakna(monkeypatch)
    async with server:
        s._ateransluten = True
        orig = s._slapp_fore_start

        async def tomning():
            s._ateransluten = False   # the reconnect finishes during the flush
            await orig()

        s._slapp_fore_start = tomning
        await s.vakna()
        await asyncio.sleep(0.25)
        assert not fake.of("response.create")
        await s.sova("klar")


@pytest.mark.asyncio
async def test_utan_namn_standard_och_namn_via_env(monkeypatch):
    fake, server, s = await _vakna(monkeypatch)
    async with server:
        await s.vakna()
        assert await _vant(lambda: fake.of("response.item.create"))
        text = fake.of("response.item.create")[0]["item"]["content"][0]["text"]
        assert "Henrik" not in text
        await s.sova("klar")
    fake, server, s = await _vakna(monkeypatch, LIVE11_HALSNING_NAMN="Henrik")
    async with server:
        await s.vakna()
        assert await _vant(lambda: fake.of("response.item.create"))
        assert "Henrik" in fake.of("response.item.create")[0]["item"]["content"][0]["text"]
        await s.sova("klar")

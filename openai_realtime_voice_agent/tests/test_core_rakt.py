"""Voice PE rakt in till Core-Barbro (raawr US-1077, US-1076 U1): hela den hörda turen går till Core utan att HA:s agent eller modellen frågas."""
import asyncio

import pytest

from app import bana0, core_strom
from app.core_strom import register_fraga_core

PCM = bytes(range(256)) * 30


def _tur(text, **kw):
    anrop = {"ha": 0, "modell": 0, "hit": 0}

    async def stt(pcm, t):
        return text

    async def modell():
        anrop["modell"] += 1

    async def hit(t):
        anrop["hit"] += 1

    async def prova_ha(t, timeout):
        anrop["ha"] += 1
        return None

    orig = bana0.prova
    bana0.prova = prova_ha
    try:
        ut = asyncio.run(bana0.tur(PCM, stt=stt, timeout_stt=1, timeout_comms=1, skicka_svar_till_modellen=hit, skapa_svar=modell, **kw))
    finally:
        bana0.prova = orig
    return ut, anrop


def test_hela_turen_gar_till_core_och_varken_ha_eller_modell_fragas():
    till_core = []

    async def core_rakt(t):
        till_core.append(t)

    ut, anrop = _tur("vad pratade vi om nyss i telefonen", core_rakt=core_rakt)
    assert ut == "core" and till_core == ["vad pratade vi om nyss i telefonen"]
    assert anrop == {"ha": 0, "modell": 0, "hit": 0}


@pytest.mark.parametrize("text", ["tänd lampan i köket", "spela house-playlist", "hur blir vädret imorgon"])
def test_ingen_frasregel_varje_hord_tur_gar_till_core(text):
    """Henrik 2026-12-14: avsikten avgörs i Core, aldrig av formuleringen här: ett ljuskommando går dit också."""
    till_core = []

    async def core_rakt(t):
        till_core.append(t)

    ut, anrop = _tur(text, core_rakt=core_rakt)
    assert ut == "core" and till_core == [text] and anrop["ha"] == 0


def test_nej_och_klockan_forblir_lokala_hardfunktioner():
    async def core_rakt(t):
        raise AssertionError("a nej must not reach Core")

    stangd = []

    async def avsluta():
        stangd.append(1)

    ut, _ = _tur("Nej tack.", core_rakt=core_rakt, avsluta=avsluta)
    assert ut == "nej" and stangd == [1]


def test_startar_inte_vagen_gar_turen_vidare_som_forut():
    async def core_rakt(t):
        raise RuntimeError("no road")

    ut, anrop = _tur("hur mår du", core_rakt=core_rakt)
    assert ut == "modell" and anrop["modell"] == 1


def test_ingen_hord_text_gar_vidare_som_forut_och_core_fragas_inte():
    async def core_rakt(t):
        raise AssertionError("nothing heard: nothing to ask")

    ut, anrop = _tur(None, core_rakt=core_rakt)
    assert ut == "modell" and anrop["modell"] == 1


def test_utan_core_rakt_ar_beteendet_oforandrat():
    ut, anrop = _tur("hur mår du")
    assert ut == "modell" and anrop["ha"] == 1


def test_flaggan_ar_av_som_standard_och_kraver_en_vag(monkeypatch):
    monkeypatch.delenv("ROST_RAKT_TILL_CORE", raising=False)
    monkeypatch.setenv("CORE_STROM_URL", "http://x/fraga")
    assert not core_strom.rakt_till_core_paa()
    monkeypatch.setenv("ROST_RAKT_TILL_CORE", "1")
    assert core_strom.rakt_till_core_paa()
    monkeypatch.setenv("CORE_STROM_URL", "")
    monkeypatch.setattr("app.ha_api.base", lambda: "")
    assert not core_strom.rakt_till_core_paa()


@pytest.mark.asyncio
async def test_starta_skickar_hela_fragan_till_comms_och_laser_upp_svaret(monkeypatch):
    sett = {}

    class Svar:
        status_code = 200

        async def aiter_bytes(self):
            yield b'event: token\ndata: {"text": "Vi pratade om husets provlista i telefonen. "}\n\n'
            yield b'event: done\ndata: {"response": {"type": "speech", "text": "x"}}\n\n'

    class Strom:
        async def __aenter__(self):
            return Svar()

        async def __aexit__(self, *a):
            return False

    class Klient:
        def __init__(self, *a, **k):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *a):
            return False

        def stream(self, metod, url, json=None, headers=None):
            sett.update(url=url, json=json, headers=headers)
            return Strom()

    monkeypatch.setattr(core_strom.httpx, "AsyncClient", Klient)
    monkeypatch.setenv("CORE_STROM_URL", "http://comms.test/kanal/rost/kontoret/fraga")
    talat = []

    async def say(t):
        talat.append(t)

    class Llm:
        def register_function(self, namn, fn):
            pass

    avbryt = register_fraga_core(Llm(), say, lambda: {"x-raawr-nyckel": "k"})
    avbryt.starta("vad pratade vi om nyss i telefonen")
    for _ in range(50):
        if talat:
            break
        await asyncio.sleep(0.02)
    assert sett["json"] == {"text": "vad pratade vi om nyss i telefonen"}
    assert sett["url"].endswith("/kanal/rost/kontoret/fraga") and sett["headers"]["Accept"] == "text/event-stream"
    assert talat == ["Vi pratade om husets provlista i telefonen."]

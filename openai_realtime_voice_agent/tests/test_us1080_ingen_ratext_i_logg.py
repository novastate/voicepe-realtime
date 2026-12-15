"""US-1080: what the speaker heard is never written to the log as text, only its length and a short hash."""
import asyncio
import logging

import pytest

from app import bana0, sent_svar
from app.loggtext import dolj
from test_core_rakt import PCM
from test_sent_svar import Varld, kor

HEMLIGT = "hemligt kodord banan sextiosju"


def _kor_tur(text, **kw):
    async def stt(pcm, t):
        return text

    async def tom(*a):
        return None

    async def prova_ha(t, timeout):
        return None

    orig = bana0.prova
    bana0.prova = prova_ha
    try:
        return asyncio.run(bana0.tur(PCM, stt=stt, timeout_stt=1, timeout_comms=1, skicka_svar_till_modellen=tom,
                                     skapa_svar=tom, **kw))
    finally:
        bana0.prova = orig


def test_dolj_ger_langd_och_hash_inte_texten():
    ut = dolj(HEMLIGT)
    assert HEMLIGT not in ut and f"{len(HEMLIGT)} chars" in ut and ut == dolj(HEMLIGT) != dolj(HEMLIGT + "x")
    assert dolj(None) == dolj("") == "<empty>"


@pytest.mark.parametrize("variant", ["core", "nej", "modell"])
def test_bana0_loggar_inte_den_horda_texten(caplog, variant):
    caplog.set_level(logging.DEBUG)
    kw = {}
    text = HEMLIGT
    if variant == "core":
        async def core_rakt(t):
            return None
        kw["core_rakt"] = core_rakt
    elif variant == "nej":
        async def avsluta():
            return None
        kw["avsluta"] = avsluta
        text = "nej tack"
    _kor_tur(text, **kw)
    assert text not in caplog.text and "heard <" in caplog.text


def test_bana0_ekoslapp_och_treff_loggar_inte_texten(caplog):
    caplog.set_level(logging.DEBUG)

    async def kasta():
        return None
    _kor_tur(HEMLIGT, eko_veto=lambda t: True, kasta_tur=kasta)
    assert HEMLIGT not in caplog.text and "dropped" in caplog.text


@pytest.mark.asyncio
async def test_sent_svar_loggar_inte_den_horda_texten(caplog):
    caplog.set_level(logging.DEBUG)
    v = Varld(hort=HEMLIGT)
    await kor(v)
    assert "hörde <" in caplog.text and HEMLIGT not in caplog.text

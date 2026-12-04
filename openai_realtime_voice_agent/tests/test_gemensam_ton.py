"""One tone for every engine (Henrik 2026-12-03: kitchen on Gemini and office on gpt-live-1.1 "ska vara samma").

The shared parts (app/providers/gemensam_ton.TON_DELAR) must be in the final instruction of BOTH engines, before
Core's text, and gpt-live-1.1's prompt must be byte for byte what it was before the parts were moved out.
"""
import hashlib
from types import SimpleNamespace

from app import main
from app.providers import GEMINI, OPENAI_LIVE_11, ProviderOptions, build_service, gemensam_ton, openai_live_11

KARNA = "Du är Björn, husets björn."

# sha256 of LIVE11_HUVUD + LIVE11_POLICY + "\n" + KARNA. Was 73456dd6... (a3935a9, before the refactor); changed on
# purpose 2026-12-04 (P3 in the office): TON_NAMN, "startat, spelar" and "skapa ett ärende ... delegera det nu".
LIVE11_FORE_SHA = "4a9dac9ee80602f6e1d87e7a697575b6bb507079ebfffe18e7d66e879c41e78b"


def _live11_instruktion(monkeypatch, tmp_path):
    monkeypatch.setenv("LIVE11_ROST_FIL", str(tmp_path / "rost.json"))
    monkeypatch.setattr(openai_live_11, "_ROST_MINNE", {"nr": -1})
    opts = ProviderOptions(api_key="k", model="", voice="", instructions=KARNA)
    s = build_service(OPENAI_LIVE_11, opts, [])
    return s.session_config()["instructions"]


def _gemini_instruktion(monkeypatch, rum=""):
    monkeypatch.setattr(main.skills, "lage", lambda: "")
    app = SimpleNamespace(instructions=KARNA, idag=SimpleNamespace(block=lambda: "IDAG"), skills_text={})
    return main.Application._instructions(app, rum)


def test_live11_prompten_ar_ordagrant_oforandrad(monkeypatch, tmp_path):
    text = _live11_instruktion(monkeypatch, tmp_path)
    assert hashlib.sha256(text.encode()).hexdigest() == LIVE11_FORE_SHA


def test_bada_motorerna_har_alla_gemensamma_delar_fore_karnan(monkeypatch, tmp_path):
    for namn, text in (("live11", _live11_instruktion(monkeypatch, tmp_path)),
                       ("gemini", _gemini_instruktion(monkeypatch))):
        assert gemensam_ton.saknade_delar(text) == [], namn
        assert text.index(gemensam_ton.TON_PERSON) < text.index(KARNA), namn
        assert text.index(gemensam_ton.TON_KARNA_RUBRIK) < text.index(KARNA), namn


def test_gemini_far_blocket_genom_provider_options(monkeypatch):
    monkeypatch.setattr(main.skills, "lage", lambda: "c")
    app = main.Application()
    for name, value in dict(
        instructions=KARNA, gemini_api_key="k", gemini_model="", gemini_voice="", max_output_tokens=None,
        transcription_language="", gemini_vad_start_sensitivity="high", gemini_vad_end_sensitivity="low",
        gemini_vad_prefix_padding_ms=300, gemini_vad_silence_duration_ms=800, gemini_proactive_audio=False,
        gemini_affective_dialog=False, idag=SimpleNamespace(block=lambda: "IDAG"), skills_text={},
    ).items():
        setattr(app, name, value)
    text = app.provider_options(GEMINI, "koket").instructions
    assert text.startswith(gemensam_ton.TON_GEMENSAM) and gemensam_ton.saknade_delar(text) == []


def test_blocket_ar_verktygsneutralt():
    """Gemini has fraga_core, klockan_nu, hus_oversikt: the shared block must not name tools or forbid them."""
    t = gemensam_ton.TON_GEMENSAM.lower()
    for ord_ in ("fraga_core", "klockan_nu", "hus_lage", "hus_oversikt", "verktyg", "delegera", "backend", " mm "):
        assert ord_ not in t, ord_
    assert "du svär aldrig" in t and "frågor är välkomna" in t and "samtalet slut" in t


def test_saknad_del_fangas():
    """The check itself fails when a part is gone (the guard against a silently shortened block)."""
    text = gemensam_ton.TON_GEMENSAM.replace(gemensam_ton.TON_UNDANTAG, "")
    assert gemensam_ton.saknade_delar(text) == [gemensam_ton.TON_UNDANTAG]

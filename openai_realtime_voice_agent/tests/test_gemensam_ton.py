"""One tone for every engine (Henrik 2026-12-03: kitchen on Gemini and office on the other engine "ska vara samma").

The shared parts (app/providers/gemensam_ton.TON_DELAR) must be in the final instruction of BOTH engines (Gemini in the
kitchen, gpt-realtime in the office), before Core's text.
"""
from types import SimpleNamespace

from app import main
from app.providers import GEMINI, OPENAI_REALTIME, gemensam_ton

KARNA = "Du är Björn, husets björn."

def _realtime_instruktion(monkeypatch):
    app = main.Application()
    for name, value in dict(
        instructions=KARNA, openai_api_key="k", model="gpt-realtime-2", voice="marin", max_output_tokens=None,
        openai_speed=1.0, noise_reduction="", vad_eagerness="medium", interrupt_response=True,
        transcription_model="gpt-4o-transcribe", transcription_language="sv", idag=SimpleNamespace(block=lambda: "IDAG"),
    ).items():
        setattr(app, name, value)
    return app.provider_options(OPENAI_REALTIME, "kontoret").instructions


def _gemini_instruktion(monkeypatch, rum=""):
    monkeypatch.setattr(main.skills, "lage", lambda: "")
    app = SimpleNamespace(instructions=KARNA, idag=SimpleNamespace(block=lambda: "IDAG"), skills_text={})
    return main.Application._instructions(app, rum)


def test_bada_motorerna_har_alla_gemensamma_delar_fore_karnan(monkeypatch):
    for namn, text in (("realtime", _realtime_instruktion(monkeypatch)),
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

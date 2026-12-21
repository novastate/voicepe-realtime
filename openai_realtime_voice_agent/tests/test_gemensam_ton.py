"""One tone for the engines that run here (Henrik 2026-12-03). The shared parts (app/providers/gemensam_ton.TON_DELAR)
must be in the final instruction, before Core's text. gpt-live-1.1 runs in Comms since US-1134 (no tone rules in its prompt)."""
from types import SimpleNamespace

from app import main
from app.providers import GEMINI, gemensam_ton

KARNA = "Du är Björn, husets björn."

def _gemini_instruktion(monkeypatch, rum=""):
    monkeypatch.setattr(main.skills, "lage", lambda: "")
    app = SimpleNamespace(instructions=KARNA, idag=SimpleNamespace(block=lambda: "IDAG"), skills_text={})
    return main.Application._instructions(app, rum)


def test_gemini_har_alla_gemensamma_delar_fore_karnan(monkeypatch):
    text = _gemini_instruktion(monkeypatch)
    assert gemensam_ton.saknade_delar(text) == []
    assert text.index(gemensam_ton.TON_PERSON) < text.index(KARNA)
    assert text.index(gemensam_ton.TON_KARNA_RUBRIK) < text.index(KARNA)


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

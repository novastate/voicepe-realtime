"""One engine per device for a side-by-side day (DEVICE_PROVIDERS). No way back: a pinned engine that fails stays pinned."""
import pytest

from app import providers
from app.providers import device_provider


@pytest.fixture(autouse=True)
def _rent(monkeypatch):
    monkeypatch.setenv("DEVICE_PROVIDERS", "koket=openai_live,kontoret=gemini,kallaren=finnsinte")


def test_en_enhet_kan_fastnaglas_pa_en_motor():
    assert device_provider("koket") == "openai_live" and device_provider("kontoret") == "gemini"


def test_okand_enhet_foljer_routern():
    assert device_provider("vardagsrummet") is None


def test_en_borttagen_eller_okand_motor_ger_ingen_session_och_aldrig_routern(monkeypatch, caplog):
    """A leftover kontoret=openai_live_11 must not send the office to the router's engine."""
    import logging
    caplog.set_level(logging.ERROR)
    with pytest.raises(providers.OkandMotor):
        device_provider("kallaren")
    monkeypatch.setenv("DEVICE_PROVIDERS", "koket=gemini,kontoret=openai_live_11")
    with pytest.raises(providers.OkandMotor):
        device_provider("kontoret")
    assert "unknown engine 'openai_live_11'" in caplog.text and "does not start" in caplog.text
    assert device_provider("koket") == "gemini"


def test_utan_inställning_foljer_alla_routern(monkeypatch):
    monkeypatch.delenv("DEVICE_PROVIDERS")
    assert device_provider("koket") is None


def test_det_finns_ingen_reservvag_for_en_fastnaglad_enhet():
    """Henrik 2026-12-20: no fallback on our own initiative. The hand-over class and its pause are gone."""
    assert not hasattr(providers, "EnhetsRouter") and not hasattr(providers, "_ENHET_FEL")


def test_fastnaglad_enhet_ar_kvar_oavsett_tidigare_fel(monkeypatch):
    monkeypatch.setenv("DEVICE_PROVIDER_PAUS_MIN", "10")
    assert device_provider("koket") == "openai_live" and device_provider("koket") == "openai_live"

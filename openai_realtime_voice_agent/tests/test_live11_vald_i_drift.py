"""An engine this build does not know must never be dropped silently.

2026-12-19: /etc/raawr-rostagent.env said DEVICE_PROVIDERS=koket=gemini,kontoret=openai_live_11, but the deployed main
had no openai_live_11. device_provider() skipped the pin without a word and the office ran Gemini with a male voice for
days. Since US-1134 Kontoret is served by Comms' audio bridge and this build has no openai_live_11 on purpose: a leftover
line in the env must give a WARNING at startup and follow the router, never a silent skip.
"""
import logging

import pytest

from app import providers
from app.providers import device_provider, okanda_device_providers

DRIFTRADEN = "koket=gemini,kontoret=openai_live_11"


@pytest.fixture(autouse=True)
def _rent(monkeypatch):
    monkeypatch.setattr(providers, "_ENHET_FEL", {})
    monkeypatch.setattr(providers, "_OKAND_VARNAD", set())


def test_kvarlamnad_driftrad_for_kontoret_ger_varning_och_foljer_routern(monkeypatch, caplog):
    monkeypatch.setenv("DEVICE_PROVIDERS", DRIFTRADEN)
    with caplog.at_level(logging.WARNING, logger=providers.logger.name):
        assert okanda_device_providers() == ["kontoret=openai_live_11"]
        assert device_provider("kontoret") is None
        assert device_provider("koket") == "gemini"
    assert any("unknown engine in 'kontoret=openai_live_11'" in r.getMessage() for r in caplog.records)


def test_okand_motor_loggar_warning_vid_start_och_vid_val(monkeypatch, caplog):
    monkeypatch.setenv("DEVICE_PROVIDERS", "koket=gemini,kontoret=openai_live_99")
    with caplog.at_level(logging.WARNING, logger=providers.logger.name):
        assert okanda_device_providers() == ["kontoret=openai_live_99"]
        assert device_provider("kontoret") is None    # still follows the router ...
        assert device_provider("kontoret") is None
    varningar = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert sum("DEVICE_PROVIDERS: unknown engine in 'kontoret=openai_live_99'" in v for v in varningar) == 1  # startup
    assert sum("kontoret: DEVICE_PROVIDERS names unknown engine 'openai_live_99'" in v for v in varningar) == 1  # wake, once

"""The office pin to gpt-live-1.1 must take effect, and an engine this build does not know must never be dropped silently.

2026-12-19: /etc/raawr-rostagent.env said DEVICE_PROVIDERS=koket=gemini,kontoret=openai_live_11, but the deployed main
had no openai_live_11. device_provider() skipped the pin without a word and the office ran Gemini with a male voice for
days. These tests use the production env line as it stands on core.
"""
import logging

import pytest

from app import providers
from app.providers import (GEMINI, OPENAI_LIVE_11, ProviderOptions, build_service, device_provider,
                           okanda_device_providers)
from app.providers.openai_live_11 import OpenAILive11Service

DRIFTRADEN = "koket=gemini,kontoret=openai_live_11"


@pytest.fixture(autouse=True)
def _rent(monkeypatch, tmp_path):
    monkeypatch.setattr(providers, "_ENHET_FEL", {})
    monkeypatch.setattr(providers, "_OKAND_VARNAD", set())
    monkeypatch.setenv("LIVE11_ROST_FIL", str(tmp_path / "rost.json"))


def test_driftraden_valjer_live11_for_kontoret_och_bygger_den_med_rosten_marin(monkeypatch):
    monkeypatch.setenv("DEVICE_PROVIDERS", DRIFTRADEN)
    monkeypatch.setenv("OPENAI_LIVE11_VOICES", "marin")
    motor = device_provider("kontoret")
    assert motor == OPENAI_LIVE_11                      # not None: None means "follow the router" = Gemini
    assert device_provider("koket") == GEMINI
    s = build_service(motor, ProviderOptions(api_key="k", model="", voice="", instructions="x"), [])
    assert isinstance(s, OpenAILive11Service)
    assert s.session_config()["audio"]["output"] == {"voice": "marin"}


def test_driftraden_ger_ingen_varning(monkeypatch, caplog):
    monkeypatch.setenv("DEVICE_PROVIDERS", DRIFTRADEN)
    with caplog.at_level(logging.WARNING, logger=providers.logger.name):
        assert okanda_device_providers() == []
        device_provider("kontoret")
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]


def test_okand_motor_loggar_warning_vid_start_och_vid_val(monkeypatch, caplog):
    monkeypatch.setenv("DEVICE_PROVIDERS", "koket=gemini,kontoret=openai_live_99")
    with caplog.at_level(logging.WARNING, logger=providers.logger.name):
        assert okanda_device_providers() == ["kontoret=openai_live_99"]
        assert device_provider("kontoret") is None    # still follows the router ...
        assert device_provider("kontoret") is None
    varningar = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert sum("DEVICE_PROVIDERS: unknown engine in 'kontoret=openai_live_99'" in v for v in varningar) == 1  # startup
    assert sum("kontoret: DEVICE_PROVIDERS names unknown engine 'openai_live_99'" in v for v in varningar) == 1  # wake, once

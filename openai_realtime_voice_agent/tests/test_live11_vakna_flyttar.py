"""When gpt-live-1.1 cannot connect, or never starts its session, the pinned office moves to the router's engine.

P1 in Codex's review of #162: a connect error or a timeout set no refusal (`vagran`), so ConnectionRecovery.vakna
reported nothing and the office stayed pinned to a Live that never answered. These run the real engine against a real
socket (refused port, or a fake Live that never says session.started) through the real ConnectionRecovery and the
real EnhetsRouter that serve_connection gives a pinned device.
"""
import asyncio
import json
import socket
from unittest.mock import AsyncMock

import pytest
from websockets.asyncio.server import serve

from app import providers
from app.provider_router import ProviderRouter
from app.providers import OPENAI_LIVE_11, EnhetsRouter, ProviderOptions, build_service, device_provider
from app.providers import openai_live, openai_live_11
from app.providers.sovlage import Budget, SovlageMixin
from app.websocket_handler import ConnectionRecovery


@pytest.fixture(autouse=True)
def _rent(tmp_path, monkeypatch):
    monkeypatch.setattr(SovlageMixin, "budget", Budget(path=str(tmp_path / "moln.json"), today=lambda: "d"))
    monkeypatch.setattr(openai_live, "OPENAI_BUDGET", Budget(path=str(tmp_path / "oa.json"), today=lambda: "d"))
    monkeypatch.setenv("LIVE11_ROST_FIL", str(tmp_path / "rost.json"))
    monkeypatch.setattr(openai_live_11, "_ROST_MINNE", {"nr": -1})
    monkeypatch.setattr(providers, "_ENHET_FEL", {})
    monkeypatch.setenv("DEVICE_PROVIDERS", "koket=gemini,kontoret=openai_live_11")
    openai_live._Las.agare = None
    yield
    openai_live._Las.agare = None


def _live11(url):
    s = build_service(OPENAI_LIVE_11, ProviderOptions(api_key="k", model="", voice="", instructions="x"), [])
    s._url = url
    s.frames = []
    return s


def _stangd_port() -> str:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return f"ws://127.0.0.1:{sock.getsockname()[1]}"   # closed again: connect is refused


async def _tyst_live():
    """A Live that accepts the socket and never answers session.start."""
    async def handler(ws):
        async for _ in ws:
            pass
    server = await serve(handler, "127.0.0.1", 0)
    return server, f"ws://127.0.0.1:{server.sockets[0].getsockname()[1]}"


async def _vakna_kontoret(service, vakna_timeout=None):
    assert device_provider("kontoret") == OPENAI_LIVE_11
    router = ProviderRouter("gemini", "xai", probe=lambda e: True)
    flytt = AsyncMock()
    r = ConnectionRecovery(service, provider=OPENAI_LIVE_11, router=EnhetsRouter(router, "kontoret"), on_failover=flytt)
    if vakna_timeout is not None:
        r.VAKNA_TIMEOUT_S = vakna_timeout
    await r.vakna()
    await asyncio.sleep(0.05)
    return flytt


@pytest.mark.asyncio
async def test_anslutningsfel_flyttar_kontoret_till_gemini():
    s = _live11(_stangd_port())
    flytt = await _vakna_kontoret(s)
    assert s.vagran == "anslutning" and s.sover is True
    flytt.assert_awaited_once()                       # the connection is rebuilt ...
    assert device_provider("kontoret") is None        # ... on the router's engine (Gemini): the pin is paused
    assert openai_live._Las.agare is None


@pytest.mark.asyncio
async def test_session_som_aldrig_startar_flyttar_kontoret_till_gemini():
    server, url = await _tyst_live()
    async with server:
        s = _live11(url)
        flytt = await _vakna_kontoret(s)
    assert s.vagran == "timeout" and s.sover is True
    flytt.assert_awaited_once()
    assert device_provider("kontoret") is None


@pytest.mark.asyncio
async def test_yttre_tidsgrans_flyttar_kontoret_till_gemini():
    server, url = await _tyst_live()
    async with server:
        s = _live11(url)
        flytt = await _vakna_kontoret(s, vakna_timeout=0.3)   # the outer limit fires before the engine's own wait
    assert s.sover is True and openai_live._Las.agare is None
    flytt.assert_awaited_once()
    assert device_provider("kontoret") is None


@pytest.mark.asyncio
async def test_lyckad_vakning_flyttar_ingenting():
    async def handler(ws):
        async for raw in ws:
            if json.loads(raw)["type"] == "session.start":
                await ws.send(json.dumps({"type": "session.started", "session": {"id": "s1"}}))
    server = await serve(handler, "127.0.0.1", 0)
    async with server:
        s = _live11(f"ws://127.0.0.1:{server.sockets[0].getsockname()[1]}")
        flytt = await _vakna_kontoret(s)
        assert s.sover is False and s.vagran is None
        flytt.assert_not_awaited()
        assert device_provider("kontoret") == OPENAI_LIVE_11
        await s.sova("klar")


def test_openai_taket_raknar_inte_bokford_tid_tva_ganger(monkeypatch):
    """Codex P2 on #162: a call that has run 4 min, all of it already booked, is 4 min on the ledger, not 8."""
    import time
    monkeypatch.setenv("OPENAI_MAX_MINUTER_PER_DAG", "6")
    monkeypatch.setenv("MOLN_MAX_MINUTER_PER_DAG", "120")
    s = _live11("ws://x")
    s.sover = False
    nu = time.monotonic()
    s._uppkopplad_sedan = nu - 240
    s._bokfort_till = None
    s.bokfor_lopande()                                  # books the 4 min on both ledgers
    assert 239 < openai_live.OPENAI_BUDGET.anvant() < 245
    assert s.over_budget() is False                     # 4 + 0 < 6 (oppen_tid made it 4 + 4 >= 6)


def test_hord_text_loggas_aldrig_i_websocket_handler():
    """US-1080 / Codex P2 on #162: heard text goes through dolj(), never !r, in the handler's log lines."""
    import re
    from pathlib import Path
    kalla = Path(__file__).resolve().parent.parent / "app" / "websocket_handler.py"
    rader = [r for r in kalla.read_text().splitlines()
             if "logger." in r and re.search(r"\{(text|tidig|sen|hort)!r\}", r)]
    assert rader == []

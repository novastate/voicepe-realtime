"""One model in the room (Henrik 2026-12-20): gpt-realtime hears, chooses search/execute against Core's agent API, speaks.

AC-1: a sentence is ONE model call chain in gpt-realtime, one log line per tool call with model, tool and ms.
AC-2: search + execute go to Core's agent API through Comms' door, never to a Claude turn (/fraga).
AC-3: nothing in the office's path is a fast road, a local tool or a second model.
Core's refusals (locks, alarms, cameras on the voice channel) reach the model as refusals, never as success.
"""
import inspect
import json
import logging
import pathlib
import re
from types import SimpleNamespace

import httpx
import pytest

from app import agent_api, ha_api
from app.providers import OPENAI_REALTIME, PROVIDERS, ProviderOptions, build_service, input_sample_rate, self_heals, supports_client_events
from tests.test_provider_selection import _bare_app

APP = pathlib.Path(__file__).resolve().parent.parent / "app"


@pytest.fixture(autouse=True)
def _door(monkeypatch):
    monkeypatch.setenv("HA_API_URL", "http://comms.test:3500/kanal/rost/kontoret/api")
    monkeypatch.setenv("COMMS_NYCKEL", "rumsnyckel")
    monkeypatch.delenv("AGENT_API_URL", raising=False)


def _klient(svar, sett):
    def handler(request: httpx.Request) -> httpx.Response:
        sett.append(request)
        return svar(request) if callable(svar) else svar
    return httpx.AsyncClient(transport=httpx.MockTransport(handler))


async def _kor(svar, vag="execute", falt=None):
    sett = []
    falt = falt or {"name": "ljus", "arguments": {"rum": "kontoret"}}
    async with _klient(svar, sett) as k:
        return await agent_api.kor(vag, falt, "tur-1", "kontoret", klient=k), sett


# --- the engine and its two tools -------------------------------------------------------------------------------------

def test_motorn_finns_och_gpt_live_11_ar_borta():
    assert OPENAI_REALTIME in PROVIDERS and "openai_live_11" not in PROVIDERS
    assert input_sample_rate(OPENAI_REALTIME) == 24000 and not self_heals(OPENAI_REALTIME)
    assert supports_client_events(OPENAI_REALTIME)
    s = build_service(OPENAI_REALTIME, ProviderOptions(api_key="k", model="gpt-realtime-2", voice="marin", instructions="x"),
                      agent_api.VERKTYG)
    assert type(s).__name__ == "SafeRealtimeLLMService"


@pytest.mark.asyncio
async def test_sessionen_har_exakt_search_och_execute_och_inget_annat(monkeypatch):
    app = _bare_app(OPENAI_REALTIME)
    app.model, app.voice, app.openai_api_key = "gpt-realtime-2", "marin", "k"
    from app.device_registry import DeviceConnection

    class _Sock:
        async def close(self, *a, **k): pass

    # Everything the other engines would add is switched on: none of it may reach this session.
    app.enable_web_search = app.enable_disconnect_tool = True
    app.mcp_client = object()   # would be asked for HA's tools; the one-model path never asks
    async def instr(rum=""):
        return "PERSONA FRÅN COMMS"
    monkeypatch.setattr(agent_api, "hamta_instruktioner", instr)
    c = DeviceConnection(device_id="kontoret", websocket=_Sock())
    c.provider = OPENAI_REALTIME
    c.phase_emitter = SimpleNamespace(phase="idle", note_follow_up_requested=lambda: None)
    service = await app.create_service(c)
    assert [t["name"] for t in service._session_properties.tools] == ["search", "execute"]
    assert sorted(n for n in service._functions if n) == ["execute", "search"]
    instr = service._session_properties.instructions
    assert instr.startswith("PERSONA FRÅN COMMS") and "bjorn" not in instr.lower()   # Comms' text, not /bjorn, not the old tone
    assert service.halsa_vid_start is True
    assert service.early_ack is None   # no cached "Jag kollar" clip in another voice
    assert service.on_svar_klart is not None   # the follow-up window comes from the end of an answer, not from a tool


# --- the road to Core -------------------------------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_anropet_gar_till_comms_dorr_med_rummets_nyckel_och_aldrig_till_fraga():
    (text, utfall), sett = await _kor(httpx.Response(200, json={"text": "Tänt."}))
    assert utfall == "ok" and text == agent_api.SVAR_RAM + "Tänt."
    r = sett[0]
    assert str(r.url) == "http://comms.test:3500/kanal/rost/kontoret/agent/execute"
    assert r.headers["x-raawr-nyckel"] == "rumsnyckel"
    assert json.loads(r.content) == {"turId": "tur-1", "name": "ljus", "arguments": {"rum": "kontoret"}}
    assert "fraga" not in str(r.url) and "authorization" not in r.headers   # no Core key and no proof written here


@pytest.mark.asyncio
async def test_search_skickar_query():
    (_, utfall), sett = await _kor(httpx.Response(200, json={"text": "ljus: tänd"}), vag="search", falt={"query": "tänd lampan"})
    assert utfall == "ok" and str(sett[0].url).endswith("/agent/search") and json.loads(sett[0].content)["query"] == "tänd lampan"


def test_agent_url_kan_sattas_och_annars_harleds():
    assert agent_api.agent_url() == "http://comms.test:3500/kanal/rost/kontoret/agent"


@pytest.mark.asyncio
@pytest.mark.parametrize("status", [400, 403])
async def test_grindens_nej_ar_ett_nej(status):
    """Unknown person, wrong role or channel, a lock or alarm on the voice channel: Core says no, the model hears no."""
    (text, utfall), _ = await _kor(httpx.Response(status, json={"error": "Det här anropet är inte tillåtet.", "kod": "okand_person"}))
    assert utfall == "nekat" and agent_api.NEJ in text


@pytest.mark.asyncio
async def test_regelbokens_nej_med_kod_ar_ett_nej_och_aldrig_ok():
    (text, utfall), _ = await _kor(httpx.Response(200, json={"text": "Lås styrs inte från rösten.", "nej": {"kod": "chatt_sparr"}}))
    assert utfall == "nekat" and "Lås styrs inte" in text


@pytest.mark.asyncio
async def test_nej_i_fel_form_ar_ett_nej_failclosed():
    for nej in ("ja", True, {"regel": "x"}, []):
        (_, utfall), _ = await _kor(httpx.Response(200, json={"text": "x", "nej": nej}))
        assert utfall == "nekat", nej


@pytest.mark.asyncio
async def test_kraver_ja_ar_en_fraga_och_inget_nej():
    (text, utfall), _ = await _kor(httpx.Response(200, json={"text": "Vill du att jag spelar det?", "nej": {"kod": "kraver_ja"}}))
    assert utfall == "ok" and "Vill du" in text


@pytest.mark.asyncio
@pytest.mark.parametrize("svar", [
    httpx.Response(200, json={"text": "x", "fel": True}), httpx.Response(200, json={"text": "  "}),
    httpx.Response(200, json={"nej": None}), httpx.Response(200, content=b"inte json"), httpx.Response(500, json={"text": "x"}),
    httpx.Response(200, json=["text"]),
])
async def test_allt_som_inte_ar_ett_tydligt_ja_ar_fel(svar):
    (text, utfall), _ = await _kor(svar)
    assert utfall == "fel" and text in (agent_api.FEL, agent_api.NERE)


@pytest.mark.asyncio
async def test_tidsgrans_sager_att_utfallet_ar_okant():
    def _timeout(_r):
        raise httpx.ReadTimeout("x")
    (text, utfall), _ = await _kor(_timeout)
    assert utfall == "tidsgrans" and "inte" in text and "försök inte igen" in text


@pytest.mark.asyncio
async def test_nere_ger_fel_och_ingen_vag_ger_fel_utan_anrop(monkeypatch):
    def _nere(_r):
        raise httpx.ConnectError("x")
    assert (await _kor(_nere))[0] == (agent_api.NERE, "fel")
    monkeypatch.delenv("HA_API_URL")
    assert await agent_api.kor("search", {"query": "x"}, "t") == (agent_api.NERE, "fel")
    assert await agent_api.kor("fraga", {"text": "x"}, "t") == (agent_api.NERE, "fel")   # no third tool


# --- the handler: one turn id, one log line, nothing before the answer ------------------------------------------------

async def _anropa(handler, args):
    got = []

    async def cb(result, *a, **k):
        got.append(result)
    await handler(SimpleNamespace(arguments=args, result_callback=cb))
    return got[0]


@pytest.mark.asyncio
async def test_en_loggrad_per_anrop_med_motor_verktyg_utfall_och_ms(caplog, monkeypatch):
    caplog.set_level(logging.INFO)
    monkeypatch.setenv("OPENAI_MODEL", "gpt-realtime-2")
    anrop = []

    async def fake(vag, falt, tur_id, rum):
        anrop.append((vag, tur_id))
        return agent_api.SVAR_RAM + "ok", "ok"

    nr = {"v": 1}
    h = agent_api.skapa_handler("execute", "kontoret", lambda: nr["v"], kor_fn=fake)
    assert (await _anropa(h, {"name": "ljus", "arguments": {}})).endswith("ok")
    await _anropa(h, {"name": "ljus", "arguments": {}})
    rader = [r.message for r in caplog.records if r.message.startswith("📈 agent ")]
    assert len(rader) == 2
    assert re.fullmatch(r"📈 agent tool=execute motor=gpt-realtime-2 utfall=ok tur=1 ms=\d+", rader[0])
    assert anrop[0][1] == anrop[1][1]                      # the same heard turn: the same turn id (Core's per-turn count)
    nr["v"] = 2
    await _anropa(h, {"name": "ljus", "arguments": {}})
    assert anrop[2][1] != anrop[0][1]                      # a new heard turn: a new id
    assert "ljus" not in "".join(rader)                    # ids and times only, never the words


@pytest.mark.asyncio
async def test_trasiga_argument_skickas_aldrig():
    async def fake(*a, **k):
        raise AssertionError("must not be called")
    h = agent_api.skapa_handler("execute", "kontoret", kor_fn=fake)
    for args in (None, {}, {"name": "x"}, {"name": "", "arguments": {}}, {"name": "x", "arguments": "y"}, {"name": 5, "arguments": {}}):
        assert await _anropa(h, args) == agent_api.FEL
    s = agent_api.skapa_handler("search", "kontoret", kor_fn=fake)
    assert await _anropa(s, {"query": 3}) == agent_api.FEL


# --- what is gone (AC-3: git grep shows no fast path in the office's path) ---------------------------------------------

def test_delegeringen_och_snabbvagen_ar_borta():
    kalla = {p.name: p.read_text() for p in APP.rglob("*.py")}
    for namn in ("openai_live_11.py", "live_delegering.py"):
        assert namn not in kalla
    for namn, text in kalla.items():
        for spar in ("live_delegering", "openai_live_11", "OPENAI_LIVE_11", "_snabbvag", "LIVE11_SNABBVAG", "koppla_live11"):
            assert spar not in text, f"{namn}: {spar}"


def test_agent_vagen_nar_aldrig_en_andra_modell_eller_en_snabbvag():
    text = inspect.getsource(agent_api)
    for forbidden in ("/fraga", "bana0", "klockan", "re.compile", "fnmatch", "anthropic", "responses", "chat/completions"):
        assert forbidden not in text, forbidden
    # No word in what was said decides anything: the module reads no transcript at all.
    assert "transcript" not in text and "tur_text" not in text


def test_bana0_ligger_inte_framfor_den_enda_modellen():
    src = (APP / "websocket_handler.py").read_text()
    efter = src.split("# Bana 0 (raawr US-016), on either engine")[1]
    villkor = efter[efter.index("if (") : efter.index("host, port = self.bana0_stt")]
    assert "provider != OPENAI_REALTIME" in villkor and "self.bana0_stt is not None" in villkor


# --- the persona comes from Comms, and nothing stands in for it ---------------------------------------------------------

async def _instr(svar):
    sett = []
    async with _klient(svar, sett) as k:
        try:
            return await agent_api.hamta_instruktioner("kontoret", klient=k), sett
        except agent_api.AgentInstruktionerSaknas as e:
            return e, sett


@pytest.mark.asyncio
async def test_instruktionerna_hamtas_fran_comms_med_rummets_nyckel():
    text, sett = await _instr(httpx.Response(200, json={"instruktioner": "  Du är Barbro.  "}))
    assert text == "Du är Barbro."
    assert str(sett[0].url) == "http://comms.test:3500/kanal/rost/kontoret/agent/instruktioner"
    assert sett[0].method == "GET" and sett[0].headers["x-raawr-nyckel"] == "rumsnyckel"


@pytest.mark.asyncio
@pytest.mark.parametrize("svar", [
    httpx.Response(200, json={"instruktioner": ""}), httpx.Response(200, json={"instruktioner": "  "}),
    httpx.Response(200, json={"instruktioner": 5}), httpx.Response(200, json={}), httpx.Response(200, json=["x"]),
    httpx.Response(200, content=b"nej"), httpx.Response(404, json={"instruktioner": "Du är Barbro."}),
    httpx.Response(503, json={"instruktioner": "Du är Barbro."}),
])
async def test_saknade_instruktioner_ger_fel_och_ingen_ersattning(svar, caplog):
    caplog.set_level(logging.ERROR)
    e, _ = await _instr(svar)
    assert isinstance(e, agent_api.AgentInstruktionerSaknas) and "session not started" in caplog.text


@pytest.mark.asyncio
async def test_comms_nere_eller_utan_vag_ger_fel(monkeypatch):
    def _nere(_r):
        raise httpx.ConnectError("x")
    e, _ = await _instr(_nere)
    assert isinstance(e, agent_api.AgentInstruktionerSaknas)
    monkeypatch.delenv("HA_API_URL")
    with pytest.raises(agent_api.AgentInstruktionerSaknas):
        await agent_api.hamta_instruktioner("kontoret")


@pytest.mark.asyncio
async def test_sessionen_startar_inte_utan_instruktioner(monkeypatch):
    app = _bare_app(OPENAI_REALTIME)
    app.model, app.voice, app.openai_api_key = "gpt-realtime-2", "marin", "k"
    from app.device_registry import DeviceConnection

    async def saknas(rum=""):
        raise agent_api.AgentInstruktionerSaknas("x")
    monkeypatch.setattr(agent_api, "hamta_instruktioner", saknas)
    c = DeviceConnection(device_id="kontoret", websocket=None)
    c.provider = OPENAI_REALTIME
    with pytest.raises(agent_api.AgentInstruktionerSaknas):
        await app.create_service(c)
    assert app.session_manager.get_current_service("kontoret") is None


# --- no hand-over to another engine for a pinned room -------------------------------------------------------------------

@pytest.mark.asyncio
async def test_motorn_som_inte_gar_att_na_ger_en_loggrad_och_en_talad_rad_och_ingen_flytt(caplog):
    from app.websocket_handler import ConnectionRecovery, WebSocketHandler
    sagt = []
    h = WebSocketHandler.__new__(WebSocketHandler)

    async def say(text, device, **k):
        sagt.append((text, device))
    h.say = say
    caplog.set_level(logging.WARNING)
    c = SimpleNamespace(device_id="kontoret", provider=OPENAI_REALTIME)
    flyttad = []

    async def flytt():
        flyttad.append(1)
    rec = ConnectionRecovery(SimpleNamespace(), provider=OPENAI_REALTIME, router=None, on_failover=flytt,
                             on_unreachable=lambda: h._sag_kan_inte_ansluta(c))
    assert await rec._report("socket closed") is False
    assert sagt == [("Jag kan inte ansluta just nu.", "kontoret")]
    assert "cannot connect — no fallback" in caplog.text and flyttad == []


def test_ett_pinnat_rum_far_ingen_router_i_sin_aterhamtning():
    src = (APP / "websocket_handler.py").read_text()
    assert "connection.provider == OPENAI_REALTIME) else self.router)" in src
    assert "EnhetsRouter" not in src


def test_en_session_med_openai_realtime_som_huvudmotor_far_ingen_router_och_byter_aldrig_motor():
    src = (APP / "websocket_handler.py").read_text()
    assert "OPENAI_REALTIME if (self.router is not None and getattr(self.router, \"primary\", None) == OPENAI_REALTIME)" in src
    assert "connection.provider == OPENAI_REALTIME) else self.router)" in src

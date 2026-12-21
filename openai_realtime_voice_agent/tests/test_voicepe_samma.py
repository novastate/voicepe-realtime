"""Voice PE som appens röst (Henrik 2026-12-21: "se till så Voice PE får samma").

Kontoret kör gpt-live-1.1. Efter den här ändringen:
- Live har exakt två verktyg, search och execute, mot Comms dörr (`/kanal/rost/<rum>/agent/*`), inte en Core-tur via /fraga.
- Persona och verktygsregler kommer från Comms (`/agent/instruktioner`); utan dem startar ingen session.
- Mellanrad kommer bara från koden, när execute tar mer än 1,5 s. Ingen fyllnadsfras från modellen eller från fasta klipp.
- Ingen regex-snabbväg, ingen klient-delegering, inga fasta early_ack-fraser.
"""
import asyncio
import inspect
import json
import logging
import pathlib
import re
from types import SimpleNamespace

import httpx
import pytest

from app import agent_api
from app.providers import OPENAI_LIVE_11, ProviderOptions, build_service
from app.providers import openai_live_11
from tests.test_openai_live_11 import FakeLive, _server, _service, _vant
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
        if callable(svar):
            return svar(request)
        return svar
    return httpx.AsyncClient(transport=httpx.MockTransport(handler))


async def _kor(svar, vag="execute", falt=None):
    sett = []
    falt = falt or {"name": "ljus", "arguments": {"rum": "kontoret"}}
    async with _klient(svar, sett) as k:
        return await agent_api.kor(vag, falt, "tur-1", "kontoret", klient=k), sett


# --- Live's session: two tools, Comms' text first, no acknowledgement from Live -------------------------------------

def test_sessionen_har_responses_delegering_med_exakt_search_och_execute():
    s = build_service(OPENAI_LIVE_11, ProviderOptions(api_key="k", model="", voice="", instructions="PERSONA FRÅN COMMS"),
                      agent_api.VERKTYG)
    cfg = s.session_config()
    d = cfg["delegation"]
    assert d["type"] == "responses"
    assert [t["name"] for t in d["responses"]["tools"]] == ["search", "execute"]
    assert "acknowledgement_delay_ms" not in json.dumps(cfg)   # Live's own automatic "Jag kollar" is gone
    assert cfg["instructions"].startswith("PERSONA FRÅN COMMS")   # Comms' text first, the engine's policies after
    assert cfg["instructions"].index("Backchannel policy:") > cfg["instructions"].index("PERSONA FRÅN COMMS")
    assert "Delegation policy" not in cfg["instructions"] and "Björn" not in cfg["instructions"]


@pytest.mark.asyncio
async def test_create_service_ger_live_bara_search_execute_och_comms_text(monkeypatch):
    from app.device_registry import DeviceConnection

    app = _bare_app(OPENAI_LIVE_11)
    app.openai_api_key = "k"
    app.openai_live11_model, app.openai_live11_voice = "gpt-live-1.1", "marin"
    app.enable_web_search = app.enable_disconnect_tool = True   # what the other engines would add: none of it reaches Live
    app.mcp_client = object()                                    # would be asked for HA's tools; never asked

    async def instr(rum=""):
        return "PERSONA FRÅN COMMS"
    monkeypatch.setattr(agent_api, "hamta_instruktioner", instr)

    class _Sock:
        async def close(self, *a, **k):
            pass

    c = DeviceConnection(device_id="kontoret", websocket=_Sock())
    c.provider = OPENAI_LIVE_11
    c.phase_emitter = SimpleNamespace(phase="idle", note_follow_up_requested=lambda: None)
    service = await app.create_service(c)
    assert sorted(n for n in service._functions if n) == ["execute", "search"]
    assert [t["name"] for t in service.session_config()["delegation"]["responses"]["tools"]] == ["search", "execute"]
    assert service.session_config()["instructions"].startswith("PERSONA FRÅN COMMS")
    assert service.early_ack is None if hasattr(service, "early_ack") else True


@pytest.mark.asyncio
async def test_sessionen_startar_inte_utan_instruktioner_fran_comms(monkeypatch):
    from app.device_registry import DeviceConnection

    app = _bare_app(OPENAI_LIVE_11)
    app.openai_api_key = "k"
    app.openai_live11_model, app.openai_live11_voice = "gpt-live-1.1", "marin"

    async def saknas(rum=""):
        raise agent_api.AgentInstruktionerSaknas("x")
    monkeypatch.setattr(agent_api, "hamta_instruktioner", saknas)
    c = DeviceConnection(device_id="kontoret", websocket=None)
    c.provider = OPENAI_LIVE_11
    with pytest.raises(agent_api.AgentInstruktionerSaknas):
        await app.create_service(c)
    assert app.session_manager.get_current_service("kontoret") is None


# --- Live asks for a tool; the result goes back; the same road as in the app ------------------------------------------

@pytest.mark.asyncio
async def test_live_ber_om_execute_och_resultatet_gar_tillbaka_som_function_call_output():
    fake = FakeLive()
    server, url = await _server(fake)
    async with server:
        s = _service(url)
        anrop = []

        async def handler(params):
            anrop.append((params.function_name, params.arguments))
            await params.result_callback("Verktygssvar: tänt.")

        s.register_function("execute", handler)
        await s.vakna()
        await fake.conn.send(json.dumps({"type": "response.event", "delegation_id": "d1", "event": {
            "type": "response.output_item.done",
            "item": {"type": "function_call", "call_id": "c1", "name": "execute",
                     "arguments": json.dumps({"name": "ljus", "arguments": {"rum": "kontoret"}})}}}))
        assert await _vant(lambda: any(e["type"] == "response.create" for e in fake.seen))
        ut = [e for e in fake.seen if e["type"] == "response.item.create"][0]["item"]
        assert ut == {"type": "function_call_output", "call_id": "c1", "output": "Verktygssvar: tänt."}
        assert anrop == [("execute", {"name": "ljus", "arguments": {"rum": "kontoret"}})]
        assert [e for e in fake.seen if e["type"] == "session.start"][0]["session"]["delegation"]["type"] == "responses"
        await s.sova("klar")


# --- the road to Core: Comms' door, never /fraga ----------------------------------------------------------------------

@pytest.mark.asyncio
async def test_anropet_gar_till_comms_dorr_med_rummets_nyckel_och_aldrig_till_fraga():
    (text, utfall), sett = await _kor(httpx.Response(200, json={"text": "Tänt."}))
    assert utfall == "ok" and text == agent_api.SVAR_RAM + "Tänt."
    r = sett[0]
    assert str(r.url) == "http://comms.test:3500/kanal/rost/kontoret/agent/execute"
    assert r.headers["x-raawr-nyckel"] == "rumsnyckel"
    assert json.loads(r.content) == {"turId": "tur-1", "name": "ljus", "arguments": {"rum": "kontoret"}}
    assert "fraga" not in str(r.url) and "authorization" not in r.headers


@pytest.mark.asyncio
async def test_search_skickar_query():
    (_, utfall), sett = await _kor(httpx.Response(200, json={"text": "julgran: Advent uterum 1"}), vag="search",
                                   falt={"query": "julgranen"})
    assert utfall == "ok" and str(sett[0].url).endswith("/agent/search") and json.loads(sett[0].content)["query"] == "julgranen"


@pytest.mark.asyncio
@pytest.mark.parametrize("status", [400, 403])
async def test_grindens_nej_ar_ett_nej(status):
    (text, utfall), _ = await _kor(httpx.Response(status, json={"error": "nej", "kod": "okand_person"}))
    assert utfall == "nekat" and agent_api.NEJ in text


@pytest.mark.asyncio
async def test_regelbokens_nej_ar_ett_nej_aven_i_fel_form():
    for nej in ({"kod": "chatt_sparr"}, "ja", True, {"regel": "x"}, []):
        (_, utfall), _ = await _kor(httpx.Response(200, json={"text": "Lås styrs inte från rösten.", "nej": nej}))
        assert utfall == "nekat", nej
    (_, utfall), _ = await _kor(httpx.Response(200, json={"text": "Vill du det?", "nej": {"kod": "kraver_ja"}}))
    assert utfall == "ok"


@pytest.mark.asyncio
@pytest.mark.parametrize("svar", [
    httpx.Response(200, json={"text": "x", "fel": True}), httpx.Response(200, json={"text": "  "}),
    httpx.Response(200, content=b"inte json"), httpx.Response(500, json={"text": "x"}), httpx.Response(200, json=["text"]),
])
async def test_allt_som_inte_ar_ett_tydligt_ja_ar_fel(svar):
    (text, utfall), _ = await _kor(svar)
    assert utfall == "fel" and text in (agent_api.FEL, agent_api.NERE)


@pytest.mark.asyncio
async def test_tidsgrans_sager_att_utfallet_ar_okant():
    def _timeout(_r):
        raise httpx.ReadTimeout("x")
    (text, utfall), _ = await _kor(_timeout)
    assert utfall == "tidsgrans" and "försök inte igen" in text


# --- the handler: one turn id, one log line, trasiga argument skickas aldrig ------------------------------------------

async def _anropa(handler, args):
    got = []

    async def cb(result, *a, **k):
        got.append(result)
    await handler(SimpleNamespace(arguments=args, result_callback=cb))
    return got[0]


@pytest.mark.asyncio
async def test_en_loggrad_per_anrop_utan_ord_och_samma_tur_ger_samma_id(caplog):
    caplog.set_level(logging.INFO)
    anrop = []

    async def fake(vag, falt, tur_id, rum):
        anrop.append(tur_id)
        return agent_api.SVAR_RAM + "ok", "ok"

    nr = {"v": 1}
    h = agent_api.skapa_handler("execute", "kontoret", lambda: nr["v"], kor_fn=fake)
    await _anropa(h, {"name": "julgran", "arguments": {}})
    await _anropa(h, {"name": "julgran", "arguments": {}})
    nr["v"] = 2
    await _anropa(h, {"name": "julgran", "arguments": {}})
    assert anrop[0] == anrop[1] and anrop[2] != anrop[0]
    rader = [r.message for r in caplog.records if r.message.startswith("📈 agent ")]
    assert len(rader) == 3 and re.fullmatch(r"📈 agent tool=execute motor=gpt-live-1.1 utfall=ok tur=1 ms=\d+", rader[0])
    assert "julgran" not in "".join(rader)


@pytest.mark.asyncio
async def test_trasiga_argument_skickas_aldrig():
    async def fake(*a, **k):
        raise AssertionError("must not be called")
    h = agent_api.skapa_handler("execute", "kontoret", kor_fn=fake)
    for args in (None, {}, {"name": "x"}, {"name": "", "arguments": {}}, {"name": "x", "arguments": "y"}):
        assert await _anropa(h, args) == agent_api.FEL


# --- the wait line: from the code, only after 1.5 s, once, only for execute --------------------------------------------

@pytest.mark.asyncio
async def test_mellanrad_kommer_fran_koden_bara_nar_execute_drojer():
    skickat = []

    async def mellan(text):
        skickat.append(text)
        return True

    async def langsam(vag, falt, tur_id, rum):
        await asyncio.sleep(0.12)
        return agent_api.SVAR_RAM + "klart", "ok"

    async def snabb(vag, falt, tur_id, rum):
        return agent_api.SVAR_RAM + "klart", "ok"

    arg = {"name": "x", "arguments": {}}
    h = agent_api.skapa_handler("execute", "kontoret", kor_fn=snabb, mellan=mellan, mellan_ms=50)
    await _anropa(h, arg)
    await asyncio.sleep(0.1)
    assert skickat == []                                   # a fast tool: nothing is said
    h = agent_api.skapa_handler("execute", "kontoret", kor_fn=langsam, mellan=mellan, mellan_ms=50)
    await _anropa(h, arg)
    await asyncio.sleep(0.1)
    assert len(skickat) == 1                               # a slow one: one neutral line, once
    rad = skickat[0]
    assert any(f'"{r}"' in rad for r in agent_api.MELLANRADER)
    assert "Inget löfte" in rad and "utfallet" in rad
    skickat.clear()
    h = agent_api.skapa_handler("search", "kontoret", kor_fn=langsam, mellan=mellan, mellan_ms=50)
    await _anropa(h, {"query": "x"})
    assert skickat == []                                   # search is no wait line (as in the app: execute only)


def test_mellanraden_har_samma_tid_och_rader_som_appen():
    """raawr Backend/Comms/src/rost-regler.ts: MELLAN_MS 1500, three neutral lines."""
    assert agent_api.MELLAN_MS == 1500.0
    assert agent_api.MELLANRADER == ("Ett ögonblick.", "Det tar en liten stund.", "Strax.")
    for rad in agent_api.MELLANRADER:
        assert not re.search(r"kollar|ordnar|klart|fixat|tänt|släckt", rad, re.I)


@pytest.mark.asyncio
async def test_motorn_skickar_mellanraden_som_systemmeddelande_och_ber_om_svar():
    fake = FakeLive()
    server, url = await _server(fake)
    async with server:
        s = _service(url)
        assert await s.mellan("x") is False                # no session yet: nothing sent
        await s.vakna()
        assert await s.mellan(agent_api.mellanrad_text(0)) is True
        assert await _vant(lambda: any(e["type"] == "response.create" for e in fake.seen))
        post = [e for e in fake.seen if e["type"] == "response.item.create"][0]["item"]
        assert post["role"] == "system" and 'Säg bara "Ett ögonblick."' in post["content"][0]["text"]
        await s.sova("klar")


# --- the persona and the rules come from Comms, and nothing stands in for them --------------------------------------------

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
    httpx.Response(200, json={"instruktioner": ""}), httpx.Response(200, json={"instruktioner": 5}),
    httpx.Response(200, json={}), httpx.Response(200, content=b"nej"), httpx.Response(404, json={"instruktioner": "x"}),
])
async def test_saknade_instruktioner_ger_fel_och_ingen_ersattning(svar, caplog):
    caplog.set_level(logging.ERROR)
    e, _ = await _instr(svar)
    assert isinstance(e, agent_api.AgentInstruktionerSaknas) and "session not started" in caplog.text


# --- what is gone ------------------------------------------------------------------------------------------------------------

def test_snabbvagen_delegeringen_och_de_fasta_fraserna_ar_borta():
    assert not (APP / "live_delegering.py").exists()
    for namn, text in {p.name: p.read_text() for p in APP.rglob("*.py")}.items():
        for spar in ("live_delegering", "_snabbvag", "LIVE11_SNABBVAG", "_husreserv", "HUSFRAGA", "acknowledgement_delay_ms",
                     "LIVE11_ACK_MS", "EARLY_ACK_PHRASES", "ACK_FALLBACK", "ACK_BY_TOOL", "SLOW_TOOL_HINT", "with_ack_hint",
                     "ack_phrase", "LIVE11_HUVUD"):
            assert spar not in text, f"{namn}: {spar}"
    assert not hasattr(openai_live_11.OpenAILive11Service, "_snabbvag")


def test_agent_vagen_har_ingen_regex_pa_det_som_sades_och_ingen_andra_modell():
    text = inspect.getsource(agent_api)
    for forbidden in ("/fraga", "bana0", "klockan", "fnmatch", "anthropic", "chat/completions", "transcript", "tur_text"):
        assert forbidden not in text, forbidden
    assert "re.compile" not in text and "re.search" not in text

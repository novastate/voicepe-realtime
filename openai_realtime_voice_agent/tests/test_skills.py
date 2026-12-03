"""The speaker's tools through comms' skill catalogue (raawr US-098, E-07/D-27 point 5)."""
import types

import pytest

from app import skills
from tests.test_ha_tools_recovery import _connect, _tool_names
from tests.test_mcp_dorr import _Klient, _schema
from tests.test_provider_selection import _bare_app

KATALOG = [("hus", "läget i huset och att tända och släcka"), ("kalender", "läsa och ändra kalendern")]


def _app(monkeypatch, lage, katalog=KATALOG):
    if lage:
        monkeypatch.setenv("ROST_SKILLS", lage)
    else:
        monkeypatch.delenv("ROST_SKILLS", raising=False)
    svar = list(katalog) if isinstance(katalog, list) else katalog

    async def hamta(self):
        return svar() if callable(svar) else svar

    monkeypatch.setattr(skills.Katalog, "_hamta", hamta)
    app = _bare_app("openai")
    app.mcp_client = _Klient(_schema("HassTurnOn", "GetLiveContext"))
    app.dorr_client = _Klient(_schema("las_skill", "anvand_verktyg", "hus_lage", "hus_oversikt", "styr", "lage_drift"))
    return app


@pytest.mark.asyncio
async def test_ac1_sessionen_har_bara_de_fasta_verktygen(monkeypatch):
    _, service = await _connect(_app(monkeypatch, "b"))
    namn = set(_tool_names(service))
    assert {"las_skill", "anvand_verktyg", "request_follow_up", "set_timer"} <= namn
    assert namn <= skills.EGNA | skills.META, namn - skills.EGNA - skills.META


@pytest.mark.asyncio
async def test_ac1_vag_c_har_ocksa_hus_lage_och_styr(monkeypatch):
    _, service = await _connect(_app(monkeypatch, "c"))
    namn = set(_tool_names(service))
    assert {"hus_lage", "styr"} <= namn
    assert namn <= skills.EGNA | skills.META | skills.HETA


@pytest.mark.asyncio
async def test_ac1_av_ger_dagens_verktyg(monkeypatch):
    _, service = await _connect(_app(monkeypatch, ""))
    namn = set(_tool_names(service))
    assert {"HassTurnOn", "search_home", "lage_drift"} <= namn
    assert "styr" not in namn and "las_skill" not in namn


@pytest.mark.asyncio
async def test_ac1_prompten_ar_karnan_plus_en_rad_per_skill(monkeypatch):
    app = _app(monkeypatch, "b")
    await _connect(app)
    text = app._instructions("office")
    from app.providers.gemensam_ton import TON_GEMENSAM
    assert text.startswith(TON_GEMENSAM + app.instructions)   # the shared tone first, then Core's text (2026-12-03)
    assert "- hus: läget i huset" in text and "- kalender: läsa och ändra kalendern" in text
    assert "las_skill" in text and "anvand_verktyg" in text


@pytest.mark.asyncio
async def test_ac5_katalogen_nere_ger_en_session_och_en_kort_mening(monkeypatch):
    app = _app(monkeypatch, "b", katalog=None)
    _, service = await _connect(app)
    assert {"request_follow_up", "set_timer"} <= set(_tool_names(service))
    assert skills.NAS_INTE in app._instructions("office")


@pytest.mark.asyncio
async def test_ac5_senast_hamtade_katalogen_anvands_nar_comms_hickar(monkeypatch):
    svar = [KATALOG, None]
    app = _app(monkeypatch, "b", katalog=lambda: svar.pop(0))
    await _connect(app)
    await _connect(app)
    text = app._instructions("office")
    assert "- hus: läget i huset" in text and skills.NAS_INTE not in text


@pytest.mark.asyncio
async def test_ac4_ett_nej_fran_comms_nar_modellen_som_text(monkeypatch):
    """comms says no with isError: true and one short sentence; pipecat must hand the sentence on, not drop it."""
    from pipecat.services.mcp_service import MCPClient

    nej = "Det får jag inte göra härifrån."

    class _Session:
        async def call_tool(self, namn, arguments=None):
            return types.SimpleNamespace(isError=True, content=[types.SimpleNamespace(text=nej)])

    fick = []

    async def tillbaka(resultat):
        fick.append(resultat)

    klient = MCPClient.__new__(MCPClient)
    klient._tools_output_filters = {}
    await klient._call_tool(_Session(), "anvand_verktyg", {"namn": "lock_unlock", "argument": {}}, tillbaka)
    assert fick == [nej]


def test_behall_tar_comms_prefix_och_bara_det_som_ska_med(monkeypatch):
    monkeypatch.setenv("ROST_SKILLS", "b")
    assert skills.behall("rost__anvand_verktyg") and skills.behall("set_timer")
    assert not skills.behall("hus_lage") and not skills.behall("HassTurnOn")
    monkeypatch.setenv("ROST_SKILLS", "c")
    assert skills.behall("hus_lage")
    monkeypatch.setenv("ROST_SKILLS", "ja")
    assert skills.lage() == ""


def test_katalogens_adress_ligger_bredvid_api(monkeypatch):
    monkeypatch.setenv("HA_API_URL", "http://c:3500/kanal/rost/kontoret/api")
    assert skills.katalog_url() == "http://c:3500/kanal/rost/kontoret/skills"
    monkeypatch.setenv("HA_API_URL", "http://c:3500/annat")
    assert skills.katalog_url() == ""


@pytest.mark.asyncio
async def test_ac1_omhamtningen_vid_vakning_haller_ocksa_urvalet(monkeypatch):
    """HA was down when the session was built; the next wake fetches the list again, and only the fixed few go on."""
    from tests.test_fynd8_ha_borta import _Queue, _sleep_untouched

    app = _app(monkeypatch, "b")
    app.mcp_client = _Queue([RuntimeError("404 Not Found"), _schema("HassTurnOn")])
    connection, service = await _connect(app, phase="idle")
    _sleep_untouched(service)
    await app.hamta_verktyg_vid_vakning(connection)
    namn = set(_tool_names(service))
    assert "HassTurnOn" not in namn
    assert namn <= skills.EGNA | skills.META, namn - skills.EGNA - skills.META


def test_matningen_laser_verktyg_och_ratt_svar():
    """tools/skills_matning.py: the tool called (anvand_verktyg shown by the comms tool it ran) and the key."""
    import sys
    sys.path.insert(0, "tools")
    from skills_matning import anropade, ratt

    rader = [
        "x | DEBUG | ... Calling function [las_skill:call_1] with arguments {'namn': 'hus'}",
        "x | DEBUG | ... Calling function [anvand_verktyg:call_2] with arguments {'namn': 'styr', 'argument': {}}",
        "x | DEBUG | ... Calling function [homeassistant__GetLiveContext:call_3] with arguments {'domain': 'light'}",
    ]
    assert anropade(rader) == ["las_skill", "anvand_verktyg:styr", "GetLiveContext"]
    assert ratt({"vantat": ["styr"]}, ["las_skill", "anvand_verktyg:styr"], "Klart.")
    assert not ratt({"vantat": ["styr"]}, ["las_skill"], "Klart.")
    assert ratt({"vantat": ["-"], "ord": ["34"]}, [], "Det blir 34.")
    assert not ratt({"vantat": ["-"], "ord": ["34"]}, [], "Det blir 35.")
    assert not ratt({"vantat": ["-"]}, ["HassTurnOn"], "Tänt.")
    # G on US-098: silence is not right, and a read question that also switched something is wrong
    assert not ratt({"vantat": ["kalender_sok", "-"]}, [], "")
    assert ratt({"vantat": ["kalender_sok", "-"]}, [], "Du har gymnastik klockan fyra.")
    assert not ratt({"vantat": ["hus_lage"]}, ["hus_lage", "styr"], "mörkt")
    assert ratt({"vantat": ["styr"]}, ["anvand_verktyg:styr"], "Klart.")
    from skills_matning import verktygstider
    tid = ["x - INFO - ⏱ tool las_skill 40 ok", "x - INFO - ⏱ tool rost__anvand_verktyg 610 ok",
           "x - INFO - ⏱ tool homeassistant__GetLiveContext 300 fel"]
    assert verktygstider(tid, anropade(rader)) == [["las_skill", 40, "ok"], ["anvand_verktyg:styr", 610, "ok"],
                                                    ["GetLiveContext", 300, "fel"]]


@pytest.mark.asyncio
async def test_av_far_dorrens_nya_verktyg_inte_ovanpa_has(monkeypatch):
    """The door grows with Grok's tools; with ROST_SKILLS off the speaker keeps only what the door listed before."""
    app = _app(monkeypatch, "")
    app.dorr_client = _Klient(_schema("lage_drift", "hamta_svar", "styr", "hus_lage", "las_skill", "kostnad"))
    _, service = await _connect(app)
    namn = set(_tool_names(service))
    assert {"lage_drift", "hamta_svar", "HassTurnOn"} <= namn
    assert not namn & {"styr", "hus_lage", "las_skill", "kostnad"}


def test_ljuslaget_aterstalls_som_det_var():
    """tools/ljus_lage.py (B's review of #90): each light whose on/off changed goes back; the rest is left alone."""
    import sys
    sys.path.insert(0, "tools")
    from ljus_lage import andringar

    fore = {"light.kontor_fonster": "off", "light.kontor_sideboard": "on", "light.hall": "on", "light.ute": "on", "light.elsa": "unavailable"}
    efter = {"light.kontor_fonster": "on", "light.kontor_sideboard": "off", "light.hall": "off", "light.ute": "on", "light.elsa": "on"}
    # only the office is the kit's: `light.hall` changed by hand meanwhile is left alone (2026-10-18, living room)
    assert sorted(andringar(fore, efter)) == [("light.kontor_fonster", "turn_off"), ("light.kontor_sideboard", "turn_on")]


def test_ljuslagets_aterstallning_gar_genom_mcp_dorren_med_namn(monkeypatch):
    """US-098: the room's door has no light service, so the put-back is a HassTurnOn/Off MCP call by name; a name two
    lights share is reported, not guessed."""
    import sys
    sys.path.insert(0, "tools")
    import ljus_lage

    fore = {"light.kontor_a": "on", "light.kontor_b": "off", "light.kontor_c": "on", "_namn": {"light.kontor_a": "Fönster", "light.kontor_b": "Hall", "light.kontor_c": "Hall"}}
    nu = {"light.kontor_a": "off", "light.kontor_b": "on", "light.kontor_c": "off", "_namn": {"light.kontor_a": "Fönster", "light.kontor_b": "Hall", "light.kontor_c": "Hall"}}
    anrop = []
    monkeypatch.setattr(ljus_lage, "lagen", lambda: nu)
    monkeypatch.setattr(ljus_lage, "_mcp", lambda namn, arg: anrop.append((namn, arg)))
    monkeypatch.setattr(ljus_lage, "_anrop", lambda *a, **k: (_ for _ in ()).throw(AssertionError("the light service must not be used")))
    import json, tempfile
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
        json.dump(fore, f)
    monkeypatch.setattr(ljus_lage.sys, "argv", ["x", "aterstall", f.name])
    assert ljus_lage.main() == 1                       # Hall is ambiguous: reported, exit 1
    assert anrop == [("intent__HassTurnOn", {"name": "Fönster", "domain": ["light"]})]


def test_ett_misslyckat_verktyg_ar_ett_fel_och_stoppar_inte_de_andra_lamporna(monkeypatch):
    """D's review of #101: a failed MCP tool answers without a JSON-RPC error (`isError`, or `success: false` in
    content[0].text); the put-back must not read as restored, and one lamp that fails must not stop the next."""
    import io
    import json
    import sys
    import tempfile
    sys.path.insert(0, "tools")
    import pytest
    import ljus_lage

    def svar(kropp):
        return lambda req, timeout=None: io.BytesIO(json.dumps(kropp).encode())

    monkeypatch.setenv("HA_API_URL", "http://comms.test/kanal/rost/kontoret/api")
    monkeypatch.setenv("COMMS_NYCKEL", "x")
    for kropp in (
        {"jsonrpc": "2.0", "id": 1, "result": {"isError": True, "content": [{"type": "text", "text": "nej"}]}},
        {"jsonrpc": "2.0", "id": 1, "result": {"content": [{"type": "text", "text": json.dumps({"success": False, "error": "x"})}]}},
    ):
        monkeypatch.setattr(ljus_lage.urllib.request, "urlopen", svar(kropp))
        with pytest.raises(RuntimeError):
            ljus_lage._mcp("intent__HassTurnOn", {"name": "Fönster", "domain": ["light"]})
    ok = {"jsonrpc": "2.0", "id": 1, "result": {"content": [{"type": "text", "text": json.dumps({"success": True, "result": {}})}]}}
    monkeypatch.setattr(ljus_lage.urllib.request, "urlopen", svar(ok))
    ljus_lage._mcp("intent__HassTurnOn", {"name": "Fönster", "domain": ["light"]})   # a clean answer is not an error

    # main(): the first lamp fails, the second is still put back, and the exit code says something was left wrong.
    namn = {"light.kontor_a": "Fönster", "light.kontor_b": "Tak"}
    fore = {"light.kontor_a": "on", "light.kontor_b": "on", "_namn": namn}
    nu = {"light.kontor_a": "off", "light.kontor_b": "off", "_namn": namn}
    anrop = []

    def mcp(n, arg):
        anrop.append(arg["name"])
        if arg["name"] == "Fönster":
            raise RuntimeError("tool failed")

    monkeypatch.setattr(ljus_lage, "lagen", lambda: nu)
    monkeypatch.setattr(ljus_lage, "_mcp", mcp)
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
        json.dump(fore, f)
    monkeypatch.setattr(ljus_lage.sys, "argv", ["x", "aterstall", f.name])
    assert ljus_lage.main() == 1
    assert anrop == ["Fönster", "Tak"]

@pytest.mark.asyncio
async def test_verktygens_schema_far_inga_nyckelord_gemini_nekar(monkeypatch):
    """Live 2026-10-18 (raawr US-098, väg b och c): comms' `anvand_verktyg` hands out `argument` as an object with
    `propertyNames`, and Gemini Live's schema model refuses the key (pydantic `extra_forbidden`), so the session never
    connected and no turn got a sound. The keywords it does not know are dropped before the tool goes to the model."""
    import json

    from pipecat.adapters.schemas.function_schema import FunctionSchema
    from pipecat.adapters.schemas.tools_schema import ToolsSchema

    app = _app(monkeypatch, "b")
    farlig = {"type": "object", "propertyNames": {"type": "string"}, "additionalProperties": {"type": "string"},
              "properties": {"inre": {"type": "object", "propertyNames": {"type": "string"}},
                             "farg": {"type": "array", "items": [{"type": "integer", "minimum": 0, "maximum": 255}], "additionalItems": False},
                             "lista": {"anyOf": [{"type": "string"}, {"type": "object", "propertyNames": {"type": "string"}}]}}}
    app.dorr_client = _Klient(ToolsSchema(standard_tools=[
        FunctionSchema(name="anvand_verktyg", description="d", properties={"namn": {"type": "string"}, "argument": farlig},
                       required=["namn"])]))
    ut = app._ha_tool_definitions(await app._fetch_ha_tools_schema())
    text = json.dumps(ut)
    assert "propertyNames" not in text and "additionalProperties" not in text
    assert ut[0]["parameters"]["properties"]["argument"]["type"] == "object"   # the rest of the schema stays
    assert ut[0]["parameters"]["properties"]["argument"]["properties"]["inre"]["type"] == "object"
    assert ut[0]["parameters"]["properties"]["argument"]["properties"]["lista"]["anyOf"][1] == {"type": "object"}   # inside a list
    farg = ut[0]["parameters"]["properties"]["argument"]["properties"]["farg"]   # tuple-style `items` (live: color tool `farg`)
    assert farg["items"] == {"type": "integer", "minimum": 0, "maximum": 255} and "additionalItems" not in farg


def test_US_098_kitet_nar_aldrig_en_lampa_utanfor_kontoret(monkeypatch):
    """Hemma 2026-10-18: no measurement steers anything outside Kontor. Lamps the family changed meanwhile (living room,
    kitchen, hall) are never put back; the allowlist is in the code (`ar_kontor`)."""
    import json, sys, tempfile
    sys.path.insert(0, "tools")
    import ljus_lage

    namn = {"light.vardagsrum": "Vardagsrum", "light.kok": "Kök", "light.hall": "Hall", "light.kontor_fonster": "Fönster", "light.kontor_tak": "Tak"}
    fore = {"light.vardagsrum": "on", "light.kok": "on", "light.hall": "on", "light.kontor_fonster": "off", "light.kontor_tak": "on", "_namn": namn}
    nu = {"light.vardagsrum": "off", "light.kok": "off", "light.hall": "off", "light.kontor_fonster": "on", "light.kontor_tak": "off", "_namn": namn}
    anrop = []
    monkeypatch.setattr(ljus_lage, "lagen", lambda: nu)
    monkeypatch.setattr(ljus_lage, "_mcp", lambda n, a: anrop.append((n, a["name"])))
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
        json.dump(fore, f)
    monkeypatch.setattr(sys, "argv", ["ljus_lage.py", "aterstall", f.name])
    assert ljus_lage.main() == 0
    assert sorted(anrop) == [("intent__HassTurnOff", "Fönster"), ("intent__HassTurnOn", "Tak")]  # the office only
    assert ljus_lage.ar_kontor("light.kontor_fonster") and not any(ljus_lage.ar_kontor(e) for e in ("light.vardagsrum", "light.kok", "light.hall", "switch.kontor_x"))


@pytest.mark.asyncio
@pytest.mark.parametrize("lage", ["b", "c"])
async def test_klockan_nu_finns_i_skilllaget_och_ar_lokal(monkeypatch, lage):
    """Step 3 AC: the clock tool is in the list in mode c (and b), registered, and needs no network."""
    _, service = await _connect(_app(monkeypatch, lage))
    assert "klockan_nu" in set(_tool_names(service))
    assert skills.behall("klockan_nu")


def test_klockan_nu_svarar_i_svensk_tid():
    from datetime import datetime, timezone

    from app import klockan

    # 2026-11-26 23:30 UTC is 00:30 on Friday the 27th in Stockholm (CET, UTC+1)
    ut = klockan.klockan_nu(datetime(2026, 11, 26, 23, 30, tzinfo=timezone.utc))
    assert ut["tid"] == "00:30" and ut["veckodag"] == "fredag" and ut["datum"] == "27 november 2026"
    assert ut["tidszon"] == "Europe/Stockholm"
    assert ut["iso"].endswith("+01:00")
    sommar = klockan.klockan_nu(datetime(2026, 7, 1, 10, 0, tzinfo=timezone.utc))
    assert sommar["tid"] == "12:00" and sommar["iso"].endswith("+02:00")


def test_klockan_nu_gor_inget_natverksanrop(monkeypatch):
    import socket

    from app import klockan

    def forbjudet(*a, **k):
        raise AssertionError("the clock must not open a socket")

    monkeypatch.setattr(socket, "socket", forbjudet)
    assert klockan.klockan_nu()["tid"]


def test_prompten_pekar_pa_klockan_nu_och_en_hjarna_skickar_inte_tiden_till_core():
    from app import core_strom, idag

    assert "klockan_nu" in core_strom.EN_HJARNA_TILLAGG
    assert "fakta, tider" not in core_strom.EN_HJARNA_TILLAGG
    assert "aldrig via fraga_core" in core_strom.EN_HJARNA_TILLAGG


@pytest.mark.asyncio
async def test_steg4_hus_oversikt_behalls_i_lage_c_men_inte_i_b(monkeypatch):
    """Step 4 AC: the house overview tool stays on the session in mode c (not in b), read-only and from the door."""
    _, service = await _connect(_app(monkeypatch, "c"))
    assert "hus_oversikt" in set(_tool_names(service))
    assert skills.behall("hus_oversikt") and skills.behall("rost__hus_oversikt")
    _, service_b = await _connect(_app(monkeypatch, "b"))
    assert "hus_oversikt" not in set(_tool_names(service_b))


def test_steg4_ingen_skrivande_eller_las_verktyg_smyger_in_med_hus_oversikt(monkeypatch):
    monkeypatch.setenv("ROST_SKILLS", "c")
    assert skills.HETA == frozenset({"hus_lage", "hus_oversikt", "styr"})
    for namn in ("lage_drift", "hus_historik", "hus_handelser", "kamera_stillbild", "protect_handelser"):
        assert not skills.behall(namn)


def test_steg4_prompten_hanvisar_till_hus_oversikt_bara_i_lage_c(monkeypatch):
    from app import core_strom

    monkeypatch.setenv("EN_HJARNA", "1")
    monkeypatch.setenv("CORE_STROM_URL", "http://core.invalid/x")
    assert core_strom.en_hjarna_aktiv()
    assert "hus_oversikt" not in core_strom.EN_HJARNA_TILLAGG  # the base text is unchanged for every mode
    for lage, har in (("c", True), ("b", False), ("", False)):
        app = _app(monkeypatch, lage)
        text = app._instructions("office")
        assert core_strom.EN_HJARNA_TILLAGG in text
        assert ("hus_oversikt" in text) is har, lage
        if har:
            assert "aldrig via fraga_core" in text.split("hus_oversikt", 1)[1]


def test_steg4_kontrakt_comms_tabell_ger_rost_agare_hus_oversikt_men_inte_andra():
    """Reads Comms' real tool table (raawr verktyg-tabell.json); skipped only when the raawr checkout is missing."""
    import json
    import os

    sokvag = os.environ.get("RAAWR_VERKTYG_TABELL", "/root/repos/raawr/Backend/Comms/src/__tests__/verktyg-tabell.json")
    if not os.path.exists(sokvag):
        pytest.skip("raawr verktyg-tabell.json saknas")
    rost = json.load(open(sokvag))["kanaler"]["rost"]
    assert "hus_oversikt" in rost["agare"] and "hus_lage" in rost["agare"]
    for roll in ("vuxen", "barn", "agent", "okand"):
        assert "hus_oversikt" not in rost.get(roll, []), roll
    if "gast" in rost:
        assert "hus_oversikt" not in rost["gast"]


@pytest.mark.asyncio
@pytest.mark.parametrize("lage", ["b", "c"])
async def test_klockan_nu_ar_registrerad_pa_tjansten_och_svarar(monkeypatch, lage):
    """#150 (revision 2026-11-28): the test above reads only the tool LIST, so taking away `register_klockan_tool(service)`
    left it green. Here the real service must hold a handler under the name, the name must be in EGNA (the real set,
    not a literal), and the handler must answer with the time."""
    _, service = await _connect(_app(monkeypatch, lage))
    assert "klockan_nu" in skills.EGNA
    handler = service._functions["klockan_nu"].handler  # what pipecat calls when the model asks for the clock
    svar = []

    async def result_callback(v, *a, **k):
        svar.append(v)

    await handler(types.SimpleNamespace(result_callback=result_callback))
    assert svar and svar[0]["tid"]

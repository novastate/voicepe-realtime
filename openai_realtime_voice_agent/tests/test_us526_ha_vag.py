"""raawr US-526: röstens väg till huset, `ROST_HA_VAG=bada|dorr` (steg 1 och 2: koden finns, standarden står på `bada`).

AC-1 inventeringen (docs/rost-ha-vagar.md, klassen härleds ur koden), AC-3 meningarna före och efter (samma verktyg erbjuds och
registreras i båda lägena, plus de rader Comms kör i raawr `US-526.test.ts`), AC-4 ingen HA-MCP i `dorr`, AC-4b standarden är
`bada`, AC-7 fel i dörren, AC-9 tillbaka med ett värde. AC-2 är en körning av hela katalogen i båda lägena (se evidensen).
"""
import json
import logging
import pathlib
import re
from types import SimpleNamespace

import httpx
import pytest
import yaml
from pipecat.adapters.schemas.function_schema import FunctionSchema
from pipecat.adapters.schemas.tools_schema import ToolsSchema

from app import ha_vag, idag, main as main_mod, mcp_service
from tests import rost_vagar
from tests.test_provider_selection import _bare_app

ROOT = pathlib.Path(__file__).resolve().parent.parent
REPO = ROOT.parent
FIX = pathlib.Path(__file__).resolve().parent / "fixtures"
COMMS = "http://comms.test:3500/kanal/rost/kontoret/api"


def _schema(*namn):
    return ToolsSchema(standard_tools=[FunctionSchema(name=n, description=f"{n} d", properties={}, required=[])
                                       for n in namn])


class _Klient:
    """A tool source that lists a fixed set and records what was registered on it."""

    def __init__(self, *namn, las=None):
        self.namn, self.registrerat, self.las = namn, [], las or {}

    async def get_tools_schema(self):
        return _schema(*self.namn)

    async def register_tools_schema(self, schema, service):
        self.registrerat.append(sorted(f.name for f in schema.standard_tools))
        for f in schema.standard_tools:
            service.register_function(f.name, self)  # a handler per tool, as pipecat does


HASS = ("HassTurnOn", "HassTurnOff", "HassMediaPause", "GetLiveContext", "GetDateTime")
DORR_VERKTYG = json.loads((FIX / "us526_dorr_verktyg.json").read_text())["verktyg"]
MENINGAR = json.loads((FIX / "us526_meningar.json").read_text())["meningar"]


@pytest.fixture
def miljo(monkeypatch):
    monkeypatch.setenv("HA_API_URL", COMMS)
    monkeypatch.setenv("COMMS_NYCKEL", "kontorets-comms-nyckel")
    monkeypatch.setenv("COMMS_MCP_DORR", "1")
    monkeypatch.setenv("ROST_SKILLS", "c")
    monkeypatch.delenv("ROST_HA_VAG", raising=False)
    return monkeypatch


# ---------------------------------------------------------------------------------------------------------------- AC-1

def _tabell() -> str:
    return (REPO / "docs" / "rost-ha-vagar.md").read_text()


def test_us526_ac1_varje_vag_i_koden_har_en_rad_med_klassen_koden_ger():
    assert rost_vagar.kontrollera(rost_vagar.kallfiler(ROOT), _tabell()) == []


def test_us526_ac1_en_ny_vag_utan_rad_fäller_provet():
    filer = rost_vagar.kallfiler(ROOT)
    filer["app/ny_vag.py"] = "import httpx\nfrom app import ha_api\n\nasync def hamta(c):\n    return await c.get(ha_api.url('/states'))\n"
    fel = rost_vagar.kontrollera(filer, _tabell())
    assert fel == ["app/ny_vag.py: en väg till HA/comms utan rad i tabellen"]


@pytest.mark.parametrize("kalla", [
    # the helper imported by name instead of `ha_api.url(`
    "from app.ha_api import url, headers\n\nasync def tand(c):\n    return await c.post(url('/services/lock/unlock'), headers=headers())\n",
    # the raw settings, no helper at all
    "import os\n\nasync def tand(c):\n    return await c.post(os.environ['HA_API_URL'] + '/services/lock/unlock')\n",
    # only the key header
    "async def tand(c, bas):\n    return await c.post(bas + '/x', headers={'X-Raawr-Nyckel': 'k'})\n",
    # the module under an alias
    "from app import ha_api as h\n\nasync def tand(c):\n    return await c.post(h.url('/services/lock/unlock'))\n",
])
def test_us526_ac1_en_vag_byggd_pa_annat_satt_an_ha_api_url_fångas_också(kalla):
    filer = rost_vagar.kallfiler(ROOT)
    filer["app/ny_vag.py"] = kalla
    fel = rost_vagar.kontrollera(filer, _tabell())
    assert fel == ["app/ny_vag.py: en väg till HA/comms utan rad i tabellen"]


def test_us526_ac1_en_skrivning_som_tabellen_kallar_lasning_fäller_provet():
    filer = rost_vagar.kallfiler(ROOT)
    filer["app/ny_vag.py"] = "from app import ha_api\n\nasync def tand(c):\n    return await c.post(ha_api.url('/services/light/turn_on'), json={})\n"
    tabell = _tabell() + "\n| app/ny_vag.py | POST /api/services/light/turn_on | smal form | las | påstås vara läsning |\n"
    fel = rost_vagar.kontrollera(filer, tabell)
    assert fel and "tabellen säger 'las' men koden ger 'skriv'" in fel[0]


def test_us526_ac1_en_rad_for_en_fil_utan_vag_fäller_provet():
    tabell = _tabell() + "\n| app/borttagen.py | GET /api/states | smal form | las | finns inte längre |\n"
    assert rost_vagar.kontrollera(rost_vagar.kallfiler(ROOT), tabell) == ["app/borttagen.py: raden finns men koden har ingen väg där längre"]


# ---------------------------------------------------------------------------------------------------------------- AC-3 / AC-4

def _app(ha, dorr):
    app = _bare_app("openai")
    app.mcp_client, app.dorr_client = ha, dorr
    return app


async def _bygg(app):
    from app.device_registry import DeviceConnection
    from app.providers import OPENAI

    connection = DeviceConnection(device_id="office", websocket=object())
    connection.provider = OPENAI
    service = await app.create_service(connection)
    verktyg = {t["name"]: t for t in service._session_properties.tools}
    return verktyg, set(service._functions), connection, service._session_properties.instructions


@pytest.mark.asyncio
async def test_us526_ac3_samma_verktyg_erbjuds_och_samma_registreras_i_bada_och_dorr(miljo):
    door = DORR_VERKTYG
    bada_ha = _Klient(*HASS)
    bada = await _bygg(_app(bada_ha, _Klient(*door)))
    dorr_ha = ha_vag.TomHaKlient()
    dorr = await _bygg(_app(dorr_ha, _Klient(*door)))
    assert set(bada[0]) == set(dorr[0]), "modellen erbjuds samma verktyg"
    assert bada[0] == dorr[0], "med samma beskrivningar och parametrar"
    assert {"styr", "hus_lage", "anvand_verktyg", "las_skill", "set_timer", "klockan_nu"} <= set(dorr[0])
    assert not any(n.startswith("Hass") or n in ("GetLiveContext", "GetDateTime") for n in dorr[0])
    # Registrerat: i dorr finns ingen HA-hanterare, i bada finns de dolda ändå (det är det här steget tar bort)
    assert set(bada[1]) - set(dorr[1]) == set(HASS)
    assert set(dorr[1]) - set(bada[1]) == set()


@pytest.mark.asyncio
async def test_us526_ac3_varje_mening_har_ett_verktyg_att_ga_till_i_bada_och_dorr(miljo):
    door = DORR_VERKTYG
    for namn, ha in (("bada", _Klient(*HASS)), ("dorr", ha_vag.TomHaKlient())):
        verktyg, _, _, _ = await _bygg(_app(ha, _Klient(*door)))
        for m in MENINGAR:
            if m["vag"] == "dorr":
                # direkt erbjudet (styr, hus_lage) eller genom anvand_verktyg: då måste dörren lista det och metaverktyget finnas
                assert m["verktyg"] in verktyg or ("anvand_verktyg" in verktyg and m["verktyg"] in door), (namn, m["mening"])
            elif m["vag"] == "egen":
                assert m["verktyg"] in verktyg, (namn, m["mening"])
            else:
                # tio som inte ska göra något: rösten har inget verktyg med det namnet (utom styr, som Comms nekar)
                assert m["verktyg"] == "styr" or m["verktyg"] not in verktyg, (namn, m["mening"])
                assert "ha_tjanst" not in verktyg and "hus_styr" not in verktyg and "hass_call_service" not in verktyg, (namn, m["mening"])


@pytest.mark.asyncio
async def test_us526_ac3_tom_ha_klient_listar_och_registrerar_inga_verktyg():
    k = ha_vag.TomHaKlient()
    assert (await k.get_tools_schema()).standard_tools == []
    registrerat = []

    class S:
        def register_function(self, *a, **kw):
            registrerat.append(a)

    await k.register_tools_schema(_schema("HassTurnOn"), S())
    assert registrerat == []


def test_us526_ac3_nej_raderna_ar_inte_lampor():
    # en nej-rad får inte vara en tillåten lampa bara för att den heter styr
    for m in MENINGAR:
        if m["vag"] in ("nej", "okand") and m["verktyg"] == "styr" and m["vag"] == "nej":
            assert not m["argument"]["entitet"].startswith("light."), m["mening"]
        if m["vag"] == "nej":
            assert m["ha_anrop"] == [], m["mening"]


def test_us526_ac3_listan_har_tjugofem_meningar_varav_tio_som_inte_ska_gora_nagot():
    assert len(MENINGAR) >= 25
    assert sum(1 for m in MENINGAR if m["vag"] in ("nej", "okand")) >= 10


@pytest.mark.asyncio
async def test_us526_ac4_dorr_bygger_aldrig_ha_mcp_klienten(miljo, monkeypatch):
    miljo.setenv("ROST_HA_VAG", "dorr")
    byggd = []

    class Giftig:
        def __init__(self, *a, **k):
            byggd.append("HomeAssistantMCPService")
            raise AssertionError("HomeAssistantMCPService byggdes i dorr")

    class Dorr:
        async def initialize(self):
            return _Klient(*DORR_VERKTYG)

    miljo.setattr(main_mod, "HomeAssistantMCPService", Giftig)
    miljo.setattr(main_mod, "CommsDoorMCPService", Dorr)
    app = _bare_app("openai")
    app.mcp_service = None
    klient = await app._starta_ha_klienter()
    assert isinstance(klient, ha_vag.TomHaKlient) and byggd == [] and app.mcp_service is None
    assert app.dorr_client is not None
    # sessionen: ingen HA-verktygshanterare registrerad, dörrens verktyg är där
    app.mcp_client = klient
    verktyg, funktioner, _, _ = await _bygg(app)
    assert not any(n.startswith("Hass") for n in (funktioner | set(verktyg)) if n)
    assert "styr" in funktioner


@pytest.mark.asyncio
async def test_us526_ac4_dorr_skickar_noll_anrop_mot_proxyvagen(miljo):
    miljo.setenv("ROST_HA_VAG", "dorr")
    sett = []

    miljo.setattr(httpx, "AsyncClient", _MockKlient(lambda r: sett.append((r.method, r.url.path))))
    d = idag.Idag()
    await d.refresh()
    assert sett == [], f"anrop mot proxyvägen i dorr: {sett}"
    assert d.weather is None and d.events is None
    with pytest.raises(ha_vag.ProxyAv):
        await idag.call_ha_tool("script__vaderprognos")


class _MockKlient:
    """Stands for httpx.AsyncClient and records every request instead of sending it."""

    def __init__(self, handler):
        self.handler = handler

    def __call__(self, *a, **k):
        return self

    async def __aenter__(self):
        return self

    async def __aexit__(self, *a):
        return False

    async def post(self, url, **k):
        self.handler(httpx.Request("POST", url))
        return httpx.Response(200, json={}, request=httpx.Request("POST", url))


def _spela_in(monkeypatch):
    """Records every HTTP request the process tries to send and fails it at once (no network in the test)."""
    sett = []

    async def send(self, request, *a, **k):
        sett.append((request.method, request.url.path))
        raise httpx.ConnectError("no network in the test", request=request)

    monkeypatch.setattr(httpx.AsyncClient, "send", send)
    return sett


async def _hel_start(miljo):
    """The real start: both tool sources as initialize() builds them, then a session with the tool list fetched,
    and the Idag refresh. Only the network is replaced."""
    app = _bare_app("openai")
    app.mcp_client = await app._starta_ha_klienter()
    await _bygg(app)
    await idag.Idag().refresh()
    return app


@pytest.mark.asyncio
async def test_us526_ac4_en_hel_start_i_dorr_skickar_noll_anrop_mot_proxyvagen(miljo):
    miljo.setenv("ROST_HA_VAG", "dorr")
    sett = _spela_in(miljo)
    app = await _hel_start(miljo)
    assert isinstance(app.mcp_client, ha_vag.TomHaKlient)
    assert sett, "inspelningen ser anrop (annars bevisar noll ingenting)"
    assert [x for x in sett if x[1].endswith("/api/mcp")] == [], f"proxyvägen nåddes: {sett}"
    assert any(x[1].endswith("/kontoret/mcp") for x in sett), f"dörren nåddes inte: {sett}"


@pytest.mark.asyncio
async def test_us526_ac4_samma_start_i_bada_nar_proxyvagen(miljo):
    sett = _spela_in(miljo)
    app = await _hel_start(miljo)
    assert not isinstance(app.mcp_client, ha_vag.TomHaKlient)
    assert any(x[1].endswith("/api/mcp") for x in sett), f"kontrollfallet: bada ska nå proxyvägen: {sett}"


@pytest.mark.asyncio
async def test_us526_ac4_i_bada_gar_idag_fortfarande_mot_proxyvagen(miljo):
    sett = []

    class Falsk(_MockKlient):
        pass

    falsk = Falsk(lambda r: sett.append(r.url.path))
    miljo.setattr(httpx, "AsyncClient", falsk)
    with pytest.raises(Exception):
        await idag.call_ha_tool("script__vaderprognos")
    assert sett == ["/kanal/rost/kontoret/api/mcp"]


@pytest.mark.asyncio
async def test_us526_ac4_dorr_utan_dorr_eller_skills_faller_tillbaka_pa_bada_med_fel(miljo, caplog):
    for saknas in ("COMMS_MCP_DORR", "ROST_SKILLS"):
        miljo.setenv("ROST_HA_VAG", "dorr")
        miljo.delenv(saknas, raising=False)
        byggd = []

        class Ha:
            def __init__(self):
                byggd.append(1)

            async def initialize(self):
                return _Klient(*HASS)

        miljo.setattr(main_mod, "HomeAssistantMCPService", Ha)
        app = _bare_app("openai")
        with caplog.at_level(logging.ERROR):
            klient = await app._starta_ha_klienter()
        assert byggd == [1] and not isinstance(klient, ha_vag.TomHaKlient), saknas
        assert ha_vag.vag() == "bada" and any("falling back" in r.message for r in caplog.records), saknas
        caplog.clear()
        miljo.setenv("COMMS_MCP_DORR", "1")
        miljo.setenv("ROST_SKILLS", "c")


# ---------------------------------------------------------------------------------------------------------------- AC-4b

def _standard_ok(standard: str, beslut_finns: bool) -> bool:
    """The rule: a committed default of `dorr` is allowed only once the decision with Henrik's yes is written (AC-8)."""
    return standard == "bada" or beslut_finns


def _run_sh_standard(run: str) -> str:
    """What run.sh gives the add-on: the option's value, exported, and no other assignment to ROST_HA_VAG (quoted or not)."""
    rader = [r.strip() for r in run.splitlines() if not r.strip().startswith("#")]
    tilldelningar = [r for r in rader if re.match(r"(export\s+)?ROST_HA_VAG\s*=", r)]
    exporterad = any(re.fullmatch(r"export\s+ROST_HA_VAG", r) for r in rader)
    if tilldelningar == ["ROST_HA_VAG=$(bashio::config 'rost_ha_vag')"] and exporterad:
        return "bada"  # the add-on option decides, and its committed value is checked from config.yaml
    return "dorr"


def _committade_standardvarden():
    config = yaml.safe_load((ROOT / "config.yaml").read_text())
    run = (ROOT / "root" / "run.sh").read_text()
    return {
        "config.yaml options": config["options"]["rost_ha_vag"],
        "ha_vag.STANDARD": ha_vag.STANDARD,
        "run.sh": _run_sh_standard(run),
    }


def test_us526_ac4b_alla_committade_standardvarden_ar_bada():
    beslut = (REPO / "docs" / "rost-ha-vag-beslut.md").exists()
    varden = _committade_standardvarden()
    assert varden == {"config.yaml options": "bada", "ha_vag.STANDARD": "bada", "run.sh": "bada"}
    assert all(_standard_ok(v, beslut) for v in varden.values())
    schema = yaml.safe_load((ROOT / "config.yaml").read_text())["schema"]["rost_ha_vag"]
    assert schema == "list(bada|dorr)"


def test_us526_ac4b_en_dorr_som_standard_utan_beslut_fäller_provet(monkeypatch):
    monkeypatch.setattr(ha_vag, "STANDARD", "dorr")
    varden = _committade_standardvarden()
    assert varden["ha_vag.STANDARD"] == "dorr"
    assert not all(_standard_ok(v, False) for v in varden.values()), "provet fäller en standard dorr utan skrivet beslut"


@pytest.mark.asyncio
async def test_us526_ac4b_en_session_utan_variabeln_skapar_ha_mcp_klienten(miljo):
    byggd = []

    class Ha:
        def __init__(self):
            byggd.append(1)

        async def initialize(self):
            return _Klient(*HASS)

    miljo.setattr(main_mod, "HomeAssistantMCPService", Ha)
    app = _bare_app("openai")
    klient = await app._starta_ha_klienter()
    assert byggd == [1] and not isinstance(klient, ha_vag.TomHaKlient)
    assert ha_vag.vag() == "bada"


def test_us526_ac4b_ett_okant_varde_ar_bada(miljo, caplog):
    miljo.setenv("ROST_HA_VAG", "bara-dorr")
    with caplog.at_level(logging.WARNING):
        assert ha_vag.vag() == "bada"
    assert any("not one of" in r.message for r in caplog.records)


# ---------------------------------------------------------------------------------------------------------------- AC-7 / AC-9

@pytest.mark.asyncio
async def test_us526_ac7_en_dorr_som_inte_svarar_ger_att_huset_inte_nas_och_sessionen_lever(miljo):
    miljo.setenv("ROST_HA_VAG", "dorr")

    class Trasig(_Klient):
        async def get_tools_schema(self):
            raise TimeoutError("comms svarar inte")

    # kontrollfall: en fungerande dörr ger styrning och ingen "nås inte"-flagga
    friskt = await _bygg(_app(ha_vag.TomHaKlient(), _Klient(*DORR_VERKTYG)))
    assert "styr" in friskt[0] and friskt[2].ha_verktyg_saknas is False and HA_NERE not in friskt[3]

    verktyg, _, connection, instruktion = await _bygg(_app(ha_vag.TomHaKlient(), Trasig(*DORR_VERKTYG)))
    assert set(verktyg) >= {"set_timer", "klockan_nu", "request_follow_up"}, "sessionen lever, rösten har sina egna verktyg"
    assert "styr" not in verktyg, "ingen styrning utan dörren"
    assert connection.ha_verktyg_saknas is True, "dörren föll: samma flagga som när HA föll, så väckningen hämtar om"
    assert HA_NERE in instruktion, "modellen får veta att huset inte nås och påstår aldrig Klart"


HA_NERE = ("Husets verktyg går inte att nå just nu. Säg det rakt om någon ber dig "
           "styra något, och påstå aldrig att något är gjort.")


@pytest.mark.asyncio
async def test_us526_ac7_dorren_kommer_tillbaka_vid_nasta_vakning(miljo):
    miljo.setenv("ROST_HA_VAG", "dorr")

    class Flaxig(_Klient):
        def __init__(self, *namn):
            super().__init__(*namn)
            self.fel = 1

        async def get_tools_schema(self):
            if self.fel:
                self.fel -= 1
                raise TimeoutError("comms svarar inte")
            return await super().get_tools_schema()

    app = _app(ha_vag.TomHaKlient(), Flaxig(*DORR_VERKTYG))
    from app.device_registry import DeviceConnection
    from app.providers import OPENAI

    connection = DeviceConnection(device_id="office", websocket=object())
    connection.provider = OPENAI
    service = await app.create_service(connection)
    connection.openai_service = service
    namn = lambda: {t["name"] for t in service._session_properties.tools}
    assert connection.ha_verktyg_saknas is True and "styr" not in namn()
    await app.hamta_verktyg_vid_vakning(connection)
    assert connection.ha_verktyg_saknas is False, "andra försöket lyckades: flaggan är nere igen"
    assert "styr" in namn(), "och rösten har styrningen tillbaka utan ny session"


@pytest.mark.asyncio
async def test_us526_ac9_tillbaka_till_bada_ar_ett_varde_och_gamla_vagen_fungerar(miljo):
    miljo.setenv("ROST_HA_VAG", "dorr")
    assert ha_vag.dorr()
    miljo.setenv("ROST_HA_VAG", "bada")
    byggd = []

    class Ha:
        def __init__(self):
            byggd.append(1)

        async def initialize(self):
            return _Klient(*HASS)

    miljo.setattr(main_mod, "HomeAssistantMCPService", Ha)
    app = _bare_app("openai")
    klient = await app._starta_ha_klienter()
    assert byggd == [1] and not isinstance(klient, ha_vag.TomHaKlient)
    app.mcp_client = klient
    verktyg, funktioner, _, _ = await _bygg(app)
    assert set(HASS) <= funktioner, "de gamla hanterarna är tillbaka"

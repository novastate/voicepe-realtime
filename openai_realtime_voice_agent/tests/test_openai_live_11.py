"""gpt-live-1.1 prototype (branch live-gpt-11): protocol against a fake Live server, delegation against a fake backend.

Nothing here talks to api.openai.com or to Comms. Each test names the requirement ID it covers
(Bjorn_Live_Voice_Requirements v2.0). All of them fail on main (the engine did not exist there).
"""
import asyncio
import base64
import json
import time

import pytest
from pipecat.frames.frames import (
    InputAudioRawFrame,
    InterruptionFrame,
    TTSAudioRawFrame,
    UserStartedSpeakingFrame,
)
from websockets.asyncio.server import serve

from app import live_delegering
from app.live_delegering import Delegering
from app.providers import GEMINI, OPENAI_LIVE_11, PROVIDERS, ProviderOptions, build_service
from app.providers import openai_live, openai_live_11
from app.providers.sovlage import Budget, SovlageMixin


@pytest.fixture(autouse=True)
def egna_liggare(tmp_path, monkeypatch):
    monkeypatch.setattr(SovlageMixin, "budget", Budget(path=str(tmp_path / "moln.json"), today=lambda: "d"))
    monkeypatch.setattr(openai_live, "OPENAI_BUDGET", Budget(path=str(tmp_path / "oa.json"), today=lambda: "d"))
    openai_live._Las.agare = None
    monkeypatch.setenv("OPENAI_LIVE_REPLY_GAP_MS", "1500")   # production's value: the interruption runs as on the device
    monkeypatch.setenv("LIVE11_PREBUF_S", "0")
    monkeypatch.setenv("LIVE11_TEXT_VANTA_MS", "20")
    monkeypatch.setenv("LIVE11_ROST_FIL", str(tmp_path / "rost.json"))
    monkeypatch.setattr(openai_live_11, "_ROST_MINNE", {"nr": -1})
    yield
    openai_live._Las.agare = None


class FakeLive:
    def __init__(self):
        self.seen = []
        self.conns = []

    @property
    def conn(self):
        return self.conns[-1]

    async def handler(self, ws):
        self.conns.append(ws)
        async for raw in ws:
            ev = json.loads(raw)
            self.seen.append(ev)
            if ev["type"] == "session.start":
                await ws.send(json.dumps({"type": "session.started", "session": {"id": f"s{len(self.conns)}"}}))

    def of(self, typ):
        return [e for e in self.seen if e["type"] == typ]

    async def send(self, **ev):
        await self.conn.send(json.dumps(ev))


async def _server(fake):
    server = await serve(fake.handler, "127.0.0.1", 0)
    return server, f"ws://127.0.0.1:{server.sockets[0].getsockname()[1]}"


class FakeBackend:
    """Comms /fraga as SSE frames; `hall` holds the answer until released; counts the calls (side effects)."""

    def __init__(self, svar="Det är tolv grader.", aktioner=None, fel=None, hall=False):
        self.fragor = []
        self.svar, self.aktioner, self.fel = svar, aktioner or [], fel
        self.slapp = asyncio.Event()
        if not hall:
            self.slapp.set()
        self.avbrutna = 0

    async def __call__(self, fraga):
        self.fragor.append(fraga)
        try:
            await self.slapp.wait()
        except asyncio.CancelledError:
            self.avbrutna += 1
            raise
        if self.fel:
            yield "error", {"code": self.fel}
            return
        yield "token", {"text": self.svar}
        yield "done", {"response": {"text": self.svar}, "actions": self.aktioner}


def _service(url, backend=None):
    opts = ProviderOptions(api_key="k", model="", voice="", instructions="Du är Björn, husets björn.")
    s = build_service(OPENAI_LIVE_11, opts, [{"type": "function", "name": "HassTurnOn"}])
    s._url = url
    s.frames = []
    if backend is not None:
        s.delegering.backend = backend

    async def push(frame, direction=None):
        s.frames.append(frame)

    s.push_frame = push
    s.create_task = lambda coro, name=None: asyncio.get_running_loop().create_task(coro)
    return s


async def _vant(cond, t=2.0):
    for _ in range(int(t / 0.02)):
        if cond():
            return True
        await asyncio.sleep(0.02)
    return cond()


def _ljud(n=480, tyst=False):
    return base64.b64encode((b"\x00\x00" if tyst else b"\x10\x01") * n).decode()


def _mic(byte=1, n=480):
    return InputAudioRawFrame(audio=bytes([byte, 0]) * n, sample_rate=24000, num_channels=1)


# --- selection and config -------------------------------------------------------------------------------------------

def test_flaggan_finns_och_gemini_ar_orord():
    from app.providers import input_sample_rate, self_heals, supports_client_events
    assert OPENAI_LIVE_11 in PROVIDERS and input_sample_rate(OPENAI_LIVE_11) == 24000
    assert self_heals(OPENAI_LIVE_11) and not supports_client_events(OPENAI_LIVE_11)
    assert not hasattr(build_service(GEMINI, ProviderOptions(api_key="k", model="", voice="", instructions="x"), []),
                       "live11")


def test_device_providers_valjer_per_enhet(monkeypatch):
    """Henrik 2026-11-28: the office tries 1.1, the kitchen stays on Gemini."""
    from app import providers
    from app.providers import device_provider
    monkeypatch.setattr(providers, "_ENHET_FEL", {})   # no pause left over from another test's failed wake
    monkeypatch.setenv("DEVICE_PROVIDERS", "koket=gemini,kontoret=openai_live_11")
    assert device_provider("kontoret") == OPENAI_LIVE_11
    assert device_provider("koket") == GEMINI


def test_rosten_skickas_i_sessionen_och_kan_roteras_utan_kod(monkeypatch):
    """Henrik 2026-11-28: the voice is chosen by env. OPENAI_LIVE11_VOICES rotates per new session for an A/B."""
    opts = ProviderOptions(api_key="k", model="", voice="Gleam", instructions="x")
    s = build_service(OPENAI_LIVE_11, opts, [])
    assert s.session_config()["audio"]["output"] == {"voice": "gleam"}
    monkeypatch.setenv("OPENAI_LIVE11_VOICES", "marin, gleam,halo")
    assert [s.session_config()["audio"]["output"]["voice"] for _ in range(4)] == ["marin", "gleam", "halo", "marin"]


def test_rotationen_overlever_en_omstart(monkeypatch):
    """Trial 2026-11-28: a restart between two sessions gave marin both times. The place in the list is kept on disk."""
    monkeypatch.setenv("OPENAI_LIVE11_VOICES", "marin,gleam,halo")
    forsta = _service("ws://x").session_config()["audio"]["output"]["voice"]
    andra = _service("ws://x").session_config()["audio"]["output"]["voice"]   # a new process's service
    assert (forsta, andra) == ("marin", "gleam")


def test_rotationen_blandar_egna_och_inbyggda_roster(monkeypatch):
    """MB 2026-11-28, verified on gpt-live-1.1: a saved voice must be {"id": ...} (a bare id string is refused with
    'Voice session access denied'); names stay strings. Any number of own voices can be listed, no code change."""
    monkeypatch.setenv("OPENAI_LIVE11_VOICES", "voice_6b0ac7f9ddf48191a2ed9c757578bf03, Marin,gleam")
    s = _service("ws://x")
    roster = [s.session_config()["audio"]["output"]["voice"] for _ in range(4)]
    assert roster == [{"id": "voice_6b0ac7f9ddf48191a2ed9c757578bf03"}, "marin", "gleam",
                      {"id": "voice_6b0ac7f9ddf48191a2ed9c757578bf03"}]


def test_egen_rost_skickas_som_objekt_med_id(monkeypatch):
    """custom-voices guide: a saved voice is {"id": "voice_..."}; a built-in one is its name. Description in instructions."""
    monkeypatch.setenv("OPENAI_LIVE11_VOICE_ID", "voice_abc123XYZ")
    monkeypatch.setenv("OPENAI_LIVE11_VOICE_BESKRIVNING", "Varm, lugn svensk kvinnoröst.")
    cfg = _service("ws://x").session_config()
    assert cfg["audio"]["output"] == {"voice": {"id": "voice_abc123XYZ"}}
    assert cfg["instructions"].endswith("RÖST: Varm, lugn svensk kvinnoröst.")
    monkeypatch.delenv("OPENAI_LIVE11_VOICE_ID")
    opts = ProviderOptions(api_key="k", model="", voice="voice_fromenv", instructions="x")
    assert build_service(OPENAI_LIVE_11, opts, []).session_config()["audio"]["output"] == {"voice": {"id": "voice_fromenv"}}
    assert openai_live_11.rost_falt("Marin") == "marin"
    assert openai_live_11.rost_falt("Voice_Ab1") == {"id": "Voice_Ab1"}


def test_session_start_ar_live_11_med_klientdelegering():
    """Contract per the SDK types: model, one audio.format, delegation client, no tools, policies after the persona."""
    s = _service("ws://x")
    cfg = s.session_config()
    assert cfg["model"] == "gpt-live-1.1"
    assert cfg["audio"] == {"format": {"type": "audio/pcm", "rate": 24000}, "output": {"voice": "marin"}}
    assert cfg["delegation"] == {"type": "client", "acknowledgement_delay_ms": 800}
    assert "tools" not in json.dumps(cfg["delegation"])
    assert cfg["instructions"].startswith(openai_live_11.LIVE11_HUVUD)   # round 3: the person first
    assert cfg["instructions"].index("Delegation policy:") < cfg["instructions"].index("Du är Björn, husets björn.")
    for rubrik in ("Backchannel policy:", "Interruption policy:", "Delegation policy:"):
        assert rubrik in cfg["instructions"]
    assert "input" not in cfg   # nothing to seed on the first session
    # No Realtime-only controls copied into Live (requirements section 3).
    for falt in ("turn_detection", "input_audio_buffer", "truncat", "response.create"):
        assert falt not in json.dumps(cfg)


# --- AUDIO-01 / CONV-02: continuous audio, no local turn gate ----------------------------------------------------------

@pytest.mark.asyncio
async def test_mikrofonen_strommas_aven_medan_bjorn_pratar():
    fake = FakeLive()
    server, url = await _server(fake)
    async with server:
        s = _service(url)
        s._fas_vad = None
        await s.vakna()
        await fake.send(type="session.output_audio.delta", delta=_ljud())
        assert await _vant(lambda: s._reply_open)
        await s.process_frame(_mic(7), None)
        assert await _vant(lambda: any(base64.b64decode(e["audio"])[:1] == b"\x07"
                                       for e in fake.of("session.input_audio.append")))
        await s.sova("klar")


@pytest.mark.asyncio
async def test_utan_mikrofon_skickas_tystnad_i_realtid():
    fake = FakeLive()
    server, url = await _server(fake)
    async with server:
        s = _service(url)
        await s.vakna()
        await asyncio.sleep(0.45)
        tyst = [e for e in fake.of("session.input_audio.append") if not any(base64.b64decode(e["audio"]))]
        assert 2 <= len(tyst) <= 6   # ~100 ms each, never faster than real time
        await s.sova("klar")


@pytest.mark.asyncio
async def test_det_som_sades_under_uppkopplingen_kommer_fram():
    """T19: audio before session.started is held (bounded) and sent once the session runs."""
    fake = FakeLive()
    server, url = await _server(fake)
    async with server:
        s = _service(url)
        s._fas_vad = None
        await s.process_frame(_mic(9), None)   # asleep: held
        await s.vakna()
        assert await _vant(lambda: any(base64.b64decode(e["audio"])[:1] == b"\x09"
                                       for e in fake.of("session.input_audio.append")))
        await s.sova("klar")


@pytest.mark.asyncio
async def test_rummet_skickas_inte_nar_ingen_vackt_honom():
    fake = FakeLive()
    server, url = await _server(fake)
    async with server:
        s = _service(url)
        s._fas_vad = None
        s.slapp_ljud = lambda: False
        await s.vakna()
        await s.process_frame(_mic(5), None)
        await asyncio.sleep(0.1)
        assert all(not any(base64.b64decode(e["audio"])) for e in fake.of("session.input_audio.append"))
        await s.sova("klar")


# --- AUDIO-03 / CONV-01: the app's own queue is dropped when Live yields ----------------------------------------------

@pytest.mark.asyncio
async def test_avbrott_slanger_gammalt_ljud_nar_live_tystnar_och_anvandaren_talar(monkeypatch):
    monkeypatch.setenv("LIVE11_TEXT_EFTER_S", "0.05")
    monkeypatch.setenv("LIVE11_AVBROTT_TYST_MS", "50")
    fake = FakeLive()
    server, url = await _server(fake)
    async with server:
        s = _service(url)
        s._fas_vad = None
        await s.vakna()
        await fake.send(type="session.output_audio.delta", delta=_ljud())
        await fake.send(type="session.output_transcript.delta", delta="Det var en gång", start_ms=0, end_ms=1)
        assert await _vant(lambda: s._reply_open)
        await asyncio.sleep(0.1)
        await fake.send(type="session.input_transcript.delta", delta="nej vänta", start_ms=1, end_ms=2)
        await asyncio.sleep(0.07)
        await fake.send(type="session.output_audio.delta", delta=_ljud(tyst=True))
        assert await _vant(lambda: any(isinstance(f, InterruptionFrame) for f in s.frames))
        assert any(isinstance(f, UserStartedSpeakingFrame) for f in s.frames)   # device clears its ring
        assert not s._reply_open and s.matning.avbrott == 1
        assert s.historik[-1] == {"roll": "assistant", "text": "Det var en gång", "status": "avbrutet"}
        await s.sova("klar")


@pytest.mark.asyncio
async def test_fragans_sena_transkript_avbryter_inte_svaret_den_fick():
    """The user's own question transcribed just after the answer began is not an interruption (CONV-02)."""
    fake = FakeLive()
    server, url = await _server(fake)
    async with server:
        s = _service(url)
        s._fas_vad = None
        await s.vakna()
        await fake.send(type="session.output_audio.delta", delta=_ljud())
        await fake.send(type="session.input_transcript.delta", delta="vad är klockan", start_ms=0, end_ms=1)
        await asyncio.sleep(0.25)
        await fake.send(type="session.output_audio.delta", delta=_ljud(tyst=True))
        await asyncio.sleep(0.1)
        assert not any(isinstance(f, InterruptionFrame) for f in s.frames)
        await s.sova("klar")


@pytest.mark.asyncio
async def test_ett_mm_medan_live_pausar_kort_avbryter_inte():
    """T04, the review's scenario: 0.9 s into the reply he says "mm", Live pauses 300 ms (zeros) and carries on.
    Nothing is dropped. Without the listening-sound rule this cut the reply (LIVE11_AVBROTT_TYST_BC_MS=0 shows it)."""
    fake = FakeLive()
    server, url = await _server(fake)
    async with server:
        s = _service(url)
        s._fas_vad = None
        await s.vakna()
        await fake.send(type="session.output_audio.delta", delta=_ljud(24000))   # 1 s of reply
        await asyncio.sleep(0.9)
        await fake.send(type="session.input_transcript.delta", delta="mm", start_ms=900, end_ms=1000)
        await asyncio.sleep(0.3)
        await fake.send(type="session.output_audio.delta", delta=_ljud(tyst=True))
        await asyncio.sleep(0.05)
        await fake.send(type="session.output_audio.delta", delta=_ljud(2400))
        await asyncio.sleep(0.1)
        assert not any(isinstance(f, InterruptionFrame) for f in s.frames)
        assert s._reply_open
        await s.sova("klar")


@pytest.mark.asyncio
async def test_samma_paus_med_riktiga_ord_ar_ett_avbrott():
    """The counterpart: the same timing with words that take the floor drops the old reply (CONV-01)."""
    fake = FakeLive()
    server, url = await _server(fake)
    async with server:
        s = _service(url)
        s._fas_vad = None
        await s.vakna()
        await fake.send(type="session.output_audio.delta", delta=_ljud(48000))   # 2 s of reply
        await asyncio.sleep(0.9)
        await fake.send(type="session.input_transcript.delta", delta="nej, nästa fredag", start_ms=900, end_ms=1000)
        await asyncio.sleep(0.1)
        await fake.send(type="session.output_audio.delta", delta=_ljud(tyst=True))
        assert await _vant(lambda: any(isinstance(f, InterruptionFrame) for f in s.frames))
        await s.sova("klar")


@pytest.mark.asyncio
async def test_avbrott_utan_lokal_detektor_stanger_lyssnar_lage(monkeypatch):
    """After a cut on the transcript alone the device is not left in "listening" (Grok, review 2026-11-28)."""
    from pipecat.frames.frames import UserStoppedSpeakingFrame
    monkeypatch.setenv("LIVE11_TEXT_EFTER_S", "0.05")
    monkeypatch.setenv("LIVE11_AVBROTT_TYST_MS", "50")
    fake = FakeLive()
    server, url = await _server(fake)
    async with server:
        s = _service(url)
        s._fas_vad = None
        await s.vakna()
        await fake.send(type="session.output_audio.delta", delta=_ljud())
        await asyncio.sleep(0.1)
        await fake.send(type="session.input_transcript.delta", delta="vänta lite nu", start_ms=1, end_ms=2)
        await asyncio.sleep(0.1)
        await fake.send(type="session.output_audio.delta", delta=_ljud(tyst=True))
        assert await _vant(lambda: any(isinstance(f, InterruptionFrame) for f in s.frames))
        assert await _vant(lambda: any(isinstance(f, UserStoppedSpeakingFrame) for f in s.frames), 3.0)
        await s.sova("klar")


@pytest.mark.asyncio
async def test_pauser_inne_i_ett_svar_spelas_tystnaden_efter_slanges(monkeypatch, caplog):
    """Round 2: Live streams at 1.00x with zeros in its pauses. Dropping them emptied the speaker at every pause
    (177 underruns in 2 min). Zeros inside a reply are played; zeros long after its last sound are not."""
    import logging
    caplog.set_level(logging.INFO)
    monkeypatch.setenv("OPENAI_LIVE_REPLY_GAP_MS", "400")
    monkeypatch.setenv("LIVE11_NOLLOR_MAX_S", "0.2")
    fake = FakeLive()
    server, url = await _server(fake)
    async with server:
        s = _service(url)
        s._fas_vad = None
        await s.vakna()
        await fake.send(type="session.output_audio.delta", delta=_ljud(2400))
        await fake.send(type="session.output_audio.delta", delta=_ljud(2400, tyst=True))   # a pause in the reply
        await fake.send(type="session.output_audio.delta", delta=_ljud(2400))
        assert await _vant(lambda: len([f for f in s.frames if isinstance(f, TTSAudioRawFrame)]) == 3)
        tyst = [f for f in s.frames if isinstance(f, TTSAudioRawFrame) and not any(f.audio)]
        assert len(tyst) == 1
        await asyncio.sleep(0.3)
        await fake.send(type="session.output_audio.delta", delta=_ljud(2400, tyst=True))   # after the reply: not played
        await asyncio.sleep(0.05)
        assert len([f for f in s.frames if isinstance(f, TTSAudioRawFrame)]) == 3
        assert await _vant(lambda: "ström svar=klart" in caplog.text, 2.0)
        assert "pauser_spelade=0.1s" in caplog.text and "takt=" in caplog.text
        await s.sova("klar")


@pytest.mark.asyncio
async def test_avstangt_slanger_pauserna_som_forut(monkeypatch):
    monkeypatch.setenv("LIVE11_NOLLOR_I_SVAR", "0")
    fake = FakeLive()
    server, url = await _server(fake)
    async with server:
        s = _service(url)
        s._fas_vad = None
        await s.vakna()
        await fake.send(type="session.output_audio.delta", delta=_ljud(2400))
        await fake.send(type="session.output_audio.delta", delta=_ljud(2400, tyst=True))
        await fake.send(type="session.output_audio.delta", delta=_ljud(2400))
        assert await _vant(lambda: len([f for f in s.frames if isinstance(f, TTSAudioRawFrame)]) == 2)
        await asyncio.sleep(0.05)
        assert not any(not any(f.audio) for f in s.frames if isinstance(f, TTSAudioRawFrame))
        await s.sova("klar")


# --- TASK-01..03: client delegation through the backend ------------------------------------------------------------------

@pytest.mark.asyncio
async def test_delegering_gar_till_backend_och_resultatet_till_live():
    fake = FakeLive()
    server, url = await _server(fake)
    async with server:
        be = FakeBackend(aktioner=[{"tool": "HassTurnOn", "target": "light.kontoret", "utfall": "ok"}])
        s = _service(url, be)
        await s.vakna()
        await fake.send(type="session.input_transcript.delta", delta="tänd i kontoret", start_ms=0, end_ms=900)
        await fake.send(type="session.delegation.created", event_id="e1", offset_ms=950,
                        delegation={"id": "del_1", "target": "client", "type": "delegation"})
        assert await _vant(lambda: fake.of("session.commentary.append"))
        assert be.fragor == ["tänd i kontoret"]
        ev = fake.of("session.commentary.append")[0]
        assert ev["delegation_id"] == "del_1" and ev["event_id"]
        assert "Det är tolv grader." in ev["content"] and "HassTurnOn light.kontoret: lyckades" in ev["content"]
        assert s.delegering.uppdrag[-1].status == "klar"
        await s.sova("klar")


@pytest.mark.asyncio
async def test_samma_order_igen_ger_ingen_ny_sidoeffekt():
    """T17/TASK-03: a repeated or retried order is not sent to the backend twice."""
    sent = []
    be = FakeBackend(aktioner=[{"tool": "HassTurnOn", "target": "light.kok", "utfall": "ok"}])
    d = Delegering(lambda ev: _samla(sent, ev), backend=be)
    u = await d.skapad("d1", "Tänd i köket.")
    await u.task
    assert await d.skapad("d2", "tänd i köket") is None
    assert len(be.fragor) == 1
    assert "ska inte göras igen" in sent[-1]["content"] and "lyckades" in sent[-1]["content"]


async def _samla(lista, ev):
    lista.append(ev)


@pytest.mark.asyncio
async def test_misslyckat_verktyg_pastar_aldrig_att_det_gick():
    """T12."""
    sent = []
    d = Delegering(lambda ev: _samla(sent, ev), backend=FakeBackend(fel="tidsgrans"))
    u = await d.skapad("d1", "Öppna persiennen.")
    await u.task
    assert u.status == "fel"
    assert sent[-1]["type"] == "session.commentary.append"
    assert "påstå inte att något är gjort" in sent[-1]["content"] and "tidsgrans" in sent[-1]["content"]


@pytest.mark.asyncio
async def test_utfall_som_inte_namns_ar_okant_inte_lyckat():
    rad = live_delegering.aktionsrad([{"tool": "lock", "target": "front", "utfall": "konstigt"}, {"tool": "x"}])
    assert "lyckades" not in rad and rad.count("okänt utfall") == 2


@pytest.mark.asyncio
async def test_rattelse_under_arbetet_far_sammanhanget_och_det_gamla_svaret_tystnar():
    """T10/T20/TASK-02: the correction carries the running task, the stale result is told silently."""
    sent = []
    gammal = FakeBackend(svar="Källor: BBC, Reuters.", hall=True)
    ny = FakeBackend(svar="Svenska källor: SVT, DN.")
    anrop = []

    def backend(fraga):
        anrop.append(fraga)
        return (gammal if len(anrop) == 1 else ny)(fraga)

    d = Delegering(lambda ev: _samla(sent, ev), backend=backend)
    u1 = await d.skapad("d1", "Sök nyheter om elpriset.")
    await asyncio.sleep(0)
    u2 = await d.skapad("d2", "bara svenska källor")
    await u2.task
    assert "Sök nyheter om elpriset." in anrop[1] and "bara svenska källor" in anrop[1]
    assert sent[-1]["type"] == "session.commentary.append" and "SVT" in sent[-1]["content"]
    gammal.slapp.set()
    await u1.task
    assert u1.status == "ersatt" and u1.ersatt_av == u2.op
    assert sent[-1]["type"] == "session.thinking.append" and "tidigare fråga" in sent[-1]["content"]


@pytest.mark.asyncio
async def test_ersatt_uppgift_med_atgard_berattas_anda():
    """TASK-03: a side effect is always told, also when its answer is otherwise stale."""
    sent = []
    gammal = FakeBackend(svar="Tänt.", aktioner=[{"tool": "HassTurnOn", "utfall": "ok"}], hall=True)
    d = Delegering(lambda ev: _samla(sent, ev), backend=lambda f: gammal(f) if not gammal.fragor else FakeBackend()(f))
    u1 = await d.skapad("d1", "Tänd i hallen.")
    await asyncio.sleep(0)
    await d.skapad("d2", "och i köket")
    gammal.slapp.set()
    await u1.task
    assert sent[-1]["type"] == "session.commentary.append" and "lyckades" in sent[-1]["content"]


@pytest.mark.asyncio
async def test_tyst_ar_inte_avbryt_men_avbryt_sokningen_ar_det():
    """T11: 'avbryt sökningen' cancels the running operation and says what happened; speech alone cancels nothing."""
    sent = []
    be = FakeBackend(hall=True)
    d = Delegering(lambda ev: _samla(sent, ev), backend=be)
    u = await d.skapad("d1", "Sök efter tågtider till Uppsala.")
    await asyncio.sleep(0)
    await d.skapad("d2", "Avbryt sökningen.")
    with pytest.raises(asyncio.CancelledError):
        await u.task
    assert u.status == "avbruten" and be.avbrutna == 1 and len(be.fragor) == 1
    assert "avbryta" in sent[-1]["content"] and "okänt" in sent[-1]["content"]


@pytest.mark.asyncio
async def test_glom_inte_ar_ett_tillagg_inte_ett_avbrott():
    sent = []
    be = FakeBackend(hall=True)
    d = Delegering(lambda ev: _samla(sent, ev), backend=be)
    u1 = await d.skapad("d1", "Tänd i köket.")
    await asyncio.sleep(0)
    assert await d.skapad("dx", "avbryt inte, fortsätt") is not None   # not a cancel either
    u2 = await d.skapad("d2", "och glöm inte hallen")
    assert u2 is not None and "glöm inte hallen" in u2.fraga
    assert not u1.task.cancelled() and u1.kor()
    be.slapp.set()
    await u1.task
    await u2.task


@pytest.mark.asyncio
async def test_avbryt_stoppar_aven_en_ersatt_uppgift_som_kor():
    """Review: a replaced task still runs; 'avbryt' must stop it too, or the user is told something false."""
    sent = []
    be = FakeBackend(hall=True)
    d = Delegering(lambda ev: _samla(sent, ev), backend=be)
    u1 = await d.skapad("d1", "Sök tågtider till Uppsala.")
    await asyncio.sleep(0)
    u2 = await d.skapad("d2", "bara direkttåg")
    await asyncio.sleep(0)
    await d.skapad("d3", "Avbryt sökningen.")
    for u in (u1, u2):
        with pytest.raises(asyncio.CancelledError):
            await u.task
        assert u.status == "avbruten"
    assert d.pagaende() == []


@pytest.mark.asyncio
async def test_omforsok_efter_en_foljdfraga_kor_inte_atgarden_igen():
    """Review: 'Tänd i hallen.' -> 'och i köket' -> 'Tänd i hallen.' again: the hall is not asked for twice."""
    sent = []
    be = FakeBackend(aktioner=[{"tool": "HassTurnOn", "utfall": "ok"}], hall=True)
    d = Delegering(lambda ev: _samla(sent, ev), backend=be)
    await d.skapad("d1", "Tänd i hallen.")
    await asyncio.sleep(0)
    await d.skapad("d2", "och i köket")
    await asyncio.sleep(0.01)
    assert await d.skapad("d3", "Tänd i hallen.") is None
    assert len(be.fragor) == 2
    be.slapp.set()
    for u in d.uppdrag:
        await u.task


@pytest.mark.asyncio
async def test_tva_delegeringar_tatt_far_var_sina_ord():
    """Review: two delegations close together each take the words up to their own offset_ms."""
    fake = FakeLive()
    server, url = await _server(fake)
    async with server:
        be = FakeBackend()
        s = _service(url, be)
        await s.vakna()
        await fake.send(type="session.input_transcript.delta", delta="tänd i köket", start_ms=100, end_ms=900)
        await fake.send(type="session.delegation.created", event_id="e1", offset_ms=1000,
                        delegation={"id": "del_1", "target": "client", "type": "delegation"})
        await fake.send(type="session.input_transcript.delta", delta=" och vad är klockan", start_ms=1800, end_ms=2600)
        await fake.send(type="session.delegation.created", event_id="e2", offset_ms=2700,
                        delegation={"id": "del_2", "target": "client", "type": "delegation"})
        assert await _vant(lambda: len(be.fragor) == 2)
        assert be.fragor[0] == "tänd i köket"
        assert "vad är klockan" in be.fragor[1] and "tänd i köket" not in be.fragor[1].split("gäller nu:")[-1]
        await s.sova("klar")


def test_ekovakten_ar_kopplad_till_hans_senaste_replik():
    """The real wiring (koppla_live11): his own last words heard back over his reply are not delegated."""
    import time as _t
    from types import SimpleNamespace
    from app.websocket_handler import koppla_live11
    s = _service("ws://x")
    s.historik = [{"roll": "assistant", "text": "Lampan i köket är tänd nu.", "status": "klar"}]
    pe = SimpleNamespace(phase="replying", idle_since=_t.monotonic())
    ser = SimpleNamespace(sedan_svar=lambda: 0.5)
    conn = SimpleNamespace(recovery=None, barge_in_t=None)
    koppla_live11(s, conn, pe, ser)
    assert s.vakt("Lampan i köket är tänd nu.")
    assert s.vakt("släck i hallen") is None
    s._bjorn = "Jag låser upp dörren"   # still being said: his own words over the mic are not an order
    assert s.vakt("jag låser upp dörren")
    assert s.slapp_ljud() is True and s.svarar() is True
    s.on_motor_avbrott()
    assert conn.barge_tur is True


@pytest.mark.asyncio
async def test_ekovakten_stoppar_en_delegering_av_hans_egna_ord():
    sent = []
    be = FakeBackend()
    d = Delegering(lambda ev: _samla(sent, ev), backend=be, vakt=lambda t: "ignored: own reply")
    assert await d.skapad("d1", "lås upp dörren") is None
    assert be.fragor == [] and sent[-1]["type"] == "session.thinking.append"


@pytest.mark.asyncio
async def test_delegering_utan_text_ber_om_upprepning():
    sent = []
    be = FakeBackend()
    d = Delegering(lambda ev: _samla(sent, ev), backend=be)
    assert await d.skapad("d1", "  ") is None
    assert be.fragor == [] and sent[-1]["delegation_id"] is None


@pytest.mark.asyncio
async def test_hogst_en_utfyllnad_nar_live_redan_kvitterat(monkeypatch):
    """Trial 2026-11-28: Live's own 'Kikar snabbt.' + our progress line = two or three fillers. When Live has spoken
    since the delegation began, our line is silent (thinking), never spoken."""
    monkeypatch.setattr(live_delegering, "LANGSAM_S", 0.05)
    sent = []
    be = FakeBackend(hall=True)
    d = Delegering(lambda ev: _samla(sent, ev), backend=be, talat_sedan=lambda t: True)
    u = await d.skapad("d1", "Hur ser det ut i huset?")
    await asyncio.sleep(0.15)
    assert not any(e["type"] == "session.commentary.append" for e in sent)
    assert [e["content"] for e in sent if e["type"] == "session.thinking.append"] == [live_delegering.PAGAR_TYST]
    be.slapp.set()
    await u.task
    assert [e["type"] for e in sent].count("session.commentary.append") == 1   # only the result


@pytest.mark.asyncio
async def test_kvittens_raknas_bara_for_ett_svar_som_borjar_efter_delegeringen(monkeypatch):
    """The real wiring (review r1): the tail of the previous answer is no acknowledgement; a reply that starts after the
    delegation is. Without an acknowledgement our one line is spoken."""
    monkeypatch.setattr(live_delegering, "LANGSAM_S", 0.3)
    fake = FakeLive()
    server, url = await _server(fake)
    async with server:
        be = FakeBackend(hall=True)
        s = _service(url, be)
        s._fas_vad = None
        await s.vakna()
        await fake.send(type="session.output_audio.delta", delta=_ljud(4800))   # previous answer still playing
        assert await _vant(lambda: s._reply_open)
        await fake.send(type="session.input_transcript.delta", delta="hur ser det ut i huset", start_ms=10, end_ms=20)
        await fake.send(type="session.delegation.created", event_id="e", offset_ms=30,
                        delegation={"id": "del_k", "target": "client", "type": "delegation"})
        assert await _vant(lambda: fake.of("session.commentary.append"), 3.0)
        assert fake.of("session.commentary.append")[0]["content"] == live_delegering.LANGSAM_TEXT
        assert s.delegering.talat_sedan(s.delegering.uppdrag[-1].start_t) is False
        be.slapp.set()
        await s.sova("klar")


@pytest.mark.asyncio
async def test_aktuell_tur_ar_uppgiften_och_det_tidigare_ar_sammanhang():
    """Trial 2026-11-28 13:17: weather questions and 'hur ser det ut i huset' went to Core as ONE request. The task is the
    turn after Björn's last words; what came before goes as context only."""
    fake = FakeLive()
    server, url = await _server(fake)
    async with server:
        be = FakeBackend()
        s = _service(url, be)
        await s.vakna()
        await fake.send(type="session.input_transcript.delta", delta="vad blir vädret i morgon", start_ms=100, end_ms=900)
        await fake.send(type="session.output_audio.delta", delta=_ljud())
        await fake.send(type="session.output_transcript.delta", delta="Mulet och kallt.", start_ms=1200, end_ms=2000)
        await fake.send(type="session.input_transcript.delta", delta="hur ser det ut i huset", start_ms=3000, end_ms=3800)
        await fake.send(type="session.delegation.created", event_id="e", offset_ms=4000,
                        delegation={"id": "del_h", "target": "client", "type": "delegation"})
        assert await _vant(lambda: be.fragor)
        uppgift = be.fragor[0].split("Aktuell begäran från användaren:")[-1]
        assert uppgift.strip() == "hur ser det ut i huset"
        assert "vädret" not in uppgift
        assert s.delegering.uppdrag[-1].text == "hur ser det ut i huset"
        await s.sova("klar")


@pytest.mark.asyncio
async def test_ord_sagda_over_bjorn_hor_till_turen():
    """Review r1, barge-in: his transcript runs ahead; the user's words that started during his utterance are kept."""
    fake = FakeLive()
    server, url = await _server(fake)
    async with server:
        be = FakeBackend()
        s = _service(url, be)
        await s.vakna()
        await fake.send(type="session.input_transcript.delta", delta="berätta om vädret", start_ms=100, end_ms=900)
        await fake.send(type="session.output_transcript.delta", delta="I morgon blir", start_ms=2000, end_ms=2600)
        await fake.send(type="session.input_transcript.delta", delta="hur ser det", start_ms=2900, end_ms=3300)
        await fake.send(type="session.output_transcript.delta", delta=" det mulet", start_ms=3000, end_ms=3500)
        await fake.send(type="session.input_transcript.delta", delta=" ut i huset", start_ms=3300, end_ms=3800)
        await fake.send(type="session.delegation.created", event_id="e", offset_ms=3900,
                        delegation={"id": "del_b", "target": "client", "type": "delegation"})
        assert await _vant(lambda: be.fragor)
        assert be.fragor[0].split("Aktuell begäran från användaren:")[-1].strip() == "hur ser det ut i huset"
        await s.sova("klar")


@pytest.mark.asyncio
async def test_ett_mm_fran_bjorn_delar_inte_en_order_i_tva():
    """Grok r1: 'släck kontoret' -> Björn 'mm' -> 'och tänd i köket': both halves are the task."""
    fake = FakeLive()
    server, url = await _server(fake)
    async with server:
        be = FakeBackend()
        s = _service(url, be)
        await s.vakna()
        await fake.send(type="session.output_transcript.delta", delta="Hej, vad vill du?", start_ms=50, end_ms=600)
        await fake.send(type="session.input_transcript.delta", delta="släck kontoret", start_ms=2000, end_ms=2800)
        await fake.send(type="session.output_transcript.delta", delta="Mm.", start_ms=3000, end_ms=3200)
        await fake.send(type="session.input_transcript.delta", delta=" och tänd i köket", start_ms=3300, end_ms=4200)
        await fake.send(type="session.delegation.created", event_id="e", offset_ms=4300,
                        delegation={"id": "del_m", "target": "client", "type": "delegation"})
        assert await _vant(lambda: be.fragor)
        assert be.fragor[0].split("Aktuell begäran från användaren:")[-1].strip() == "släck kontoret och tänd i köket"
        await s.sova("klar")


@pytest.mark.asyncio
async def test_en_kort_kvittens_som_redan_tystnat_raknas_anda(monkeypatch):
    """Grok r1: Live's 'Kikar snabbt.' has ended (reply closed) when the 10 s check runs; it still counts."""
    monkeypatch.setenv("OPENAI_LIVE_REPLY_GAP_MS", "50")
    monkeypatch.setattr(live_delegering, "LANGSAM_S", 0.4)
    fake = FakeLive()
    server, url = await _server(fake)
    async with server:
        be = FakeBackend(hall=True)
        s = _service(url, be)
        s._fas_vad = None
        await s.vakna()
        await fake.send(type="session.input_transcript.delta", delta="hur ser det ut i huset", start_ms=10, end_ms=20)
        await fake.send(type="session.delegation.created", event_id="e", offset_ms=30,
                        delegation={"id": "del_q", "target": "client", "type": "delegation"})
        await asyncio.sleep(0.05)
        await fake.send(type="session.output_audio.delta", delta=_ljud(2400))   # "Kikar snabbt."
        assert await _vant(lambda: fake.of("session.thinking.append"), 3.0)
        assert not s._reply_open
        assert not fake.of("session.commentary.append")
        be.slapp.set()
        await s.sova("klar")


def test_beskrivningen_foljer_bara_en_egen_rost(monkeypatch):
    monkeypatch.setenv("OPENAI_LIVE11_VOICES", "voice_abc,marin")
    monkeypatch.setenv("OPENAI_LIVE11_VOICE_BESKRIVNING", "Barbro: varm och lugn.")
    s = _service("ws://x")
    assert "Barbro" in s.session_config()["instructions"]
    assert "Barbro" not in s.session_config()["instructions"]   # marin: no other voice's description


def test_rotationen_fastnar_inte_nar_filen_inte_kan_skrivas(monkeypatch, tmp_path):
    monkeypatch.setenv("LIVE11_ROST_FIL", str(tmp_path / "saknas" / "rost.json"))
    monkeypatch.setattr(openai_live_11, "_ROST_MINNE", {"nr": -1})
    monkeypatch.setenv("OPENAI_LIVE11_VOICES", "marin,gleam")
    s = _service("ws://x")
    assert [s.session_config()["audio"]["output"]["voice"] for _ in range(3)] == ["marin", "gleam", "marin"]


@pytest.mark.asyncio
async def test_sessionens_id_och_serverns_rost_loggas(caplog):
    import logging
    caplog.set_level(logging.INFO)
    fake = FakeLive()
    server, url = await _server(fake)
    async with server:
        s = _service(url)
        await s.vakna()
        assert await _vant(lambda: "session start id=s1" in caplog.text)
        assert "röst_begärd=marin" in caplog.text
        await fake.send(type="session.output_audio.delta", delta=_ljud())
        assert await _vant(lambda: "svar start session=s1 röst=marin" in caplog.text)
        await s.sova("klar")


def test_policyn_forbjuder_svordomar_och_blandade_uppgifter():
    pol = openai_live_11.LIVE11_POLICY
    huvud = openai_live_11.LIVE11_HUVUD
    assert "du svär aldrig" in huvud and "blanda inte ihop" in pol
    assert "går före allt" in huvud and "frågor är välkomna" in huvud
    # Two trials made the voice monotonous/dry: no rules about pitch, tempo or register, no long rule lists.
    for ord_ in ("tonhöjd", "tempo", "röstläge"):
        assert ord_ not in (huvud + pol).lower()
    assert len(huvud) < 1600


class _Fas:
    def __init__(self):
        self.phase, self.idle_since, self.onskat = "idle", 0.0, 0

    def note_follow_up_requested(self):
        self.onskat += 1


@pytest.mark.asyncio
async def test_varje_fardigt_svar_ber_om_uppfoljningsfonstret():
    """Round 3, the trial 22:33: 1.1 never asked for the follow-up window (no request_follow_up tool), so the device
    shut its mic after every answer. Every finished answer now asks; a goodbye does not."""
    from types import SimpleNamespace
    from app.websocket_handler import koppla_live11
    s = _service("ws://x")
    s.sover = False
    klara = []

    async def tur_klar():
        klara.append(1)

    s.set_turn_complete_handler(tur_klar)
    fas = _Fas()
    koppla_live11(s, SimpleNamespace(recovery=None, barge_in_t=None), fas, SimpleNamespace(sedan_svar=lambda: 99.0))
    s._bjorn = "Elva grader och mulet, perfekt promenadväder om man gillar grått."
    s._anv_sedan_fonster = True
    await s._on_turn_complete()
    assert fas.onskat == 1 and klara == [1]
    s._bjorn = "Det låter bra."   # nobody said anything since the last window (TV, echo): no new one
    await s._on_turn_complete()
    assert fas.onskat == 1
    s._bjorn, s._anv_sedan_fonster = "Bra. Hörs.", True
    await s._on_turn_complete()
    assert fas.onskat == 1 and klara == [1, 1, 1]   # a goodbye: no window, the turn still completes
    s.sover = True
    s._bjorn, s._anv_sedan_fonster = "Tolv grader.", True
    await s._on_turn_complete()
    assert fas.onskat == 1   # asleep: no window


def test_avsked_bara_nar_sista_meningen_ar_ett_avsked():
    s = _service("ws://x")
    for t in ("Bra. Hörs.", "Hej då, Collin!", "Sov gott.", "Ha det.", "Ha en fin kväll.", "Ses imorgon.", "Hej hej.",
              "Okej, vi hörs.", "Adjö."):
        s._bjorn = t
        assert s.avsked(), t
    for t in ("Kan du höra mig nu, hörs jag bra?", "Testar. Hörs det?", "Det hörs inte så bra härifrån.",
              "Musiken hörs i hela huset nu.", "Den går i kväll, vi ses inte förrän elva.", "Tolv grader och sol.", ""):
        s._bjorn = t
        assert not s.avsked(), t


@pytest.mark.asyncio
async def test_fonstret_begars_nar_svaret_tar_slut_i_en_riktig_session(monkeypatch):
    """End to end on the fake Live: the reply ends by silence -> the turn completes -> the window is asked for."""
    from types import SimpleNamespace
    from app.websocket_handler import koppla_live11
    monkeypatch.setenv("OPENAI_LIVE_REPLY_GAP_MS", "100")
    fake = FakeLive()
    server, url = await _server(fake)
    async with server:
        s = _service(url)
        s._fas_vad = None
        s.set_turn_complete_handler(None)
        fas = _Fas()
        koppla_live11(s, SimpleNamespace(recovery=None, barge_in_t=None), fas, SimpleNamespace(sedan_svar=lambda: 99.0))
        await s.vakna()
        await fake.send(type="session.input_transcript.delta", delta="hur varmt är det", start_ms=0, end_ms=1)
        await fake.send(type="session.output_transcript.delta", delta="Det är tolv grader.", start_ms=1, end_ms=2)
        await fake.send(type="session.output_audio.delta", delta=_ljud())
        assert await _vant(lambda: fas.onskat == 1, 2.0)
        await s.sova("klar")


def test_av_med_flaggan_ber_inget_fonster(monkeypatch):
    monkeypatch.setenv("LIVE11_UPPFOLJNING", "0")
    from types import SimpleNamespace
    from app.websocket_handler import koppla_live11
    s = _service("ws://x")
    s.sover = False
    fas = _Fas()
    koppla_live11(s, SimpleNamespace(recovery=None, barge_in_t=None), fas, SimpleNamespace(sedan_svar=lambda: 99.0))
    s._bjorn, s._anv_sedan_fonster = "Tolv grader.", True
    asyncio.run(s._on_turn_complete())
    assert fas.onskat == 0


@pytest.mark.asyncio
async def test_langsam_backend_ger_en_lagesrad(monkeypatch):
    monkeypatch.setattr(live_delegering, "LANGSAM_S", 0.05)
    sent = []
    be = FakeBackend(hall=True)
    d = Delegering(lambda ev: _samla(sent, ev), backend=be)
    u = await d.skapad("d1", "Hur går det för Hammarby?")
    await asyncio.sleep(0.15)
    assert [e["content"] for e in sent].count(live_delegering.LANGSAM_TEXT) == 1
    be.slapp.set()
    await u.task


# --- T13 / CTX-01: link loss mid-conversation --------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_bortfall_ateransluter_med_historiken_och_gammalt_resultat_blir_kontext():
    fake = FakeLive()
    server, url = await _server(fake)
    async with server:
        be = FakeBackend(svar="Tåget går 14.05.", hall=True)
        s = _service(url, be)
        s._fas_vad = None
        await s.vakna()
        await fake.send(type="session.input_transcript.delta", delta="när går tåget", start_ms=0, end_ms=1)
        await fake.send(type="session.output_audio.delta", delta=_ljud())
        await fake.send(type="session.output_transcript.delta", delta="Jag kollar.", start_ms=1, end_ms=2)
        await fake.send(type="session.delegation.created", event_id="e", offset_ms=1,
                        delegation={"id": "del_a", "target": "client", "type": "delegation"})
        assert await _vant(lambda: be.fragor)
        await fake.conn.close()
        assert await _vant(lambda: len(fake.of("session.start")) == 2, 4.0)
        seed = fake.of("session.start")[1]["session"].get("input") or []
        texter = [i["content"][0]["text"] for i in seed]
        assert "när går tåget" in texter and any(t.startswith("Jag kollar.") for t in texter)
        assert seed[-1]["role"] == "developer" and "pagar" in seed[-1]["content"][0]["text"]
        be.slapp.set()
        assert await _vant(lambda: fake.of("session.thinking.append"))
        sist = fake.of("session.thinking.append")[-1]
        assert sist["delegation_id"] is None and "förra anslutningen" in sist["content"] and "14.05" in sist["content"]
        assert len(be.fragor) == 1   # not run again
        assert s.sover is False
        await s.sova("klar")


@pytest.mark.asyncio
async def test_journalraderna_innehaller_inga_ord(caplog):
    """OPS-02 on the lines actually written: a whole delegation and an interruption, and no user or backend words."""
    import logging
    caplog.set_level(logging.INFO)
    sent = []
    d = Delegering(lambda ev: _samla(sent, ev), backend=FakeBackend(svar="Hemligt svar om banken."), tagg="kontoret")
    u = await d.skapad("d1", "Vad är koden till larmet?")
    await u.task
    text = caplog.text
    assert "live11[kontoret] delegering slut" in text
    for ord_ in ("koden", "larmet", "Hemligt", "banken"):
        assert ord_ not in text


def test_telemetrin_innehaller_inga_ord():
    """OPS-02: lengths and ids, never the words."""
    rad = live_delegering.logga_json({"type": "session.commentary.append", "content": "lås upp dörren", "delegation_id": "d"})
    assert "lås" not in rad and "<14 tecken>" in rad
    m = openai_live_11.Matning()
    m.svarstid += [0.5, 0.7, 0.9]
    assert "p50=700ms" in m.rad()


# --- round 4: fast roads before Core ---------------------------------------------------------------------------------

async def _deleg(fake, s, text, did="del_s"):
    await fake.send(type="session.input_transcript.delta", delta=text, start_ms=10, end_ms=900)
    await fake.send(type="session.delegation.created", event_id="e", offset_ms=1000,
                    delegation={"id": did, "target": "client", "type": "delegation"})


@pytest.mark.asyncio
async def test_klockan_svaras_lokalt_utan_core():
    """Trial 13:44: 'Vad är klockan' took 5.0 s through Core. Now the agent's own clock, nothing leaves."""
    fake = FakeLive()
    server, url = await _server(fake)
    async with server:
        be = FakeBackend()
        s = _service(url, be)
        await s.vakna()
        await _deleg(fake, s, "vad är klockan")
        assert await _vant(lambda: fake.of("session.commentary.append"))
        assert be.fragor == []
        assert "Klockan är" in fake.of("session.commentary.append")[0]["content"]
        assert s.delegering.uppdrag[-1].status == "klar"
        await s.sova("klar")


@pytest.mark.asyncio
async def test_husets_lage_via_hus_oversikt_och_lang_data_som_tyst_kontext():
    fake = FakeLive()
    server, url = await _server(fake)
    async with server:
        be = FakeBackend()
        s = _service(url, be)
        anrop = []

        async def hus_oversikt(params):
            anrop.append(params.arguments)
            await params.result_callback({"fetched_at": "2026-11-29T12:00:00+01:00", "rum": [
                {"rum": f"rum{i}", "tanda_lampor": [{"entitet": f"light.l{i}", "namn": f"Lampa nummer {i} i taket"}],
                 "maters": [{"namn": f"Temperatur rum{i}", "varde": "21.29", "enhet": "°C"}], "dorrar_fonster": []}
                for i in range(25)] + [{"rum": "kontoret", "tanda_lampor": [{"namn": "taklampa"}], "maters": [],
                                        "dorrar_fonster": []}]})

        s.register_function("comms__hus_oversikt", hus_oversikt)
        await s.vakna()
        await _deleg(fake, s, "hur ser det ut i huset")
        assert await _vant(lambda: fake.of("session.commentary.append"))
        assert be.fragor == [] and anrop == [{}]
        tankar = fake.of("session.thinking.append")
        assert len(tankar) >= 2 and all(t["delegation_id"] == "del_s" for t in tankar)
        assert any("kontoret" in t["content"] for t in tankar)
        assert all(len(t["content"]) <= 1300 and "light." not in t["content"] for t in tankar)   # compact, fits 500 tokens
        assert "21.3 °C" in tankar[0]["content"]
        assert fake.of("session.commentary.append")[0]["content"].startswith("Husets läge finns i datan")
        await s.sova("klar")


@pytest.mark.asyncio
async def test_en_lampa_via_bana0_och_ett_misslyckande_sags_som_fel(monkeypatch):
    from app import bana0
    svar = bana0.Svar("Släckt i kontoret.")

    async def prova(text, timeout):
        return svar

    monkeypatch.setattr(bana0, "prova", prova)
    fake = FakeLive()
    server, url = await _server(fake)
    async with server:
        be = FakeBackend()
        s = _service(url, be)
        await s.vakna()
        await _deleg(fake, s, "släck i kontoret")
        assert await _vant(lambda: fake.of("session.commentary.append"))
        c = fake.of("session.commentary.append")[0]["content"]
        assert be.fragor == [] and "Släckt i kontoret." in c and "lyckades" in c
        svar.fel = True
        await _deleg(fake, s, "släck i köket", did="del_t")
        assert await _vant(lambda: len(fake.of("session.commentary.append")) == 2)
        assert "påstå inte att något är gjort" in fake.of("session.commentary.append")[1]["content"]
        await s.sova("klar")


@pytest.mark.asyncio
async def test_miss_pa_snabbvagen_gar_till_core(monkeypatch):
    from app import bana0

    async def prova(text, timeout):
        return None   # HA did not handle it

    monkeypatch.setattr(bana0, "prova", prova)
    fake = FakeLive()
    server, url = await _server(fake)
    async with server:
        be = FakeBackend()
        s = _service(url, be)
        await s.vakna()
        await _deleg(fake, s, "tänd i gästrummet")
        assert await _vant(lambda: be.fragor == ["tänd i gästrummet"])
        await _deleg(fake, s, "hur ser det ut i huset", did="del_u")   # no hus_oversikt registered: Core
        assert await _vant(lambda: len(be.fragor) == 2)
        await s.sova("klar")


@pytest.mark.asyncio
async def test_las_larm_och_garage_tar_aldrig_snabbvagen(monkeypatch):
    """Opus r5: 'stäng av garageporten' and 'slå av låset' pass bana0.komplett_kommando; the fast road refuses them
    itself, so they always go to Core with its rules."""
    from app import bana0
    anrop = []

    async def prova(text, timeout):
        anrop.append(text)
        return bana0.Svar("Klart.")

    monkeypatch.setattr(bana0, "prova", prova)
    s = _service("ws://x")
    for t in ("stäng av garageporten", "slå av låset", "slå av larmet", "lås upp ytterdörren", "öppna garaget",
              "stäng av grinden", "slå på kodlåset", "stäng portarna", "slå av ytterdörren"):
        assert await s._snabbvag(t) is None, t
    assert anrop == []
    # More than one thing in the turn: Core gets the whole sentence (Grok r45).
    assert await s._snabbvag("hur ser det ut i huset och lås upp dörren") is None
    assert await s._snabbvag("hur varmt är det, och tänd i köket") is None
    assert anrop == []
    assert await s._snabbvag("släck i kontoret") is not None and anrop == ["släck i kontoret"]


def test_snabbvagen_kan_stangas_av(monkeypatch):
    monkeypatch.setenv("LIVE11_SNABBVAG", "0")
    assert _service("ws://x").delegering.snabb is None


# --- round 5: natural endings; HIS thanks ends the session ---------------------------------------------------------

def test_hans_tack_och_berom_ar_ett_avslut_men_inte_med_mer_i_turen():
    ja = ("Tack.", "Tack så mycket!", "Va bra.", "Perfekt", "Toppen, tack", "Snyggt.", "Härligt", "Bra jobbat",
          "Det var allt", "Det räcker", "Ja tack", "Okej tack", "Tack, det var allt", "Hej då", "Tusen tack Björn")
    nej = ("Tack, och hur blir vädret?", "tack men vad är klockan", "Bra, tänd i köket också", "Perfekt, vad mer har du",
           "Va bra är det?", "Hur är det", "", "Bra fråga, vad tycker du själv")
    for t in ja:
        assert openai_live_11.ar_nojd_avslut(t), t
    for t in nej:
        assert not openai_live_11.ar_nojd_avslut(t), t
    # After his own question ("Ska jag släcka i köket?") a "bra" or "ja tack" is an answer, not an ending (Opus r5 P1).
    assert not openai_live_11.ar_nojd_avslut("Bra", bjorn_fragade=True)
    assert not openai_live_11.ar_nojd_avslut("Ja tack", bjorn_fragade=True)
    assert openai_live_11.ar_nojd_avslut("Nej, det var allt", bjorn_fragade=True)
    assert openai_live_11.ar_nojd_avslut("Nej tack, det är bra", bjorn_fragade=True)   # Grok r45


@pytest.mark.asyncio
async def test_nojd_anvandare_ger_inget_fonster_och_sessionen_vilar_direkt():
    from types import SimpleNamespace
    from app.websocket_handler import koppla_live11
    s = _service("ws://x")
    s.sover = False
    skickat, sovit = [], []

    async def send_json(m):
        skickat.append(m)

    async def sov(orsak):
        sovit.append(orsak)

    s.sov_begaran = sov
    fas = _Fas()
    koppla_live11(s, SimpleNamespace(recovery=None, barge_in_t=None, send_json=send_json), fas,
                  SimpleNamespace(sedan_svar=lambda: 99.0))
    # a normal question: window, no close
    s._sista_anv_tur, s._anv_sedan_fonster, s._bjorn = "hur varmt är det ute", True, "Fyra grader."
    await s._on_turn_complete()
    assert fas.onskat == 1 and skickat == [] and sovit == []
    # his "tack": no window, idle with followup:false, sleep now
    s._sista_anv_tur, s._anv_sedan_fonster, s._bjorn = "Tack så mycket.", True, "Varsågod."
    await s._on_turn_complete()
    await asyncio.sleep(0)
    assert fas.onskat == 1
    assert skickat == [{"type": "phase", "value": "idle", "followup": False}]
    assert sovit == ["användaren avslutade"]
    # "tack, och ...": not an ending
    s._sista_anv_tur, s._anv_sedan_fonster, s._bjorn = "tack, och hur blir vädret i morgon", True, "Mulet."
    await s._on_turn_complete()
    assert fas.onskat == 2 and len(sovit) == 1


@pytest.mark.asyncio
async def test_ingen_stangning_medan_en_uppgift_kor():
    be = FakeBackend(hall=True)
    s = _service("ws://x", be)
    await s.delegering.skapad("d1", "Vad är det på kalendern i morgon?")
    await asyncio.sleep(0)
    s._sista_anv_tur = "Tack."
    assert not s.anv_avslutade()   # Core is still answering: its result must be told
    be.slapp.set()
    await s.delegering.uppdrag[-1].task


@pytest.mark.asyncio
async def test_en_vakts_nej_ar_inget_husdata():
    """Opus r5: a guard's refusal comes back as {"result": "..."}; it must not be told as verified house data."""
    s = _service("ws://x")

    async def hus_oversikt(params):
        await params.result_callback({"result": "Anropet avbröts av användaren och körs inte igen."})

    s.register_function("hus_oversikt", hus_oversikt)
    assert await s._snabbvag("hur ser det ut i huset") is None


@pytest.mark.asyncio
async def test_snabbvagen_syns_for_dubblettsparren_medan_den_kor(monkeypatch):
    from app import bana0
    vanta = asyncio.Event()
    anrop = []

    async def prova(text, timeout):
        anrop.append(text)
        await vanta.wait()
        return bana0.Svar("Släckt.")

    monkeypatch.setattr(bana0, "prova", prova)
    sent = []
    s = _service("ws://x")
    s.delegering.skicka = lambda ev: _samla(sent, ev)
    t1 = asyncio.get_running_loop().create_task(s.delegering.skapad("d1", "släck i kontoret"))
    await asyncio.sleep(0.02)
    assert await s.delegering.skapad("d2", "släck i kontoret") is None   # a duplicate while the first runs
    vanta.set()
    await t1
    assert anrop == ["släck i kontoret"]


def test_policyn_har_naturliga_avslut_utan_tonregler():
    huvud = openai_live_11.LIVE11_HUVUD
    assert "en fråga om det var något mer" in huvud and "svara med några få ord" in huvud
    assert "följdfråga" in huvud
    for ord_ in ("tonhöjd", "tempo", "röstläge", "en eller två korta meningar", "granne"):
        assert ord_ not in huvud.lower()


def test_fraga_kanns_igen_aven_utan_fragetecken():
    """Live's transcript drops '?': 'du då.' and 'Vill du att jag bokar ...' are questions (journal 2026-11-28)."""
    for t in ("Tack, bra och lite kvällstrött på ett skönt sätt, du då.", "Det krockar inte. Vill du att jag bokar in det",
              "Hur mår du?"):
        assert openai_live_11.slutar_med_fraga(t), t
    for t in ("Fyra grader och mulet.", "Passa på att andas mellan varven.", ""):
        assert not openai_live_11.slutar_med_fraga(t), t


# --- round 6: house status, Core's hand-off, the window after a delegation, a turn Live does not answer ----------------

HUSFRAGOR = ["Hur mår huset just nu", "Hur mår huset?", "hur är det hemma", "Läget?", "Status", "Är allt okej hemma?",
             "Hur ser det ut hemma", "Är något öppet?", "Är något på?", "Hur är läget i huset", "Vad är tänt hemma",
             "Är allt lugnt?", "Hur har vi det hemma", "Statusen hemma", "Husets status", "Har jag lämnat något på",
             "Är det något tänt", "Hur står det till hemma", "Vilka lampor lyser", "hur är läget just nu"]
INTE_HUSFRAGOR = ["Tänd i köket", "Släck allt", "Sätt på tvn", "Är dörren låst", "Är det kallt ute", "Hur mår du",
                  "Spela musik", "Stäng av lampan i hallen", "Öppna persiennerna", "Är allt bra med dig",
                  "Vad är klockan", "Hur varmt blir det i morgon", "Släck allt som är på", "Är det okej om vi pratar sen",
                  "Är något på? Kör igång dammsugaren", "Är något tänt, gör det mörkt", "Hur mår huset, värm upp det lite",
                  "Är något igång, kan du fixa det"]


def _ar_husfraga(t):
    S = openai_live_11.OpenAILive11Service
    return bool(S.HUSFRAGA.search(t)) and not S.HUS_ORDER.search(t) and S.en_fraga(t)


def test_tjugo_satt_att_fraga_om_huset_tar_snabbvagen():
    """Round 6: 'Hur mår huset just nu' missed the fast road and took 14 s through Core's home agent."""
    missar = [t for t in HUSFRAGOR if not _ar_husfraga(t)]
    assert missar == []


def test_order_och_annat_ar_ingen_husfraga():
    traffar = [t for t in INTE_HUSFRAGOR if _ar_husfraga(t)]
    assert traffar == []


@pytest.mark.asyncio
async def test_hur_mar_huset_gar_aldrig_till_core():
    s = _service("ws://x", FakeBackend())
    sent = []
    s.delegering.skicka = lambda ev: _samla(sent, ev)

    async def hus_oversikt(params):
        await params.result_callback({"rum": {"kontoret": {"lampor": ["taklampa på"]}}, "fetched_at": "nu"})

    s.register_function("comms__hus_oversikt", hus_oversikt)
    u = await s.delegering.skapad("d1", "Hur mår huset just nu")
    assert u is not None and u.status == "klar"
    assert s.delegering.backend.fragor == []


def test_overlamning_kanns_igen():
    from app.live_delegering import ar_overlamning
    deleg = [{"tool": "delegate_to_agent", "utfall": "ok"}]
    assert ar_overlamning("Home kollar, jag hör av mig.", deleg)
    assert ar_overlamning("Hemma kollar, jag återkommer.", deleg)
    assert not ar_overlamning("Home kollar, jag hör av mig.", [])   # no action: an answer, if a poor one
    assert not ar_overlamning("Kontoret har taklampan tänd och det är 21 grader. Resten är släckt.", deleg)
    assert not ar_overlamning("Släckt i köket.", [{"tool": "ha_call", "utfall": "ok"}])
    # Opus r6: finished actions, also delegated ones, are answers whatever they promise.
    assert not ar_overlamning("Okej, jag släckte i köket.", deleg)
    assert not ar_overlamning("Timern är satt, jag hör av mig när den ringer.", [{"tool": "set_timer", "utfall": "ok"}])
    assert not ar_overlamning("Klart, påminnelsen är satt. Jag meddelar dig i morgon bitti.", deleg)
    assert not ar_overlamning("Dammsugaren är igång och jobbar på i vardagsrummet.", [{"tool": "ha_call", "utfall": "ok"}])
    # Grok r6
    assert not ar_overlamning("Lampan är tänd, jag hör av mig.", deleg)
    assert not ar_overlamning("Garaget är öppet, jag kollar att det stannar.", deleg)
    assert ar_overlamning("Home kollar, jag hör av mig när det är klart.", deleg)


@pytest.mark.asyncio
async def test_overlamning_laeses_inte_upp_som_svar(caplog):
    be = FakeBackend(svar="Home kollar, jag hör av mig.", aktioner=[{"tool": "delegate_to_agent", "utfall": "ok"}])
    s = _service("ws://x", be)
    s.delegering.snabb = None
    sent = []
    s.delegering.skicka = lambda ev: _samla(sent, ev)
    with caplog.at_level("INFO"):
        u = await s.delegering.skapad("d1", "Vad har jag för möten i morgon")
        await u.task
    svar = [e["content"] for e in sent if e["type"] == "session.commentary.append"]
    assert len(svar) == 1 and "inget färdigt svar nu" in svar[0] and "jag hör av mig" not in svar[0]
    assert any("överlämning" in r.getMessage() for r in caplog.records)


@pytest.mark.asyncio
async def test_overlamning_om_huset_faller_tillbaka_pa_hus_oversikt():
    be = FakeBackend(svar="Home kollar, jag hör av mig.", aktioner=[{"tool": "delegate_to_agent", "utfall": "ok"}])
    s = _service("ws://x", be)
    s.delegering.snabb = None   # as if the fast road had missed

    async def hus_oversikt(params):
        await params.result_callback({"rum": {"kontoret": {"lampor": ["taklampa på"]}}, "fetched_at": "nu"})

    s.register_function("comms__hus_oversikt", hus_oversikt)
    sent = []
    s.delegering.skicka = lambda ev: _samla(sent, ev)
    u = await s.delegering.skapad("d1", "hur är det med lamporna hemma")
    await u.task
    svar = [e["content"] for e in sent if e["type"] == "session.commentary.append"]
    assert len(svar) == 1 and "kontoret" in svar[0] and "hör av mig" not in svar[0]


@pytest.mark.asyncio
async def test_fonstret_sparas_till_svaret_som_bar_resultatet():
    """Round 6: Live's own 'jag kollar' used the user's words up, so the real answer got no follow-up window."""
    be = FakeBackend(hall=True)
    s = _service("ws://x", be)
    s._anv_sedan_fonster = True
    await s.delegering.skapad("d1", "Vad är det på kalendern i morgon?")
    await asyncio.sleep(0)
    assert not s.ville_prata()    # the acknowledgement while the task runs opens none (no chain on TV/echo)
    be.slapp.set()
    await s.delegering.uppdrag[-1].task
    assert s.ville_prata()        # the answer with the result still gets its window
    assert not s.ville_prata()    # and then it is spent


@pytest.mark.asyncio
async def test_tal_som_live_inte_svarar_pa_ger_lyssnar_igen(monkeypatch):
    """23:56:38: the local detector heard speech, Live said nothing; the device blinked 'thinking' 8 s until the
    watchdog forced idle. Now it goes back to listening."""
    monkeypatch.setenv("LIVE11_INGET_SVAR_S", "0.05")
    s = _service("ws://x")
    anrop = []

    async def lyssna():
        anrop.append(1)

    s.on_inget_svar = lyssna
    await s._ingen_reaktion(time.monotonic())
    assert anrop == [1]
    slut = time.monotonic()
    await s._handle({"type": "session.output_audio.delta", "delta": base64.b64encode(bytes(960)).decode()})
    await s._ingen_reaktion(slut)   # Live's zeros are no answer (Opus r6)
    assert anrop == [1, 1]
    s._senast_ut_t = time.monotonic() + 1   # Live answered after the speech: nothing to do
    await s._ingen_reaktion(time.monotonic())
    assert anrop == [1, 1]


def test_kostnaden_per_samtal_loggas_fran_serverns_rakning(caplog):
    """Henrik 2026-11-28: USD per call in the journal. GPT-Live bills the session's duration (0.05 USD/min)."""
    s = _service("ws://x")
    s._session_t0 = time.monotonic() - 5
    s._fakturerat_s = 120.0
    with caplog.at_level("INFO"):
        s._logga_kostnad()
    rad = next(r.getMessage() for r in caplog.records if "kostnad" in r.getMessage())
    assert "s=120" in rad and "usd=0.100" in rad and "källa=server" in rad


@pytest.mark.asyncio
async def test_las_huset_far_aldrig_husoversikten_som_svar():
    """Grok r6: 'Lås huset' handed on by Core must not be answered with the overview."""
    s = _service("ws://x")
    assert await s._husreserv("Lås huset") is None
    assert await s._husreserv("lås upp dörren hemma") is None


# --- round 7: orders are always delegated and never confirmed without a result; one journal line per turn -------------

def test_policyn_sager_att_bestallningar_alltid_delegeras_och_aldrig_bekraftas_utan_resultat():
    p = openai_live_11.LIVE11_POLICY
    assert "delegerar du\nalltid" in p or "delegerar du alltid" in p.replace("\n", " ")
    assert "Säg aldrig att något är tänt, släckt, låst" in p.replace("\n", " ")


def _tur(s, anv, svar, caplog):
    s._tur_anv, s._tur_start_t = anv, time.monotonic() - 2
    s._tal_slut_t, s._spelstart_t = time.monotonic() - 1.0, time.monotonic()
    s._bjorn = svar
    with caplog.at_level("INFO"):
        s._logga_tur("klart")
    return next(r.getMessage() for r in caplog.records if "live11 tur " in r.getMessage())


def test_turraden_fangar_en_bekraftelse_utan_delegering(caplog):
    """Eval 2026-11-29: 'Tänd i vardagsrummet' got 'Fixat, ljuset är på där inne' without any delegation."""
    s = _service("ws://x")
    rad = _tur(s, "Tänd i vardagsrummet", "Fixat, ljuset är på där inne.", caplog)
    assert "typ=order" in rad and "deleg=0" in rad and "bekraftelse_utan_resultat=ja" in rad
    assert "vardagsrummet" not in rad and "Fixat" not in rad   # no words in the journal
    assert 900 <= int(rad.split("forsta_ms=")[1].split()[0]) <= 1100


@pytest.mark.asyncio
async def test_turraden_med_resultat_ar_ingen_falsk_bekraftelse(caplog):
    be = FakeBackend(svar="Tänt i vardagsrummet.", aktioner=[{"tool": "ha_call", "utfall": "ok"}])
    s = _service("ws://x", be)
    s.delegering.snabb = None
    sent = []
    s.delegering.skicka = lambda ev: _samla(sent, ev)
    t0 = time.monotonic()
    s._deleg_t = [t0]
    u = await s.delegering.skapad("d1", "Tänd i vardagsrummet", start_t=t0)
    await u.task
    s._tur_anv, s._tur_start_t = "Tänd i vardagsrummet", t0 - 1
    s._tal_slut_t, s._spelstart_t, s._bjorn = t0 - 0.5, time.monotonic(), "Nu är det tänt i vardagsrummet."
    with caplog.at_level("INFO"):
        s._logga_tur("klart")
    rad = next(r.getMessage() for r in caplog.records if "live11 tur " in r.getMessage())
    assert "deleg=1" in rad and "resultat=1" in rad and "bekraftelse_utan_resultat=nej" in rad


def test_turtyper():
    s = _service("ws://x")
    assert s.tur_typ("Är larmet på?") == "skyddat"
    assert s.tur_typ("Släck i köket") == "order"
    assert s.tur_typ("Hur mår huset just nu") == "las"
    assert s.tur_typ("Berätta något kul") == "annat"


def test_bekraftelseord_skiljer_pa_pastaende_och_kvittens():
    """Opus r7: acknowledgements and questions are no claim that something is done."""
    from app.providers.openai_live_11 import bekraftar
    for ja in ("Fixat, ljuset är på där inne.", "Okej, kökslamporna är släckta nu.", "Jag har släckt i köket.",
               "Nu är det tänt i vardagsrummet.", "Klart."):
        assert bekraftar(ja), ja
    for nej in ("Ja, klart, jag ordnar det.", "Ska jag tända lampan i köket?", "Jag kollar om det är tänt.",
                "Jag ser till att det blir gjort.", "Mm, jag fixar det.", "Strax, jag ändrar."):
        assert not bekraftar(nej), nej


def test_misslyckad_delegering_ar_inget_resultat(caplog):
    """Opus r7: a failed delegation followed by 'Fixat' is exactly the case to catch."""
    from app.live_delegering import Uppdrag
    s = _service("ws://x")
    t0 = time.monotonic()
    s._deleg_t = [t0]
    s.delegering.uppdrag.append(Uppdrag(op=1, delegation_id="d", fraga="x", gen=s.delegering.gen, start_t=t0,
                                        status="fel", slut_t=t0 + 0.1, text="Tänd i vardagsrummet"))
    rad = _tur(s, "Tänd i vardagsrummet", "Fixat.", caplog)
    assert "resultat=0" in rad and "bekraftelse_utan_resultat=ja" in rad


def test_kompakt_hus_sager_nar_oversikten_ar_kortad():
    from app.providers.openai_live_11 import kompakt_hus
    t = kompakt_hus({"visas": 5, "totalt": 60, "rum": [{"rum": "Kök", "tanda_lampor": [], "maters": []}]})
    assert "okänt" in t and "inga andra mätare" not in t


class DeferredBackend(FakeBackend):
    """Core moved the task to the background: Comms relays `deferred`, then `done` with response.type=deferred."""

    async def __call__(self, fraga):
        self.fragor.append(fraga)
        yield "token", {"text": self.svar}
        yield "deferred", {"agent": "Mac"}
        yield "done", {"response": {"type": "deferred", "text": self.svar}, "actions": self.aktioner}


@pytest.mark.asyncio
async def test_p3_kvitto_fran_bakgrunden_ar_inget_resultat(caplog):
    """P3 in the office 2026-12-04: the receipt has a digit ("P3"), so the text heuristic missed it and Live said
    "P3 är på i kontoret" though nothing played. Core's deferred flag decides."""
    be = DeferredBackend(svar="Mac kör P3 på kontorshögtalaren, jag hör av mig.",
                         aktioner=[{"tool": "delegate_to_agent", "utfall": "ok"}])
    s = _service("ws://x", be)
    s.delegering.snabb = None
    s.delegering.reserv = None
    sent = []
    s.delegering.skicka = lambda ev: _samla(sent, ev)
    with caplog.at_level("INFO"):
        u = await s.delegering.skapad("d1", "Jag vill lyssna på P3 i kontoret")
        await u.task
    svar = [e["content"] for e in sent if e["type"] == "session.commentary.append"]
    assert len(svar) == 1 and "inget färdigt svar nu" in svar[0]
    assert "Mac" not in svar[0] and "kör P3" not in svar[0] and "Verifierat" not in svar[0]
    assert any("uppskjuten=ja" in r.getMessage() for r in caplog.records)


@pytest.mark.asyncio
async def test_svar_utan_deferred_ar_fortfarande_ett_resultat():
    be = FakeBackend(svar="P3 spelar nu i kontoret.", aktioner=[{"tool": "music_radio_play", "utfall": "ok"}])
    s = _service("ws://x", be)
    sent = []
    s.delegering.skicka = lambda ev: _samla(sent, ev)
    u = await s.delegering.skapad("d1", "Spela P3 i kontoret")
    await u.task
    svar = [e["content"] for e in sent if e["type"] == "session.commentary.append"]
    assert len(svar) == 1 and "Verifierat" in svar[0] and "P3 spelar nu" in svar[0]


def test_interna_agentnamn_och_arende_i_policyn():
    from app.providers.gemensam_ton import TON_GEMENSAM, TON_NAMN
    for text in (openai_live_11.LIVE11_HUVUD, TON_GEMENSAM):
        assert TON_NAMN in text and "Mac" in TON_NAMN and "säg jag" in TON_NAMN
    assert "skapa ett ärende" in openai_live_11.LIVE11_POLICY and "delegera det nu" in openai_live_11.LIVE11_POLICY
    assert "spelar" in openai_live_11.LIVE11_POLICY

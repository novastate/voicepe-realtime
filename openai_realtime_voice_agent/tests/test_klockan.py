"""The clock without the cloud (raawr US-032 AC-7): local STT text -> cached clips,
neither comms nor the model asked."""
from datetime import datetime, timezone

import httpx
import pytest

from app import bana0, klockan
from tests.test_bana0 import FakeService, _transcript, _wyoming, comms  # noqa: F401

FEM_SATT = [
    "Vad är klockan?",
    "Hur mycket är klockan?",
    "Var är klockan?",  # how Whisper heard it live, 2026-10-02
    "Vet du vad klockan är?",
    "Hej Björn, hur dags är det nu?",
]


@pytest.mark.parametrize("text", FEM_SATT + [
    "vad e klockan", "Vad är klockan just nu?", "Vad är klockan nu då?", "Björn, vad är klockan?",
    "Vad är klockan, Björn?", "Vad är tiden?",
    # how Whisper heard Henrik live, 2026-10-09
    "Böda klockan.", "Börda klockan.", "Vad är det klockan?", "Hur mycket klockan.",
])
def test_klockfragor_kanns_igen(text):
    assert klockan.ar_klockfraga(text)


@pytest.mark.parametrize("text", [
    None, "", "Klockan.", "klockan sju", "ställ klockan på sju", "väck mig klockan sex",
    "tänd lampan i kontoret",
    "vad är klockan i New York", "sätt en timer på tio minuter",
    "ställ klockan", "väck mig klockan", "när är klockan sju", "tänd lampan klockan", "Vai då kan?",
    # A's list of orders whose time Whisper dropped (review of #29): they go to the model
    "larma mig klockan", "larma klockan", "vakna klockan", "ring mig klockan", "påminna mig klockan",
    "starta ugnen klockan", "spela musik klockan", "stoppa musiken klockan", "pausa musiken klockan",
    "kör roboten klockan", "öppna garaget klockan", "schemalägg städning klockan", "alarm klockan",
    "väckarklocka klockan", "byt klockan", "ändra klockan", "glöm inte klockan", "vi ses klockan",
])
def test_annat_ar_ingen_klockfraga(text):
    assert not klockan.ar_klockfraga(text)


def _kl(h, m, tz=klockan.TZ, manad=10):
    return datetime(2026, manad, 7, h, m, tzinfo=tz)


@pytest.mark.parametrize("nu, sagt", [
    # The way a Swede says it: twelve-hour dial, to the nearest five minutes.
    (_kl(17, 20), "Hon är tjugo över fem."),
    (_kl(17, 19), "Hon är tjugo över fem."),
    (_kl(17, 25), "Hon är fem i halv sex."),
    (_kl(17, 30), "Hon är halv sex."),
    (_kl(17, 35), "Hon är fem över halv sex."),
    (_kl(17, 45), "Hon är kvart i sex."),
    (_kl(17, 58), "Hon är sex."),
    (_kl(9, 5), "Hon är fem över nio."),
    (_kl(9, 15), "Hon är kvart över nio."),
    (_kl(0, 0), "Hon är tolv."),
    (_kl(12, 40), "Hon är tjugo i ett."),
    (_kl(23, 58), "Hon är tolv."),
    (_kl(11, 30), "Hon är halv tolv."),
    # UTC in, Stockholm out: summer +2, winter +1.
    (_kl(12, 30, timezone.utc), "Hon är halv tre."),
    (_kl(12, 30, timezone.utc, 12), "Hon är halv två."),
])
def test_som_en_svensk_sager_det(nu, sagt):
    assert klockan.delar(nu, med_kommentar=False) == [sagt]


@pytest.mark.parametrize("h, rad", [
    (2, "Gå och lägg dig, för fan."), (7, "Kaffe först, sen allt annat."),
    (13, "Dagen rullar på."), (18, "Snart dags att käka."), (23, "Sängdags snart, va?"),
])
def test_bjorns_kommentar_efter_tiden_pa_dygnet(h, rad):
    assert klockan.delar(_kl(h, 0), med_kommentar=True)[1] == rad


def test_varannan_gang_en_kommentar():
    svar = [klockan.delar(_kl(18, 0)) for _ in range(4)]
    assert [len(d) for d in svar] in ([1, 2, 1, 2], [2, 1, 2, 1])


def test_varje_tid_har_ett_klipp_och_de_narmaste_renderas_forst():
    alla = klockan.alla_delar(_kl(17, 20))
    assert len(alla) == len(set(alla)) == 5 + 12 * 12
    for h in range(24):
        for m in range(60):
            assert set(klockan.delar(_kl(h, m), med_kommentar=True)) <= set(alla)
    assert alla[5:8] == ["Hon är tjugo över fem.", "Hon är fem i halv sex.", "Hon är halv sex."]
    # Every clip is a phrase: Gemini TTS gives no audio for a bare number.
    assert all(len(t.split()) >= 3 for t in alla)


FAST = datetime(2026, 10, 7, 14, 22, tzinfo=klockan.TZ)


async def _klocktur(port, service, said, klocka):
    async def stt(pcm, timeout):
        return await bana0.transkribera(pcm, "127.0.0.1", port, timeout)
    return await bana0.tur(
        b"\x00" * 3200, stt=stt, timeout_stt=1.0, timeout_comms=4.0,
        skicka_svar_till_modellen=lambda t: bana0.be_om_bekraftelse(service, t),
        skapa_svar=lambda: bana0.be_om_svar(service),
        efter_miss=lambda: said.append("miss"),
        klockan=klocka,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("fraga", FEM_SATT)
async def test_klockan_svarar_utan_comms_och_modell(comms, fraga):
    server, port, _ = await _wyoming(_transcript(fraga))
    service, said = FakeService(), []

    async def klocka(text):
        said.extend(klockan.delar(FAST, med_kommentar=False))

    async with server:
        assert await _klocktur(port, service, said, klocka) == "klockan"
    assert said == ["Hon är tjugo över två."]
    assert comms.seen == [] and service.events == []


@pytest.mark.asyncio
async def test_annan_fraga_gar_vidare_som_i_dag(comms):
    comms.svar = httpx.Response(204)
    server, port, _ = await _wyoming(_transcript("hur varmt är det ute"))
    service, said = FakeService(), []

    async def klocka(text):
        said.append("klocka")

    async with server:
        assert await _klocktur(port, service, said, klocka) == "modell"
    assert said == ["miss"]
    assert len(comms.seen) == 1 and service.typer() == ["response.create"]


@pytest.mark.asyncio
async def test_klocka_som_fallerar_ger_vanlig_tur(comms):
    comms.svar = httpx.Response(204)
    server, port, _ = await _wyoming(_transcript("vad är klockan"))
    service, said = FakeService(), []

    async def klocka(text):
        raise RuntimeError("no clip")

    async with server:
        assert await _klocktur(port, service, said, klocka) == "modell"
    assert said == ["miss"] and service.typer() == ["response.create"]


@pytest.mark.asyncio
@pytest.mark.parametrize("fel, pa_disk, per_dag, vantat_forvantat", [
    # one clip fails twice and is skipped; the rest go on, each render paced.
    ({"Kaffe först, sen allt annat.": 2}, set(), 60, [8.0, 60, 8.0, 8.0]),
    # three in a row fail twice (quota or engine out): wait for tomorrow, go on.
    ({"Gå och lägg dig, för fan.": 2, "Kaffe först, sen allt annat.": 2, "Dagen rullar på.": 2},
     set(), 60, [60, 8.0, 60, 8.0, 60, 8.0, "imorgon", 8.0]),
    # a clip already on disk costs no request and no wait.
    ({}, {"Gå och lägg dig, för fan.", "Kaffe först, sen allt annat."}, 60, [8.0]),
    # the daily share of Google's 100: then tomorrow.
    ({}, set(), 3, [8.0, 8.0, 8.0, "imorgon", 8.0]),
])
async def test_uppvarmningen_haller_googles_takt(monkeypatch, fel, pa_disk, per_dag, vantat_forvantat):
    """10 TTS requests/min and 100/day (429s on 2026-10-07): a render waits, the
    disk does not, no clip is cached in another voice, the quota is shared."""
    import app.main as main

    vantat, nu = [], [0.0]

    async def sov(s):
        vantat.append("imorgon" if s == 86400 else s)

    monkeypatch.setattr(main.asyncio, "sleep", sov)
    monkeypatch.setattr(main.time, "monotonic", lambda: nu[0])
    monkeypatch.setattr(main, "till_ny_dag", lambda: 86400)
    monkeypatch.setattr(main, "KLOCK_PER_DAG", per_dag)
    monkeypatch.setattr(main, "renderat_idag", lambda provider: 0)
    monkeypatch.setattr(klockan, "datetime", type("D", (), {"now": staticmethod(lambda tz=None: _kl(0, 0))}))

    class Agent:
        async def _ack_clip(self, provider, text, fallback=True):
            assert fallback is False
            if text in pa_disk:
                return b"pcm"
            nu[0] += 1.0  # a render takes a second
            if fel.get(text):
                fel[text] -= 1
                raise RuntimeError("no audio")
            return b"pcm"

    await main.Application._warm_klockan(Agent(), "gemini", takt_s=8.0)
    assert vantat[:len(vantat_forvantat)] == vantat_forvantat
    renderade = 5 + 144 - len(pa_disk)
    assert vantat.count(8.0) == renderade  # every clip is reached in the end


@pytest.mark.asyncio
async def test_klockan_varms_for_gemini_och_xai_aldrig_openai(monkeypatch):
    """OpenAI's key is Live-only: TTS answers 403 (owner 2026-10-07), so it is no clip source."""
    import app.main as main

    monkeypatch.setenv("KLOCKA_KLIPP", "1")

    klockor = []

    class Agent:
        gemini_api_key, openai_api_key, xai_api_key = "g", "o", "x"

        async def _ack_clip(self, provider, text, fallback=True):
            assert provider != "openai"
            return b"pcm"

        async def _warm_klockan(self, provider):
            klockor.append(provider)

    await main.Application._warm_early_acks(Agent())
    assert klockor == ["gemini", "xai"]


@pytest.mark.asyncio
async def test_en_openai_session_far_geminis_klipp():
    import app.main as main

    gjorda = []

    async def gemini_tts(text, key, voice, cache=True, ram=""):
        gjorda.append(("gemini", text))
        return b"g"

    class Agent:
        gemini_api_key, xai_api_key, gemini_voice = "g", "", None
        _ack_clips = {}

    orig = main.gemini_tts
    main.gemini_tts = gemini_tts
    try:
        assert await main.Application._ack_clip(Agent(), "openai", "Hon är sex.", fallback=False) == b"g"
    finally:
        main.gemini_tts = orig
    assert gjorda == [("gemini", "Hon är sex.")]


@pytest.mark.parametrize("nu, start", [
    (datetime(2026, 10, 8, 6, 40, tzinfo=timezone.utc), datetime(2026, 10, 7, 7, 0, tzinfo=timezone.utc)),
    (datetime(2026, 10, 8, 7, 1, tzinfo=timezone.utc), datetime(2026, 10, 8, 7, 0, tzinfo=timezone.utc)),
    (datetime(2026, 12, 8, 7, 59, tzinfo=timezone.utc), datetime(2026, 12, 7, 8, 0, tzinfo=timezone.utc)),  # winter: PST
])
def test_googles_kvotdygn_borjar_vid_midnatt_i_pacific(nu, start):
    import app.main as main

    assert main.kvotdygn_start(nu) == start


@pytest.mark.parametrize("nu, sekunder", [
    (datetime(2026, 10, 8, 6, 40, tzinfo=timezone.utc), 25 * 60),         # 07:05 UTC
    (datetime(2026, 10, 8, 7, 3, tzinfo=timezone.utc), 2 * 60),  # first minutes of the new day: wait for 07:05, not a day
    (datetime(2026, 10, 8, 14, 28, tzinfo=timezone.utc), (16 * 60 + 37) * 60),
])
def test_nasta_dag_ar_fem_minuter_in_i_nasta_kvotdygn(nu, sekunder):
    import app.main as main

    assert main.till_ny_dag(nu) == sekunder


def test_dagens_renderingar_raknas_fran_disken(tmp_path):
    """A restart on the same day keeps counting (G: 60 + 60 > Google's 100)."""
    import os
    import time as _time
    import app.main as main

    for i in range(3):
        (tmp_path / f"gemini_{i}.pcm").write_bytes(b"x")
    gammal = tmp_path / "gemini_igar.pcm"
    gammal.write_bytes(b"x")
    os.utime(gammal, (_time.time() - 2 * 86400,) * 2)
    (tmp_path / "xai_0.pcm").write_bytes(b"x")
    assert main.renderat_idag("gemini", str(tmp_path)) == 3


@pytest.mark.asyncio
async def test_omstart_samma_dag_fortsatter_rakna(monkeypatch):
    import app.main as main

    vantat = []

    async def sov(s):
        vantat.append("imorgon" if s == 86400 else s)

    tid = [0.0]
    monkeypatch.setattr(main.asyncio, "sleep", sov)
    monkeypatch.setattr(main.time, "monotonic", lambda: tid[0])
    monkeypatch.setattr(main, "till_ny_dag", lambda: 86400)
    monkeypatch.setattr(main, "renderat_idag", lambda provider: 59)

    class Agent:
        async def _ack_clip(self, provider, text, fallback=True):
            tid[0] += 1.0
            return b"pcm"

    await main.Application._warm_klockan(Agent(), "gemini", takt_s=8.0)
    assert vantat[:2] == [8.0, "imorgon"]  # 59 already today: one more, then tomorrow


@pytest.mark.asyncio
async def test_bana_0_loggar_vad_tal_till_text_horde(comms, caplog):
    """Live 2026-10-08: a clock question missed and the log did not say what was heard. Since US-1080 it says that
    something was heard (length + hash), never the words."""
    import logging
    caplog.set_level(logging.INFO)
    comms.svar = httpx.Response(204)
    server, port, _ = await _wyoming(_transcript("vad är klockan"))
    async with server:
        await _klocktur(port, FakeService(), [], lambda t: None)
    from app.loggtext import dolj
    assert any(f"bana0: heard {dolj('vad är klockan')}" in r.getMessage() for r in caplog.records)
    assert not any("vad är klockan" in r.getMessage() for r in caplog.records)


@pytest.mark.asyncio
@pytest.mark.parametrize("varianter", [bana0.OK_VARIANTER, bana0.OFFLINE_VARIANTER])
async def test_egna_repliker_fem_ganger_minst_tre_varianter_aldrig_samma_tva_i_rad(varianter):
    """US-032 AC-8."""
    sagt = []

    async def say(text):
        sagt.append(text)

    for _ in range(200):  # random: many rounds of five, all must hold
        sagt.clear()
        for _ in range(5):
            await bana0.saga(say, varianter)
        assert len(set(sagt)) >= 3 and all(a != b for a, b in zip(sagt, sagt[1:]))


@pytest.mark.asyncio
async def test_en_variant_som_saknas_ger_en_annan_aldrig_tystnad():
    sagt = []

    async def say(text):
        if text == bana0.OK_VARIANTER[1]:
            raise RuntimeError("no clip")
        sagt.append(text)

    for _ in range(50):
        assert await bana0.saga(say, bana0.OK_VARIANTER) != bana0.OK_VARIANTER[1]
    assert sagt and bana0.OK_VARIANTER[1] not in sagt

    async def ingen(text):
        raise RuntimeError("no clip")

    with pytest.raises(RuntimeError):
        await bana0.saga(ingen, bana0.OK_VARIANTER)


@pytest.mark.asyncio
async def test_klocksvaret_ur_klipp_ar_av_som_standard_och_inga_klipp_renderas(monkeypatch):
    """Henrik 2026-10-09: fast but static, not Björn. Off: no clip is warmed, and the
    turn gets no clock handler (a clock question goes to the model). KLOCKA_KLIPP=1 = on."""
    import app.main as main

    monkeypatch.delenv("KLOCKA_KLIPP", raising=False)
    assert klockan.klipp_paa() is False
    monkeypatch.setenv("KLOCKA_KLIPP", "1")
    assert klockan.klipp_paa() is True
    monkeypatch.delenv("KLOCKA_KLIPP")
    klockor = []

    class Agent:
        gemini_api_key, openai_api_key, xai_api_key = "g", "", "x"

        async def _ack_clip(self, provider, text, fallback=True):
            return b"pcm"

        async def _warm_klockan(self, provider):
            klockor.append(provider)

    await main.Application._warm_early_acks(Agent())
    assert klockor == []


def test_websocket_handler_ger_inget_klockhandtag_nar_flaggan_ar_av():
    import pathlib
    kalla = (pathlib.Path(__file__).parent.parent / "app" / "websocket_handler.py").read_text()
    assert "klockan=_klockan if klockan.klipp_paa() else None" in kalla


# --- LOCAL_TEXT_TO_MODEL (raawr US-032 experiment, off by default) ---------------

@pytest.mark.asyncio
async def test_miss_ger_modellen_den_lokalt_hordda_texten_bara_med_flaggan(comms, monkeypatch):
    from app.providers import GEMINI, bana0_miss

    anrop = []

    class Gemini:
        async def answer_turn_text(self, text):
            anrop.append(("text", text))

        async def answer_turn(self):
            anrop.append(("ljud", None))

    monkeypatch.delenv("LOCAL_TEXT_TO_MODEL", raising=False)
    await bana0_miss(GEMINI, Gemini(), "Kan du tända kontoret kanske?")
    monkeypatch.setenv("LOCAL_TEXT_TO_MODEL", "1")
    await bana0_miss(GEMINI, Gemini(), "Kan du tända kontoret kanske?")
    await bana0_miss(GEMINI, Gemini(), "")  # no words: the audio, as before
    assert anrop == [("ljud", None), ("text", "Kan du tända kontoret kanske?"), ("ljud", None)]


@pytest.mark.asyncio
async def test_tur_skickar_texten_till_skapa_svar_med_text_nar_den_finns(comms):
    comms.svar = httpx.Response(204)
    server, port, _ = await _wyoming(_transcript("kan du tända kontoret kanske"))
    service, said = FakeService(), []
    fick = []

    async def stt(pcm, timeout):
        return await bana0.transkribera(pcm, "127.0.0.1", port, timeout)

    async def med_text(t):
        fick.append(t)

    async with server:
        bana = await bana0.tur(
            b"\x00" * 3200, stt=stt, timeout_stt=1.0, timeout_comms=4.0,
            skicka_svar_till_modellen=lambda t: bana0.be_om_bekraftelse(service, t),
            skapa_svar=lambda: bana0.be_om_svar(service),
            efter_miss=lambda: said.append("miss"), skapa_svar_med_text=med_text)
    assert bana == "modell" and fick == ["kan du tända kontoret kanske"] and said == ["miss"]
    assert service.typer() == []  # the audio path (response.create) was not used


@pytest.mark.asyncio
async def test_answer_turn_text_varnar_nar_det_inte_finns_nagon_hallen_tur(caplog):
    import logging
    from types import SimpleNamespace

    from app.providers.gemini_live import ResilientGeminiLiveService

    caplog.set_level(logging.WARNING)
    await ResilientGeminiLiveService.answer_turn_text(SimpleNamespace(_held=None), "hej")
    assert any("no held turn" in r.getMessage() for r in caplog.records)


@pytest.mark.asyncio
@pytest.mark.parametrize("metod", ["answer_turn", "answer_turn_text"])
async def test_en_tur_till_en_sovande_motor_vacker_den_forst(metod):
    """Köket 16:51:16: följdfrågan kom efter att molnet sövts; texten skickades till ingen session."""
    from types import SimpleNamespace

    from app.providers.gemini_live import ResilientGeminiLiveService as S

    handelser = []

    async def vakna():
        handelser.append("vakna")
        ns.sover = False
        return True

    async def skicka(**kw):
        handelser.append("skicka")

    frame = SimpleNamespace(audio=b"\0\0", sample_rate=16000)
    ns = SimpleNamespace(sover=True, _held=[frame], vakna=vakna, _send_activity=skicka, arm_silence_ack=lambda: None,
                         _vaken_for_tur=None, _send_pcm=lambda f, a: skicka(), _end_activity=lambda: skicka())
    ns._vaken_for_tur = lambda: S._vaken_for_tur(ns)
    if metod == "answer_turn_text":
        await S.answer_turn_text(ns, "tänd kontoret")
    else:
        await S.answer_turn(ns)
    assert handelser[0] == "vakna" and "skicka" in handelser


@pytest.mark.asyncio
async def test_en_tur_som_inte_kan_vackas_varnar_och_skickar_inget(caplog):
    from types import SimpleNamespace

    from app.providers.gemini_live import ResilientGeminiLiveService as S

    skickat = []

    async def vakna():
        return False  # budget used, or the connect failed

    async def skicka(**kw):
        skickat.append(kw)

    ns = SimpleNamespace(sover=True, _held=[SimpleNamespace(audio=b"", sample_rate=16000)], vakna=vakna,
                         _send_activity=skicka, arm_silence_ack=lambda: None)
    ns._vaken_for_tur = lambda: S._vaken_for_tur(ns)
    with caplog.at_level("WARNING"):
        await S.answer_turn_text(ns, "tänd kontoret")
    assert skickat == [] and "would not wake" in caplog.text


def test_en_hallen_tur_overlever_inte_forsta_ljudet_eller_ett_verktyg():
    """Bara en tur som modellen varken börjat svara på eller agerat på får svaras om efter en omkoppling."""
    import time as _t
    from types import SimpleNamespace

    from pipecat.frames.frames import OutputAudioRawFrame

    from app.providers.gemini_live import ResilientGeminiLiveService as S

    ns = SimpleNamespace(_turn_rescue=([1, 2], _t.monotonic()), TURN_RESCUE_MAX_AGE_S=S.TURN_RESCUE_MAX_AGE_S)
    assert S.take_rescue(ns) == [1, 2] and ns._turn_rescue is None  # once
    ns._turn_rescue = ([1], _t.monotonic() - S.TURN_RESCUE_MAX_AGE_S - 1)
    assert S.take_rescue(ns) is None  # stale


@pytest.mark.asyncio
async def test_svarar_modellen_eller_agerar_den_rensas_den_hallna_turen():
    import time as _t
    from types import SimpleNamespace

    from pipecat.frames.frames import OutputAudioRawFrame

    from app.providers import gemini_live
    from app.providers.gemini_live import ResilientGeminiLiveService as S

    class Bas:
        async def push_frame(self, *a, **k):
            pass

    # first sound clears it
    ns = S.__new__(S)
    ns._turn_rescue, ns.ljud_s, ns._forsta_ljud, ns.tider = ([1], _t.monotonic()), 0.0, None, None
    frame = OutputAudioRawFrame(audio=b"\0\0" * 10, sample_rate=24000, num_channels=1)
    orig = gemini_live.GeminiLiveLLMService.push_frame
    gemini_live.GeminiLiveLLMService.push_frame = Bas.push_frame
    try:
        await ns.push_frame(frame)
    finally:
        gemini_live.GeminiLiveLLMService.push_frame = orig
    assert ns._turn_rescue is None

    # a drop clears it
    ns = SimpleNamespace(_turn_rescue=([1], _t.monotonic()), _activity_open=False, _held=None, _preroll=bytearray(),
                         cancel_silence_ack=lambda: None, _turns=None)
    await S.drop_turn(ns)
    assert ns._turn_rescue is None


@pytest.mark.asyncio
async def test_en_tur_som_overlevde_lanken_svaras_pa_av_nasta_anslutning():
    import time as _t
    from types import SimpleNamespace

    from app.websocket_handler import WebSocketHandler

    svarade = []

    async def answer_turn():
        svarade.append(list(h._held))

    h = SimpleNamespace(_session=object(), sover=False, _held=None, answer_turn=answer_turn)
    conn = SimpleNamespace(device_id="koket", openai_service=h, phase_emitter=SimpleNamespace(phase="idle"))
    hw = SimpleNamespace(_raddade={"koket": ([b"a", b"b"], _t.monotonic())}, RADDAD_TUR_MAX_ALDER_S=20.0)
    await WebSocketHandler._lamna_raddad_tur(hw, conn)
    assert svarade == [[b"a", b"b"]] and "koket" not in hw._raddade

    # someone has begun to talk again: the kept turn is dropped, not answered over them
    h._held, svarade[:] = None, []
    conn.phase_emitter.phase = "listening"
    hw._raddade["koket"] = ([b"x"], _t.monotonic())
    await WebSocketHandler._lamna_raddad_tur(hw, conn)
    assert svarade == []

    # too old: dropped
    conn.phase_emitter.phase = "idle"
    hw._raddade["koket"] = ([b"x"], _t.monotonic() - 21)
    await WebSocketHandler._lamna_raddad_tur(hw, conn)
    assert svarade == []


@pytest.mark.asyncio
async def test_nedmonteringen_sparar_den_obesvarade_turen_for_nasta_anslutning():
    import time as _t
    from types import SimpleNamespace

    from app.websocket_handler import WebSocketHandler

    tjanst = SimpleNamespace(sover=True, take_rescue=lambda: [b"a"])
    conn = SimpleNamespace(device_id="koket", openai_service=tjanst, task=None, ha_tools_task=None, recovery=None,
                           phase_emitter=None, maskin=None, pipeline=None, runner=None)
    hw = SimpleNamespace(_raddade={}, RADDAD_TUR_MAX_ALDER_S=20.0)
    hw._stada_raddade = lambda: WebSocketHandler._stada_raddade(hw)
    await WebSocketHandler._teardown(hw, conn)
    assert hw._raddade["koket"][0] == [b"a"]

    # nothing kept when the model had begun to answer (take_rescue gives None)
    tjanst2 = SimpleNamespace(sover=True, take_rescue=lambda: None)
    conn2 = SimpleNamespace(device_id="kontoret", openai_service=tjanst2, task=None, ha_tools_task=None, recovery=None,
                            phase_emitter=None, maskin=None, pipeline=None, runner=None)
    await WebSocketHandler._teardown(hw, conn2)
    assert "kontoret" not in hw._raddade


@pytest.mark.asyncio
async def test_ett_besvarat_svar_utan_ljud_lamnar_ingen_tur_att_spela_om():
    """B på #41: ett svar som blir text utan ljud slutar i turn_complete; ett tapp efter det ska inte spela upp turen."""
    import time as _t
    from types import SimpleNamespace

    from app.providers import gemini_live
    from app.providers.gemini_live import ResilientGeminiLiveService as S

    ns = S.__new__(S)
    ns._answer_after_tool = False
    ns._turn_rescue, ns._reply_awaited_at, ns.turer_klara = ([1], _t.monotonic()), 5.0, 0
    ns._on_turn_complete = None

    async def super_tc(self, message):
        pass

    orig = gemini_live.GeminiLiveLLMService._handle_msg_turn_complete
    gemini_live.GeminiLiveLLMService._handle_msg_turn_complete = super_tc
    try:
        await ns._handle_msg_turn_complete(SimpleNamespace())
    finally:
        gemini_live.GeminiLiveLLMService._handle_msg_turn_complete = orig
    assert ns._turn_rescue is None and ns.turer_klara == 1

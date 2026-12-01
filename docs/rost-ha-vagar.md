# Röstens vägar till huset (raawr US-526, AC-1)

Facit för `ROST_HA_VAG`. Inventerat 2026-11-29 i `openai_realtime_voice_agent/app/` på `main` (a75d74e). Provet `tests/test_us526_ha_vag.py` läser tabellen och fäller när en väg i koden saknar rad, när en rad klassar en väg som läsning fast koden skriver (klassen härleds ur HTTP-metoden i koden, inte ur den här kolumnen) och när en rad pekar på en fil utan väg.

Alla vägar går via Comms med Comms nyckel (`app/ha_api.py`, US-011). Add-onet har ingen HA-nyckel. Det som skiljer är vilken dörr i Comms vägen tar:

- **Proxyn** `POST <HA_API_URL>/mcp`: HA:s egna MCP-verktyg som Comms släpper igenom (`kontoret.ts` `provaKontoret`, namnlistan `COMMS_KONTORET_MCP_VERKTYG`). Dömer med en annan form än Comms egen dörr. Stängs i `dorr`.
- **Smala `/api/*`-former** i `provaKontoret`: en fast lista av exakta former (se `Backend/Comms/src/kontoret.ts`, huvudkommentaren). Regelboken prövar skrivande former per kanal och roll.
- **Comms egen dörr** `<rummets comms>/mcp` (`CommsDoorMCPService`): Comms eget register, domen per kanal och roll (US-205/US-521), styrning via `haGenomkoppling` (US-525).
- **Comms egna slutpunkter** (`/fraga`, `/hort`, `/svar`, `/bjorn`, `/skills`): går inte till HA.

Kolumnen Klass är `las` eller `skriv` enligt koden; en rad som börjar på `skriv` kan i praktiken bara läsa, och det står då i Not.

| Fil | Väg | Dörr | Klass | Ersättare och not |
|---|---|---|---|---|
| app/main.py | `HomeAssistantMCPService` (HA:s verktyg via proxyn) och `CommsDoorMCPService` (Comms dörr) | proxyn och dörren | skriv | `bada`: båda. `dorr`: bara dörren, `HomeAssistantMCPService` byggs aldrig (`ha_vag.TomHaKlient` står där HA:s klient stod). Styrning går då via dörrens `styr` och genomkopplingen. Utan dörr (`COMMS_MCP_DORR` av) faller `dorr` tillbaka till `bada` med fel i loggen |
| app/mcp_service.py | klasserna `HomeAssistantMCPService` (proxyn, `ha_api.url("/mcp")`) och `CommsDoorMCPService` | proxyn och dörren | skriv | Samma som main.py: proxyklassen används inte i `dorr`; dörrklassen står kvar oförändrad |
| app/idag.py | `call_ha_tool`: JSON-RPC `tools/call` mot proxyn (`script__vaderprognos`, `script__kalender_sok`) | proxyn | skriv | Bara läsning i praktiken (väder och kalender till Idag-blocket), men metoden är POST. `dorr`: `call_ha_tool` kastar `ProxyAv` före nätet, Idag-blocket tappar väder- och kalenderraden och modellen tar dörrens `vader` och `kalender_las`. ÖPPEN: Comms dörr har ingen prognos för flera dagar, se rapporten |
| app/bana0.py | `POST /api/conversation/process` (bana 0, bara `{"text": ...}`), och `GET` av basadressen för hälsokoll | smal form | skriv | Rösten styr via HA:s eget samtalsagent före modellen (US-016). Berörs inte här: US-962 (bana 0 genom genomkopplingen, raawr PR #2236) äger den. Kvarvarande direkt skrivväg, se avsnittet nedan |
| app/timers.py | `POST /api/services/switch/turn_on/turn_off` på timerringningens brytare | smal form | skriv | Skriver, men bara till röstens egen ringningsbrytare (`COMMS_KONTORET_BRYTARE`), inget i huset. Kvar i `dorr` utan ersättare: kvarvarande direkt skrivväg, se avsnittet nedan |
| app/enrollment.py | `POST /api/services/switch/turn_on/turn_off` på röst-ID-ringningens brytare | smal form | skriv | Samma som timers. Kvarvarande direkt skrivväg, se avsnittet nedan |
| app/ha_sensors.py | `POST /api/states/sensor/binary_sensor.voicepe_*` | smal form | skriv | Skriver, men bara add-onets egna sensorer (`voicepe_*`); inget i huset styrs. Kvarvarande direkt skrivväg, se avsnittet nedan |
| app/play_media_tool.py | `GET /api/states`, `GET /api/config/config_entries/entry`, `POST /api/services/music_assistant/search/play_media` | smal form | skriv | Röstens musikverktyg `play_media`, bara `media_player.*`. Ersättare finns i dörren (`media_spela`, `media_styr`, `media_las`), men bytet ingår inte i steg 1 till 2. Kvarvarande direkt skrivväg som styr musik i huset, se avsnittet nedan |
| app/search_home_tool.py | `GET /api/states` (hela husets tillstånd, bara läsning) | smal form | las | `search_home` finns kvar. Läser bara (härlett ur koden); godkänd som den är (beslut 1) |
| app/sent_svar.py | `POST <comms>/svar` (sena svar som Core skrivit) | Comms eget | skriv | Går inte till HA. Metoden är POST men Comms tar bara `result_id` och svarar med text |
| app/hord.py | `POST <comms>/hort` och `/levererat` (vad ägaren sa, vad rösten svarade) | Comms eget | skriv | Går inte till HA. Journal till Core |
| app/core_strom.py | `POST <comms>/fraga` som ström (`fraga_core`) | Comms eget | skriv | Går inte till HA. Kunskapsvägen under `EN_HJARNA` |
| app/bjorn_karna.py | `GET <comms>/bjorn` (Björns själ och rösttillägg) | Comms eget | las | Går inte till HA |
| app/skills.py | `GET <comms>/skills` (skillkatalogen) | Comms eget | las | Går inte till HA. `dorr` kräver `ROST_SKILLS=b` eller `c` |
| app/openclaw_tool.py | `POST <OPENCLAW_URL>` (`ask_openclaw` och `recall`) mot en extern agent | extern agent, inte Comms | skriv | Av som standard (`OPENCLAW_URL` tom). Går inte via Comms och add-onet har ingen HA-nyckel, men vad agenten når i huset kan inte bedömas från det här repot. Påverkas inte av `dorr`. Kvarvarande väg utanför Comms, se avsnittet nedan |

## Röstens egna verktyg (rör aldrig huset)

`request_follow_up`, `mark_false_wake`, `voice_enrollment`, `set_timer`, `cancel_timer`, `list_timers`, `klockan_nu`, `fraga_core` (`EGNA` i `app/skills.py`). De står kvar i båda lägena.

## Vad `dorr` ändrar

- `dorr` kräver `COMMS_MCP_DORR=1` och `ROST_SKILLS=b` eller `c` (som i drift sedan US-098); saknas något faller add-onet tillbaka på `bada` med ett fel i loggen. Modellen ser samma verktyg som i dag med `ROST_SKILLS=c`: `las_skill`, `anvand_verktyg`, `hus_lage`, `hus_oversikt`, `styr` plus de egna. HA:s egna verktyg (`HassTurnOn` med flera) döljs redan i `bada` av `skills.behall`; skillnaden är att deras hanterare inte längre registreras och att proxyvägen inte nås.
- Idag-blocket tappar väder och kalender tills dörren har ett läsverktyg för prognosen (öppen punkt).
- Allt annat i tabellen är oförändrat.

## Kvarvarande direkta skrivvägar i `dorr`

`dorr` stänger HA:s MCP-proxy. Fyra smala skrivvägar mot Comms `/api/*` finns kvar oförändrade: `app/timers.py`, `app/enrollment.py` (röstens egen ringningsbrytare), `app/ha_sensors.py` (add-onets egna sensorer) och `app/play_media_tool.py` (musik i huset), samt bana 0 (`app/bana0.py`, US-962). Dessutom `ask_openclaw` (`app/openclaw_tool.py`), som går till en extern agent och inte via Comms alls (av som standard). De går genom Comms allowlist i `provaKontoret` med regelboken per kanal och roll, men inte genom dörrens verktyg eller `haGenomkoppling`. Storyns Scope punkt 2 ("allt rösten gör med huset går genom dörren och genomkopplingen") är därför inte uppfyllt för dem. MB-beslut 2026-12-01: godtas oförändrade i S6, kända gränser och underlag för S8.

## Så styrs omkopplaren i drift

I drift kör rösten som systemd-tjänsten `raawr-rostagent` på core (`EnvironmentFile=/etc/raawr-rostagent.env`, `python -m app.main`), inte som Home Assistant-tillägg. `config.yaml` och `run.sh` gäller bara tillägget. På core avgör därför miljön: finns ingen rad `ROST_HA_VAG` i `/etc/raawr-rostagent.env` gäller kodens standard (`ha_vag.STANDARD`, `bada`). Att byta till `dorr`, och tillbaka, är en rad i den filen plus omstart av tjänsten (görs av Rolle på MB:s begäran). Läses vid start, inte per session.

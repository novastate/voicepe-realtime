"""Scans the add-on's source for every road to Home Assistant or comms (raawr US-526 AC-1).

Used by tests/test_us526_ha_vag.py. The read/write class of a road is worked out from the code (an HTTP method that
changes things in the same file), never taken from the table in docs/rost-ha-vagar.md.
"""
import ast
import pathlib
import re
from typing import Dict, List, Set

SKRIV_METODER = {"post", "put", "delete", "patch"}
# A road is any way to build a request to comms/HA: the helper's url/base/headers (as `ha_api.url(` or imported by name),
# the raw settings (HA_API_URL, COMMS_NYCKEL, the key header) and the outside-agent address (OPENCLAW_URL).
ROAD_RE = re.compile(r"ha_api\.(url|base|headers)\b|from\s+app\.ha_api\s+import|from\s+\.ha_api\s+import|HA_API_URL|COMMS_NYCKEL|X-Raawr-Nyckel|OPENCLAW_URL")
TJANST_RE = re.compile(r"\b(HomeAssistantMCPService|CommsDoorMCPService)\b")


def skriv_metoder(kalla: str) -> Set[str]:
    """HTTP methods that change something, called in this source: `.post(` and so on, `.stream("POST", ...)`,
    `.request("DELETE", ...)`."""
    ut: Set[str] = set()
    for nod in ast.walk(ast.parse(kalla)):
        if not isinstance(nod, ast.Call) or not isinstance(nod.func, ast.Attribute):
            continue
        if nod.func.attr in SKRIV_METODER:
            ut.add(nod.func.attr.upper())
        if nod.func.attr in ("stream", "request") and nod.args and isinstance(nod.args[0], ast.Constant) \
                and str(nod.args[0].value).lower() in SKRIV_METODER:
            ut.add(str(nod.args[0].value).upper())
    return ut


def hitta(filer: Dict[str, str]) -> Dict[str, dict]:
    """{path: {"klass": "las"|"skriv", "metoder": [...], "tjanst": bool}} for each file with a road."""
    ut: Dict[str, dict] = {}
    for fil, kalla in sorted(filer.items()):
        if fil.endswith("app/ha_api.py") or fil.endswith("app/ha_vag.py"):
            continue
        kodrader = [r for r in kalla.splitlines() if not r.lstrip().startswith("#")]
        kod = "\n".join(kodrader)
        har_vag = bool(ROAD_RE.search(kod))
        tjanst = bool(TJANST_RE.search(kod))
        if not (har_vag or tjanst):
            continue
        metoder = skriv_metoder(kalla) if har_vag else set()
        ut[fil] = {"klass": "skriv" if (metoder or tjanst) else "las", "metoder": sorted(metoder), "tjanst": tjanst}
    return ut


def las_tabell(text: str) -> Dict[str, str]:
    """{path: class} from the `| app/x.py | ... | las|skriv ... |` rows of docs/rost-ha-vagar.md."""
    rader: Dict[str, str] = {}
    for rad in text.splitlines():
        celler = [c.strip() for c in rad.strip().strip("|").split("|")]
        if len(celler) >= 5 and re.fullmatch(r"app/[a-z0-9_/]+\.py", celler[0]):
            klass = celler[3].split()[0].lower() if celler[3] else ""
            rader[celler[0]] = klass
    return rader


def kontrollera(filer: Dict[str, str], tabell_text: str) -> List[str]:
    """Problems: a road without a row, a row whose class is not the one the code gives, a row for a file with no road."""
    funna = hitta(filer)
    tabell = las_tabell(tabell_text)
    fel: List[str] = []
    for fil, v in funna.items():
        if fil not in tabell:
            fel.append(f"{fil}: en väg till HA/comms utan rad i tabellen")
        elif tabell[fil] != v["klass"]:
            fel.append(f"{fil}: tabellen säger {tabell[fil]!r} men koden ger {v['klass']!r} ({v['metoder'] or 'tjänst'})")
    for fil in tabell:
        if fil not in funna:
            fel.append(f"{fil}: raden finns men koden har ingen väg där längre")
    return fel


def kallfiler(rot: pathlib.Path) -> Dict[str, str]:
    return {str(p.relative_to(rot)): p.read_text() for p in sorted((rot / "app").rglob("*.py"))}

"""Which road the speaker takes to the house: ROST_HA_VAG (raawr US-526).

`bada` (the default, today's behaviour): HA's own MCP tools through comms' proxy (`<HA_API_URL>/mcp`) next to
comms' own MCP door.
`dorr`: only comms' own door. `HomeAssistantMCPService` is never built, no HA-MCP tool is listed or registered,
and nothing is sent to the proxy road. Every house action then goes through the door's tools, which comms judges
against the rule book per channel and role (US-205/US-521) and, for control, through `haGenomkoppling` (US-525).

The standard stays `bada` until Henrik has said yes after the live test in the office (US-526 AC-8); changing it is
a separate commit that refers to that yes. Back out: set `rost_ha_vag` to `bada` and restart, no new version.
"""
import logging
import os

logger = logging.getLogger(__name__)

STANDARD = "bada"
VAGAR = ("bada", "dorr")


def vag() -> str:
    """'bada' or 'dorr'. Read at call time, so a test can set it per test. An unknown value is `bada`, said once."""
    v = os.environ.get("ROST_HA_VAG", "").strip().lower()
    if not v:
        return STANDARD
    if v not in VAGAR:
        logger.warning(f"⚠️ ROST_HA_VAG={v!r} is not one of {VAGAR}: using {STANDARD!r}")
        return STANDARD
    return v


def dorr() -> bool:
    return vag() == "dorr"


class TomHaKlient:
    """Stands where HA's MCP client stood in `dorr`: lists no tools and registers none. The session code that asks
    HA for tools (`_fetch_ha_tools_schema`) then gets an empty list and adds only what comms' door lists."""

    las: dict = {}

    async def get_tools_schema(self):
        from pipecat.adapters.schemas.tools_schema import ToolsSchema
        return ToolsSchema(standard_tools=[])

    async def register_tools_schema(self, schema, service):
        return None


class ProxyAv(RuntimeError):
    """A caller tried the HA-MCP proxy road while ROST_HA_VAG=dorr."""

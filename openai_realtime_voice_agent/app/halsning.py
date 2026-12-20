"""US-1124: the wake word counts as "hej Barbro". Right after the wake the engine greets back, without waiting for speech.

Text only (no I/O): the greeting by time of day, and the instruction handed to Live. Spoken text is fixed here so the
model does not improvise a tool call or a long answer. Swedish time (the server runs UTC)."""
from datetime import datetime
from typing import Optional
from zoneinfo import ZoneInfo

TZ = ZoneInfo("Europe/Stockholm")


def halsningstext(namn: str = "Henrik", nu: Optional[datetime] = None) -> str:
    """Short greeting plus one question, varied by the hour. No name = no name (nobody is assumed)."""
    nu = nu.astimezone(TZ) if nu is not None and nu.tzinfo else (nu or datetime.now(TZ))
    h = nu.hour
    n = f" {namn}" if namn else ""
    if h < 5:
        return f"Hej{n}! Är du uppe så sent? Vad kan jag hjälpa dig med?"
    if h < 10:
        return f"God morgon{n}! Vad kan jag hjälpa dig med?"
    if h < 17:
        return f"Hej{n}! Vad kan jag hjälpa dig med?"
    if h < 22:
        return f"Hej{n}! Vad kan jag hjälpa dig med i kväll?"
    return f"Hej{n}! Vad kan jag hjälpa dig med så här sent?"


def halsningsinstruktion(text: str) -> str:
    """The developer message Live gets. The wake word was 'Hej Barbro': greeting back is the answer to it."""
    return ("Användaren har just sagt väckningsordet 'Hej Barbro' och har inte sagt något mer ännu. Hälsa tillbaka nu, "
            f"på svenska, med exakt den här korta hälsningen och inget mer: \"{text}\" "
            "Använd inga verktyg och delegera ingenting. Avbryter användaren, sluta tala och lyssna.")

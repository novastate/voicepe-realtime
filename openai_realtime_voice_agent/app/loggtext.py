"""Heard text never goes into the log as it was said (US-1080): only its length and a short hash, so two lines about the same turn can still be matched."""
import hashlib


def dolj(text) -> str:
    if not text:
        return "<empty>"
    s = str(text)
    return f"<{len(s)} chars #{hashlib.sha256(s.encode('utf-8')).hexdigest()[:8]}>"

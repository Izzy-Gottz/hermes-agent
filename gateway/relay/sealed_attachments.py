"""Attachments a Memoe connector carries inside a sealed inbound's words.

A Memoe connector seals the words of every inbound to the receiving device
(``inbound_seal``) and writes the row before it chooses a runtime, so a held
message is redelivered from the row alone -- which holds the seal and nothing
else. A ``media_urls`` field beside the seal would be lost on every
redelivery, and a message that waited for a sleeping Mac is exactly the one
with a photo in it. So the connector appends one line per attachment to the
words it seals, and this module takes them back off after the seal is opened:

    [attachment: photo — memoe-media {"url": "/relay/media/<ref>", "mime": "image/jpeg", "name": "photo.jpg"}]

Only lines at the very END of the text are read, each must parse, and the URL
must be a PATH under ``/relay/media/``: it is joined to this gateway's own
connector origin (the one it dialled), never taken as a host, so a Mac and a
cloud machine that reach the connector by different names both resolve it,
and ``RelayMediaClient.is_relay_media_url`` checks the result again before
any bearer is presented. The connector escapes the
marker in a person's own words, so typing one is not a way to make one.
A gateway that predates this module shows the line as text: a stated photo,
never a silent one.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass

MARKER = "memoe-media"
_LINE = re.compile(r"^\[attachment: (?P<kind>[a-z_]{1,16}) — " + MARKER + r" (?P<body>\{.*\})\]$")
#: The message types a Memoe connector names, by the attachment kind.
KINDS = {"photo": "photo", "voice": "voice", "audio": "audio", "video": "video",
         "document": "document", "sticker": "sticker"}
MAX_ATTACHMENTS = 10


@dataclass(frozen=True)
class Attachment:
    kind: str
    url: str
    mime: str
    name: str


PATH_PREFIX = "/relay/media/"
_REF = re.compile(r"^/relay/media/[A-Za-z0-9_-]{16,2048}$")


def split(text: str, base: str = "") -> tuple[str, list[Attachment]]:
    """``(words, attachments)``: the trailing attachment lines removed and
    parsed, each URL joined to ``base`` (the connector origin this gateway
    dialled). A text with none -- or with no ``base`` to resolve them
    against -- comes back unchanged with ``[]``."""
    base = (base or "").rstrip("/")
    if not base:
        return text, []
    if not text or MARKER not in text:
        return text, []
    lines = text.split("\n")
    found: list[Attachment] = []
    while lines and len(found) < MAX_ATTACHMENTS:
        m = _LINE.match(lines[-1].strip())
        if not m:
            break
        try:
            body = json.loads(m.group("body"))
        except ValueError:
            break
        url = body.get("url") if isinstance(body, dict) else None
        if not isinstance(url, str) or not _REF.match(url):
            break
        url = base + url
        kind = m.group("kind") if m.group("kind") in KINDS else "document"
        mime = body.get("mime") if isinstance(body.get("mime"), str) else ""
        name = body.get("name") if isinstance(body.get("name"), str) else ""
        found.append(Attachment(kind=kind, url=url, mime=mime[:100], name=name[:200]))
        lines.pop()
    found.reverse()
    return "\n".join(lines).rstrip(), found


def message_type(attachments: list[Attachment]) -> str | None:
    """The message-level type for these attachments: the first one's kind."""
    return KINDS.get(attachments[0].kind) if attachments else None

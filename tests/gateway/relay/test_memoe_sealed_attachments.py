"""Memoe: attachments carried inside sealed inbound words, and the media
client's raw bearer (2026-12-22: Telegram photos and voice notes never
reached Moe)."""

import json

from gateway.platforms.event import MessageType
from gateway.relay import sealed_attachments
from gateway.relay.media import RelayMediaClient
from gateway.relay import ws_transport
from gateway.relay.ws_transport import _event_from_wire

BASE = "https://edge.example"
A = "/relay/media/" + "a" * 20
B = "/relay/media/" + "b" * 20
V = "/relay/media/" + "v" * 20


def _base(monkeypatch):
    monkeypatch.setattr(ws_transport, "_connector_media_base", lambda: BASE)


def line(kind, url, mime="image/jpeg", name="photo.jpg"):
    return "[attachment: %s — memoe-media %s]" % (kind, json.dumps({"url": url, "mime": mime, "name": name}))


def test_trailing_lines_become_attachments_and_leave_the_words():
    text = "look at these\n" + line("photo", A) + "\n" + line(
        "document", B, "application/pdf", "bill.pdf")
    words, att = sealed_attachments.split(text, BASE)
    assert words == "look at these"
    assert [(a.kind, a.url, a.mime, a.name) for a in att] == [
        ("photo", BASE + A, "image/jpeg", "photo.jpg"),
        ("document", BASE + B, "application/pdf", "bill.pdf")]


def test_only_the_end_is_read_and_a_bad_line_stops_it():
    mid = line("photo", A) + "\nand then words"
    assert sealed_attachments.split(mid, BASE) == (mid, [])
    bad = "hi\n[attachment: photo — memoe-media {not json}]"
    assert sealed_attachments.split(bad, BASE) == (bad, [])
    assert sealed_attachments.split("plain words", BASE) == ("plain words", [])


def test_a_host_in_the_line_is_never_taken():
    """The path is joined to the origin this gateway dialled; a line naming a
    host of its own is not an attachment (it would get the bearer)."""
    for url in ("https://evil.example/relay/media/" + "a" * 20, "//evil.example" + A,
                "/relay/media/../../v1/x", "/elsewhere/" + "a" * 20):
        text = line("photo", url)
        assert sealed_attachments.split(text, BASE) == (text, [])
    assert sealed_attachments.split(line("photo", A), "") == (line("photo", A), [])


def test_a_photo_only_message_is_a_photo_event_with_the_url(monkeypatch):
    _base(monkeypatch)
    raw = {"text": line("photo", A), "message_type": "text",
           "message_id": "9", "source": {"platform": "telegram", "chat_id": "1"}}
    ev = _event_from_wire(raw)
    assert ev.text == ""
    assert ev.message_type == MessageType.PHOTO
    assert ev.media_urls == [BASE + A]
    assert ev.media_types == ["image/jpeg"]
    assert ev.media_filenames == ["photo.jpg"]


def test_a_voice_note_is_a_voice_event(monkeypatch):
    _base(monkeypatch)
    raw = {"text": line("voice", V, "audio/ogg", "voice.ogg"),
           "message_id": "9", "source": {"platform": "telegram", "chat_id": "1"}}
    ev = _event_from_wire(raw)
    assert ev.message_type == MessageType.VOICE
    assert ev.media_types == ["audio/ogg"]


def test_raw_mode_presents_the_secret_without_a_gateway_id():
    c = RelayMediaClient(BASE, None, "c2VjcmV0", auth_mode="raw")
    assert c.enabled
    assert c._bearer() == "c2VjcmV0"
    token = RelayMediaClient(BASE, None, "c2VjcmV0")
    assert not token.enabled          # token mode still needs an id
    cleartext = RelayMediaClient("http://edge.example", None, "c2VjcmV0", auth_mode="raw")
    try:
        cleartext._bearer()
    except RuntimeError:
        pass
    else:
        raise AssertionError("a raw bearer went over cleartext")

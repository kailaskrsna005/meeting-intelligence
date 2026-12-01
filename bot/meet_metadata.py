"""Minimal reader for Meet's observed participant/stream protobuf messages.

Wire field numbers are interoperability observations documented in Attendee's
google_meet_chromedriver_payload.js (2026-09-26). This is an independent,
bounded parser; it deliberately ignores chat, profile photos and unknown fields.
Meet's internal protocol can change. Unknown data must never invent a name.
"""
import base64
import zlib

MAX_METADATA_BYTES = 4 * 1024 * 1024


def collection_payload(raw):
    """Accept bounded compressed or plain protobuf; reject unrecognized envelopes."""
    candidates = []
    for mode in (47, -15):  # zlib/gzip auto-detection, then raw DEFLATE
        try:
            decoder = zlib.decompressobj(mode)
            decoded = decoder.decompress(raw, MAX_METADATA_BYTES + 1)
            if len(decoded) <= MAX_METADATA_BYTES and decoder.eof and not decoder.unconsumed_tail and not decoder.unused_data:
                candidates.append(decoded)
        except zlib.error:
            pass
    candidates.append(raw)
    for candidate in candidates:
        try:
            if not isinstance(fields(candidate).get(1, [None])[0], bytes):
                continue
            body = nested(candidate, 1, 2)
            if body:
                fields(body)
                return candidate
        except (ValueError, TypeError):
            continue
    raise ValueError('Unsupported collection encoding or invalid protobuf envelope')


def fields(data):
    result, pos = {}, 0

    def varint():
        nonlocal pos
        number = 0
        for shift in range(0, 70, 7):
            if pos >= len(data):
                raise ValueError('truncated protobuf')
            byte = data[pos]
            pos += 1
            number |= (byte & 127) << shift
            if byte < 128:
                return number
        raise ValueError('oversized protobuf integer')

    while pos < len(data):
        tag = varint()
        field, kind = tag >> 3, tag & 7
        if field == 0:
            raise ValueError('invalid protobuf field')
        if kind == 0:
            value = varint()
        elif kind in (1, 2, 5):
            size = varint() if kind == 2 else (8 if kind == 1 else 4)
            if pos + size > len(data):
                raise ValueError('truncated protobuf field')
            value = data[pos:pos + size]
            pos += size
        else:
            raise ValueError('unsupported protobuf wire type')
        result.setdefault(field, []).append(value)
    return result


def nested(data, *path):
    for key in path:
        values = fields(data).get(key, [])
        if not values or not isinstance(values[0], bytes):
            return b''
        data = values[0]
    return data


def text(message, key):
    value = message.get(key, [b''])[0]
    return value.decode('utf-8', errors='strict') if isinstance(value, bytes) else ''


class MeetMetadata:
    def __init__(self):
        self.users, self.outputs = {}, {}

    def consume(self, kind, encoded):
        if len(encoded) > (MAX_METADATA_BYTES + 2) // 3 * 4:
            raise ValueError('metadata message too large')
        raw = base64.b64decode(encoded, validate=True)
        if len(raw) > 4 * 1024 * 1024:
            raise ValueError('metadata message too large')
        if kind == 'collections':
            raw = collection_payload(raw)
            body = nested(raw, 1, 2)
            users = nested(body, 13, 1)
            for item in fields(nested(body, 3)).get(2, []):
                f = fields(item)
                stream_id, device_id = text(f, 4), text(f, 6)
                if stream_id and device_id:
                    self.outputs[stream_id] = {'participant_id': device_id,
                                              'kind': f.get(2, [0])[0]}
        elif kind == 'roster':
            users = nested(raw, 2, 2)
        else:
            return
        for item in fields(users).get(2, []):
            f = fields(item)
            pid = text(f, 1)
            if pid:
                previous = self.users.get(pid, {})
                self.users[pid] = {
                    **previous, 'participant_id': pid,
                    'name': text(f, 2) or text(f, 29) or previous.get('name'),
                    'parent_id': text(f, 21) or previous.get('parent_id'),
                    'is_self': bool(text(f, 7)) or previous.get('is_self', False),
                    'status': f.get(4, [previous.get('status')])[0],
                }

    def resolve(self, stream_id):
        output = self.outputs.get(str(stream_id))
        if not output:
            return None
        user = self.users.get(output['participant_id'])
        if not user or not user.get('name'):
            return None
        # Screen-share audio is media playback, not the presenter's own voice.
        if user.get('parent_id') or user.get('is_self'):
            return None
        return user

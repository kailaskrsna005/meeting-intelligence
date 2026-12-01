"""Conservative, utterance-scoped name evidence from Meet captions.

Wire fields are independently decoded from interoperability observations in
Attendee's google_meet_chromedriver_payload.js, checked 2026-09-27. This is not
a supported Google API and requires real-call verification when the UI changes.
"""
import base64
import re
from difflib import SequenceMatcher
try:
    from .meet_metadata import fields, nested, text
except ImportError:
    from meet_metadata import fields, nested, text


def decode_caption(kind, encoded):
    if len(encoded) > 1024 * 1024:
        raise ValueError('Caption packet too large')
    raw = base64.b64decode(encoded, validate=True)
    event = fields(nested(raw, 1))
    if kind == 'captions':
        result = {'participant_id': text(event, 1), 'caption_id': event.get(2, [None])[0],
                  'version': event.get(3, [0])[0], 'text': text(event, 6)}
    elif kind == 'captions_v2':
        body = fields(nested(raw, 1, 3))
        result = {'participant_id': text(body, 6), 'caption_id': event.get(1, [None])[0],
                  'version': event.get(2, [0])[0], 'text': text(body, 3)}
    else:
        raise ValueError('Unknown caption format')
    if not result['participant_id'] or not isinstance(result['caption_id'], int) or not isinstance(result['version'], int):
        raise ValueError('Caption lacks identity or version')
    return result


def match_caption(utterance, captions, users, epoch):
    """Match only this utterance; never promote a match to a permanent track owner."""
    tokens = re.findall(r'\w+', utterance['text'].casefold())
    if len(set(tokens)) < 4:
        return None
    scores, candidates = {}, {}
    for caption in captions:
        pid = caption['participant_id']
        user = users.get(pid)
        if not user or not user.get('name') or user.get('is_self') or user.get('parent_id'):
            continue
        first = (caption['first_seen_ms'] - epoch) / 1000
        last = (caption['last_seen_ms'] - epoch) / 1000
        # Receipt time is delayed, not a precise speech timestamp. Limit the
        # search window and require strong text agreement rather than guessing.
        if first < 0 or utterance['end'] < first - 8 or utterance['start'] > last + 2:
            continue
        candidates.setdefault(pid, []).append(caption)
    # ASR often returns a continuous paragraph while captions arrive as several
    # completed sentences. Compare ordered windows of captions from ONE person,
    # requiring agreement with the whole utterance, not just a short substring.
    # Bounds avoid quadratic work on malformed or unusually long caption streams.
    if len(tokens) > 1000:
        return None
    for pid, nearby in candidates.items():
        nearby.sort(key=lambda c: (c['first_seen_ms'], c['last_seen_ms']))
        if len(nearby) > 64:
            continue
        for start in range(len(nearby)):
            reference, ids = [], []
            for caption in nearby[start:start + 12]:
                reference.extend(re.findall(r'\w+', caption['text'].casefold()))
                ids.append(caption['caption_id'])
                if len(reference) > 2 * len(tokens) + 20:
                    break
                score = SequenceMatcher(None, tokens, reference, autojunk=False).ratio()
                if score > scores.get(pid, (0, []))[0]:
                    scores[pid] = (score, list(ids))
    ranked = sorted(scores.items(), key=lambda item: item[1][0], reverse=True)
    if not ranked or ranked[0][1][0] < .85:
        return None
    if len(ranked) > 1 and ranked[0][1][0] - ranked[1][1][0] < .15:
        return None
    pid, (score, caption_ids) = ranked[0]
    return {'participant_id': pid, 'caption_id': caption_ids[0],
            'caption_ids': caption_ids, 'text_similarity': round(score, 3)}

"""Conservative session-topology inference, not biometric speaker recognition."""

def sole_remote_identity(manifest, events):
    audible = [t for t in manifest.get('tracks', []) if t.get('health') == 'nonzero_audio']
    if len(audible) != 1 or audible[0].get('capture_source') != 'meet_playback':
        return None
    snapshots = [e for e in events if e.get('event') == 'metadata' and e.get('users')]
    epoch = manifest.get('started_at_ms', 0)
    if not any(e.get('timestamp_ms', epoch + 1) <= epoch for e in snapshots):
        return None
    users = dict((p['participant_id'], p) for p in manifest.get('participants', []))
    for event in snapshots:
        users.update(event['users'])
    if not any(p.get('is_self') is True for p in users.values()):
        return None
    # Include departed and unnamed devices: final roster alone is insufficient.
    remote = [p for p in users.values() if p.get('is_self') is not True]
    if len(remote) != 1 or not remote[0].get('name') or remote[0].get('parent_id'):
        return None
    pid = remote[0]['participant_id']
    decoder_ids = {s for t in manifest['tracks'] for s in t.get('stream_ids', [])}
    if any((e.get('identity_blocked') and any(s.get('source') not in decoder_ids for s in e.get('sources', []))) or e.get('conflict') or
           (e.get('participant_id') and e['participant_id'] not in (pid,))
           for e in events if e.get('event') in ('chunk', 'speaker_activity')):
        return None
    return {'participant_id': pid, 'track_id': audible[0]['track_id'],
            'identity_source': 'sole_remote_participant',
            'basis': 'One remote device across saved roster history and one audible Meet playback track; inferred account identity, not voice recognition.'}

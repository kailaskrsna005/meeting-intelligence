"""Bound analysis to the recording interval and retain manual-label provenance."""
import json
import wave
from pathlib import Path


def interval_coverage(chunks, duration):
    """Union received intervals; duplicate/overlapping events cannot inflate coverage."""
    total, cursor = 0.0, 0.0
    for chunk in sorted(chunks, key=lambda c: c['start']):
        start, end = max(0.0, chunk['start']), min(duration, chunk['end'])
        total += max(0.0, end - max(cursor, start))
        cursor = max(cursor, end)
    return 100 * total / duration if duration > 0 else 0.0


def crop_recording(source, destination, track_start_ms, epoch, finish):
    """Return actual clip offset in meeting seconds, or None if no audio overlaps."""
    with wave.open(str(source), 'rb') as reader:
        rate = reader.getframerate()
        start = max(0, round((epoch - track_start_ms) * rate / 1000))
        end = min(reader.getnframes(), round((finish - track_start_ms) * rate / 1000))
        if end <= start:
            return None
        reader.setpos(start)
        params = reader.getparams()
        Path(destination).parent.mkdir(parents=True, exist_ok=True)
        with wave.open(str(destination), 'wb') as writer:
            writer.setparams(params)
            remaining = end - start
            while remaining:
                count = min(65536, remaining)
                pcm = reader.readframes(count)
                if not pcm:
                    raise ValueError('Recording ended before its WAV header duration')
                writer.writeframesraw(pcm)
                remaining -= len(pcm) // (params.nchannels * params.sampwidth)
    return (track_start_ms - epoch) / 1000 + start / rate


def load_speaker_verification(path, folder, manifest):
    """Explicit opt-in only; reject labels from another capture or outside its time."""
    if path is None:
        return {}, None
    evidence = json.loads(Path(path).read_text(encoding='utf-8'))
    if evidence['capture_id'] != Path(folder).name:
        raise ValueError('Speaker verification belongs to a different capture')
    start, end = evidence['started_at_ms'], evidence['ended_at_ms']
    if not manifest['started_at_ms'] <= start < end <= manifest['ended_at_ms']:
        raise ValueError('Speaker verification interval is outside the capture')
    tracks = {t['label']: t for t in manifest['tracks']}
    labels = {}
    for row in evidence['tracks']:
        if row.get('human_identity_verified') is not True:
            continue
        label = row['track']
        if label not in tracks or label in labels:
            raise ValueError('Unknown or duplicate verified track')
        if row.get('output_slot') != tracks[label].get('output_slot'):
            raise ValueError('Verified output slot does not match the capture')
        matches = [p for p in manifest['participants']
                   if (p.get('participant_id') == row['participant_id'] if row.get('participant_id')
                       else p.get('name') == row['participant_name']) and not p.get('is_self')
                   and not p.get('parent_id')]
        if len(matches) != 1:
            raise ValueError('Verified participant name must match one roster entry')
        labels[label] = {'participant_id': matches[0]['participant_id'],
                         'start': (start - manifest['started_at_ms']) / 1000,
                         'end': (end - manifest['started_at_ms']) / 1000}
    return labels, evidence

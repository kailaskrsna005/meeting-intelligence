"""Time-scoped activity attribution; no learned or permanent track ownership.

Activity is a weaker signal than a participant-owned audio stream. Only use it
when adjacent fresh observations agree and just one captured track is audible.
Old recordings without activity or per-chunk levels remain unresolved.
"""
from bisect import bisect_left
from collections import Counter


class IntervalIndex:
    def __init__(self, intervals):
        self.items = sorted(intervals, key=lambda item: item['start'])
        self.starts = [item['start'] for item in self.items]
        self.max_length = max((item['end'] - item['start'] for item in self.items), default=0)

    def overlapping(self, start, end):
        lo = bisect_left(self.starts, start - self.max_length)
        hi = bisect_left(self.starts, end)
        return [item for item in self.items[lo:hi] if item['end'] > start]


def activity_intervals(events, epoch):
    samples = sorted((e for e in events if e.get('event') == 'speaker_activity'),
                     key=lambda e: e['timestamp_ms'])
    intervals = []
    for left, right in zip(samples, samples[1:]):
        pid = left.get('participant_id')
        gap = right['timestamp_ms'] - left['timestamp_ms']
        if (not pid or right.get('participant_id') != pid or not 0 < gap <= 600
                or any(s.get('conflict') or s.get('unresolved') for s in (left, right))):
            continue
        intervals.append({'start': (left['timestamp_ms'] - epoch) / 1000,
                          'end': (right['timestamp_ms'] - epoch) / 1000,
                          'participant_id': pid})
    return intervals


def attribute_windows(windows, events, epoch, users):
    """Return copied chunk windows plus an audit summary; never mutate raw data."""
    timeline = IntervalIndex(activity_intervals(events, epoch))
    audible = IntervalIndex([{**c, 'track_id': tid} for tid, chunks in windows.items()
                             for c in chunks if c.get('rms', 0) >= .005])
    output, counts = {}, Counter()
    for tid, chunks in windows.items():
        resolved = output.setdefault(tid, [])
        for original in chunks:
            chunk = dict(original)
            resolved.append(chunk)
            pid = chunk.get('participant_id')
            user = users.get(pid, {})
            if chunk.get('identity_blocked') or (pid and (
                    not user.get('name') or user.get('is_self') or user.get('parent_id'))):
                chunk.update(participant_id=None, identity_blocked=True)
                counts['conflicting_or_excluded_source'] += 1
                continue
            if chunk.get('participant_id'):
                chunk['identity_source'] = 'stream_metadata'
                counts['stream_metadata'] += 1
                continue
            start, end = chunk['start'], chunk['end']
            if end <= start or chunk.get('rms', 0) < .005:
                counts['missing_level_or_quiet'] += 1
                continue
            if any(c['track_id'] != tid for c in audible.overlapping(start, end)):
                counts['concurrent_audio'] += 1
                continue
            spans = timeline.overlapping(start, end)
            pids = {s['participant_id'] for s in spans}
            if len(pids) != 1:
                counts['no_unique_activity'] += 1
                continue
            pid = next(iter(pids))
            user = users.get(pid, {})
            if not user.get('name') or user.get('is_self') or user.get('parent_id'):
                counts['unknown_or_excluded_participant'] += 1
                continue
            # Activity intervals are disjoint; no duplicate observations inflate coverage.
            covered = sum(max(0, min(end, s['end']) - max(start, s['start'])) for s in spans)
            if covered / (end - start) < .9:
                counts['insufficient_activity_coverage'] += 1
                continue
            chunk.update(participant_id=pid, identity_source='active_speaker_timeline')
            counts['active_speaker_timeline'] += 1
    return output, {'method': 'single_active_participant_and_single_audible_track',
                    'max_activity_gap_ms': 600, 'minimum_chunk_coverage': .9,
                    'minimum_chunk_rms': .005, 'counts': dict(counts)}

"""Timestamped PCM storage and auditable capture health (no browser dependency)."""
import base64
import json
import math
import wave
import numpy as np
from pathlib import Path
try:
    from .meet_metadata import MeetMetadata
except ImportError:
    from meet_metadata import MeetMetadata


class TrackCapture:
    def __init__(self, output_dir):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.tracks, self.errors, self._files = {}, {}, {}
        self._closed = False
        self.started_at_ms = self.ended_at_ms = None
        self.metadata = MeetMetadata()
        self.video_frames = []
        self.ui_video_links = {}
        self.captions = {}
        self.metadata_failures = 0
        self.metadata_error_count = 0
        self.captions_enabled = None
        self.speaker_activity_samples = 0
        self.named_activity_samples = 0
        self._events = (self.output_dir / 'events.jsonl').open('w', encoding='utf-8')

    def _event(self, kind, **values):
        if not self._closed:
            self._events.write(json.dumps({'event': kind, **values}) + '\n')
            self._events.flush()

    def new_track(self, track_id, metadata=None):
        if self._closed or track_id in self.tracks:
            return
        label = f'TRACK_{len(self.tracks):02d}'
        self.tracks[track_id] = {
            'track_id': track_id, 'label': label, 'path': f'{label}.wav',
            'identity_status': 'unresolved', 'sample_rate': None,
            'start_ms': None, 'samples': 0, 'received_samples': 0,
            'nonzero_samples': 0, 'peak': 0.0, 'sum_squares': 0.0,
            'chunks': 0, 'source_ids': [],
            'stream_ids': (metadata or {}).get('stream_ids', []),
            'raw_label': (metadata or {}).get('label'),
            'capture_source': (metadata or {}).get('capture_source', 'webrtc_receiver'),
            'output_slot': (metadata or {}).get('output_slot'),
        }
        self._event('track', track_id=track_id, metadata=metadata or {})
        print(f'      [capture] {label}: remote audio track detected', flush=True)

    def diag(self, track_id, message):
        self._event('diagnostic', track_id=track_id, message=message)
        print(f'      [capture] {self.tracks.get(track_id, {}).get("label", track_id)}: {message}', flush=True)

    def track_error(self, track_id, message):
        self.errors[track_id] = str(message)
        self._event('error', track_id=track_id, message=str(message))
        print(f'      [capture] ERROR {track_id}: {message}', flush=True)

    def metadata_message(self, kind, encoded, timestamp_ms):
        if self._closed:
            return
        try:
            if kind in ('captions', 'captions_v2'):
                try:
                    from .caption_identity import decode_caption
                except ImportError:
                    from caption_identity import decode_caption
                caption = decode_caption(kind, encoded)
                key = (caption['participant_id'], caption['caption_id'])
                old = self.captions.get(key)
                if old and old['version'] > caption['version']:
                    return
                caption.update(first_seen_ms=old['first_seen_ms'] if old else timestamp_ms,
                               last_seen_ms=timestamp_ms)
                self.captions[key] = caption
                self._event('caption', **caption)
                return
            self.metadata.consume(kind, encoded)
            self._event('metadata', metadata_kind=kind, timestamp_ms=timestamp_ms,
                        users=self.metadata.users, outputs=self.metadata.outputs)
        except Exception as exc:
            self.metadata_error_count += 1
            diagnostic = None
            if kind == 'collections' and self.metadata_failures < 10 and len(encoded) <= 5600000:
                self.metadata_failures += 1
                diagnostic = f'metadata_failure_{self.metadata_failures:02d}.json'
                (self.output_dir / diagnostic).write_text(json.dumps({
                    'kind': kind, 'timestamp_ms': timestamp_ms, 'encoded': encoded}), encoding='utf-8')
            self._event('metadata_error', metadata_kind=kind, message=str(exc), diagnostic_file=diagnostic)

    def ui_video_identity(self, track_id, participant_id, timestamp_ms):
        """DOM track ownership is time-scoped and still requires a known roster ID."""
        self.ui_video_links[track_id] = (participant_id, timestamp_ms)
        self._event('ui_video_identity', track_id=track_id, participant_id=participant_id,
                    timestamp_ms=timestamp_ms)

    def speaker_activity(self, timestamp_ms, sources, dom_ids):
        """Resolve now, not from the final source map which may have been reused."""
        if self._closed or not math.isfinite(timestamp_ms):
            return
        participants, unresolved = set(), False
        for source in sources[:256]:
            user = self.metadata.resolve(str(source.get('source', '')))
            if user:
                participants.add(user['participant_id'])
            else:
                unresolved = True
        dom_participants = set()
        for pid in dom_ids[:256]:
            user = self.metadata.users.get(pid)
            if user and user.get('name') and not user.get('is_self') and not user.get('parent_id'):
                dom_participants.add(pid)
            else:
                unresolved = True
        conflict = bool(participants and dom_participants and participants != dom_participants)
        combined = participants | dom_participants
        candidate = next(iter(combined)) if len(combined) == 1 and not unresolved and not conflict else None
        self.speaker_activity_samples += 1
        self.named_activity_samples += int(candidate is not None)
        self._event('speaker_activity', timestamp_ms=timestamp_ms,
                    participant_id=candidate, participant_ids=sorted(combined),
                    source_ids=[str(s.get('source', '')) for s in sources[:256]],
                    dom_participant_ids=sorted(dom_participants), unresolved=unresolved,
                    conflict=conflict,
                    identity_source='rtp_activity' if participants else 'meet_ui_activity')

    def video_frame(self, track_id, stream_id, timestamp_ms, encoded):
        if self._closed:
            return
        folder = self.output_dir / 'frames'
        folder.mkdir(exist_ok=True)
        path = folder / f'{len(self.video_frames):07d}.jpg'
        path.write_bytes(base64.b64decode(encoded, validate=True))
        participant = self.metadata.resolve(stream_id)
        identity_source = 'stream_metadata' if participant else None
        ui_pid, seen_at = self.ui_video_links.get(track_id, (None, 0))
        fresh_ui = ui_pid and 0 <= timestamp_ms - seen_at <= 2000
        conflict = participant and fresh_ui and participant['participant_id'] != ui_pid
        if conflict:
            participant, identity_source = None, 'conflicting_video_identity'
        if not participant and not conflict and fresh_ui:
            user = self.metadata.users.get(ui_pid)
            if user and user.get('name') and not user.get('parent_id') and not user.get('is_self'):
                participant, identity_source = user, 'meet_video_element_participant_id'
        item = {'track_id': track_id, 'stream_id': stream_id, 'timestamp_ms': timestamp_ms,
                'path': str(path.relative_to(self.output_dir)),
                'participant_id': participant['participant_id'] if participant else None,
                'identity_source': identity_source}
        import cv2
        pixels = cv2.imdecode(np.frombuffer(path.read_bytes(), dtype=np.uint8), cv2.IMREAD_COLOR)
        item['pixel_status'] = ('unreadable' if pixels is None else
                                'black' if int(pixels.max()) <= 8 else 'nonblack')
        self.video_frames.append(item)
        self._event('video_frame', **item)

    def audio_chunk(self, track_id, base64_data, sample_rate, sample_count, start_ms=None, sources=None):
        if self._closed:
            return
        self.new_track(track_id)
        t = self.tracks[track_id]
        try:
            if sample_rate not in (8000, 16000, 22050, 24000, 32000, 44100, 48000, 96000):
                raise ValueError(f'unsupported sample rate: {sample_rate}')
            values = np.frombuffer(base64.b64decode(base64_data, validate=True), dtype='<f4')
            if len(values) != sample_count or not values.size or not np.isfinite(values).all():
                raise ValueError('invalid PCM sample count or non-finite samples')
            if t['sample_rate'] not in (None, sample_rate):
                raise ValueError('sample rate changed; refusing to corrupt WAV timing')
            if start_ms is not None and not math.isfinite(start_ms):
                raise ValueError('invalid timestamp')
            if track_id not in self._files:
                t['sample_rate'] = sample_rate
                t['start_ms'] = start_ms if start_ms is not None else 0.0
                f = wave.open(str(self.output_dir / t['path']), 'wb')
                f.setparams((1, 2, sample_rate, 0, 'NONE', 'not compressed'))
                self._files[track_id] = f
            f = self._files[track_id]
            target = round((start_ms - t['start_ms']) * sample_rate / 1000) if start_ms is not None else t['samples']
            gap = target - t['samples']
            if gap > sample_rate * 3600 * 3:
                raise ValueError('timestamp gap exceeds maximum meeting duration')
            while gap > 0:
                count = min(gap, sample_rate)
                f.writeframesraw(b'\x00\x00' * count)
                t['samples'] += count
                gap -= count
            values = values[max(0, t['samples'] - target):]
            if not values.size:
                return
            pcm = np.clip(np.rint(values.astype(np.float64) * 32767), -32768, 32767).astype('<i2')
            f.writeframesraw(pcm.tobytes())
            t['samples'] += len(values)
            t['received_samples'] += len(values)
            t['nonzero_samples'] += int(np.count_nonzero(np.abs(values) > 1e-6))
            t['peak'] = max(t['peak'], float(np.max(np.abs(values))))
            t['sum_squares'] += float(np.einsum('i,i->', values, values, dtype=np.float64))
            t['chunks'] += 1
            for source in sources or []:
                if source['source'] not in t['source_ids']:
                    t['source_ids'].append(source['source'])
            active = [s for s in (sources or []) if (s.get('audio_level') or 0) >= .01
                      and s.get('fresh', False)]
            participant = self.metadata.resolve(active[0]['source']) if len(active) == 1 else None
            # An unresolved/mixed RTP source is contrary evidence, not permission
            # to infer a person from whichever tile happens to be highlighted.
            identity_blocked = bool(active) and participant is None
            actual_start = t['start_ms'] + (t['samples'] - len(values)) / sample_rate * 1000
            self._event('chunk', track_id=track_id, start_ms=actual_start,
                        file_start_sample=t['samples'] - len(values),
                        sample_count=len(values), sample_rate=sample_rate, sources=sources or [],
                        rms=float(np.sqrt(np.mean(values.astype(np.float64) ** 2))),
                        participant_id=participant['participant_id'] if participant else None,
                        identity_blocked=identity_blocked,
                        participant_name=participant['name'] if participant else None)
        except Exception as exc:
            self.track_error(track_id, str(exc))

    def close(self):
        if self._closed:
            return
        for f in self._files.values():
            f.close()
        tracks = []
        for t in self.tracks.values():
            t = dict(t)
            square_sum = t.pop('sum_squares')
            t['duration_seconds'] = t['samples'] / t['sample_rate'] if t['sample_rate'] else 0
            t['rms'] = math.sqrt(square_sum / t['samples']) if t['samples'] else 0
            t['received_sample_pct'] = round(100 * t['received_samples'] / t['samples'], 2) if t['samples'] else 0
            t['health'] = 'nonzero_audio' if t['nonzero_samples'] else ('silent' if t['samples'] else 'no_frames')
            tracks.append(t)
        manifest = {
            'schema_version': 1, 'started_at_ms': self.started_at_ms,
            'ended_at_ms': self.ended_at_ms, 'tracks': tracks, 'errors': self.errors,
            'usable_audio': any(t['health'] == 'nonzero_audio' for t in tracks),
            'identity_verified': False,
            'participants': list(self.metadata.users.values()),
            'stream_map': self.metadata.outputs,
            'video_frames': self.video_frames,
            'captions': list(self.captions.values()),
            'captions_enabled': self.captions_enabled,
            'metadata_error_count': self.metadata_error_count,
            'speaker_activity_samples': self.speaker_activity_samples,
            'named_activity_samples': self.named_activity_samples,
            'timing_note': 'Media timestamps anchored to browser wall clock at first decoded frame; cross-track accuracy requires real-call validation.'
        }
        (self.output_dir / 'manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
        self._events.close()
        self._closed = True
        print(f'      [capture] saved {len(tracks)} tracks; nonzero audio: {manifest["usable_audio"]}', flush=True)

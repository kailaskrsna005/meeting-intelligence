"""Build the course deliverables from a timestamped bot capture directory.

Transcribe transport audio, attribute each word using source metadata at that
time, and analyze identity-linked video samples. Ambiguous audio stays unknown.
"""
import argparse
import json
import os
import sys
import wave
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for folder in ('audio', 'vision', 'aggregator', 'llm', 'output'):
    sys.path.insert(0, str(ROOT / folder))
from build_report import build_report, ParticipantStats
from report_generator import generate_report
from interruptions import summarize as interruption_counts
from analysis_inputs import crop_recording, interval_coverage, load_speaker_verification
from caption_identity import match_caption
from speaker_timeline import attribute_windows, IntervalIndex


def source_for_word(start, end, chunks):
    """Require >=70% word overlap with one named source, never join-order guesses."""
    intervals = {}
    for chunk in chunks:
        amount = max(0, min(end, chunk['end']) - max(start, chunk['start']))
        if amount and chunk.get('identity_blocked'):
            return None
        pid = chunk.get('participant_id')
        if pid and amount:
            intervals.setdefault(pid, []).append({'start': max(start, chunk['start']) - start,
                                                 'end': min(end, chunk['end']) - start})
    if not intervals or end <= start:
        return None
    overlap = {pid: interval_coverage(spans, end - start) / 100 for pid, spans in intervals.items()}
    winner = max(overlap, key=overlap.get)
    if any(value > .3 for pid, value in overlap.items() if pid != winner):
        return None
    return winner if overlap[winner] >= .7 else None


def transcribe_audio(path):
    from dotenv import load_dotenv
    load_dotenv(ROOT / '.env')
    failures = []
    for key, module, function in (
        ('DEEPGRAM_API_KEY', 'transcribe_deepgram', 'transcribe_deepgram'),
        ('GROQ_API_KEY', 'transcribe_groq', 'transcribe_groq'),
    ):
        if os.environ.get(key):
            try:
                import importlib
                result = getattr(importlib.import_module(module), function)(str(path))
                if not any(s.get('words') or s.get('text', '').strip() for s in result.get('segments', [])):
                    failures.append(f'{module}: empty transcript')
                    continue
                result['backend'] = module
                return result
            except Exception as exc:
                failures.append(f'{module}: {type(exc).__name__}')
    if failures:
        print('Hosted transcription failed; using local Whisper: ' + ', '.join(failures), flush=True)
    from transcribe import transcribe
    return transcribe(str(path))


def visual_observations(folder, manifest, epoch, diagnostics=None):
    import cv2
    from vision_runtime import load_mediapipe
    mp = load_mediapipe()
    cv2.setNumThreads(1)
    from engagement import _get_landmarker, _yaw_pitch_from_matrix, _smooth_track, YAW_THRESHOLD, PITCH_THRESHOLD
    landmarker = _get_landmarker()
    series = {}
    diagnostics = diagnostics if diagnostics is not None else {}
    users = {p['participant_id']: p for p in manifest.get('participants', [])}
    for frame in sorted(manifest.get('video_frames', []), key=lambda f: f['timestamp_ms']):
        pid = frame.get('participant_id')
        user = users.get(pid, {})
        timestamp = (frame['timestamp_ms'] - epoch) / 1000
        if (not user.get('name') or user.get('is_self') or user.get('parent_id')
                or frame.get('identity_source') not in ('stream_metadata', 'meet_video_element_participant_id')
                or timestamp < 0 or frame['timestamp_ms'] > manifest['ended_at_ms']):
            continue
        image = cv2.imread(str(folder / frame['path']))
        counts = diagnostics.setdefault(pid, dict(candidate_frames=0, unreadable=0, black_frames=0, no_single_face=0, accepted=0))
        counts['candidate_frames'] += 1
        if image is None:
            counts['unreadable'] += 1
            continue
        # A valid JPEG can contain no camera pixels. Do not confuse this with
        # a face-model failure or with a participant looking away.
        if float(image.max()) <= 8:
            counts['black_frames'] += 1
            continue
        result = landmarker.detect(mp.Image(image_format=mp.ImageFormat.SRGB,
                                           data=cv2.cvtColor(image, cv2.COLOR_BGR2RGB)))
        matrices = result.facial_transformation_matrixes or []
        if len(matrices) != 1:
            counts['no_single_face'] += 1
            continue  # Unknown/ambiguous face observations are not inattention.
        yaw, pitch = _yaw_pitch_from_matrix(matrices[0])
        observations = series.setdefault(pid, [])
        if observations and timestamp - observations[-1]['timestamp'] < .5:
            continue  # Avoid duplicate tracks for the same person.
        observations.append({'timestamp': timestamp, 'yaw': float(yaw), 'pitch': float(pitch),
                             'frame_path': frame['path'], 'identity_source': frame.get('identity_source'),
                             'engaged': bool(abs(yaw) < YAW_THRESHOLD and abs(pitch) < PITCH_THRESHOLD)})
        counts['accepted'] += 1
    for observations in series.values():
        run = []
        for obs in sorted(observations, key=lambda x: x['timestamp']):
            if run and obs['timestamp'] - run[-1]['timestamp'] > 2.5:
                _smooth_track(run)
                run = []
            run.append(obs)
        _smooth_track(run)
    return series


def analyze_capture(folder, output_dir=None, transcriber=None, extractor=None, analyze_video=True,
                    speaker_verification=None, additional_warnings=None, use_jev=False):
    folder = Path(folder)
    manifest = json.loads((folder / 'manifest.json').read_text(encoding='utf-8'))
    if not manifest.get('usable_audio'):
        raise RuntimeError('Capture contains no nonzero audio. See manifest.json and events.jsonl; no successful report can be claimed.')
    tracks = {t['track_id']: t for t in manifest['tracks']}
    epoch = manifest.get('started_at_ms')
    if epoch is None:
        epoch = min(t['start_ms'] for t in tracks.values() if t.get('start_ms') is not None)
    duration = max(0, ((manifest.get('ended_at_ms') or epoch) - epoch) / 1000)
    if duration <= 0:
        raise ValueError('Capture must have a positive recording interval')
    output_dir = Path(output_dir) if output_dir else folder / 'report'
    output_dir.mkdir(parents=True, exist_ok=True)
    verified, verification_evidence = load_speaker_verification(speaker_verification, folder, manifest)
    evidence = {'recording_started_at_ms': epoch, 'duration_seconds': duration,
                'speaker_verification': verification_evidence, 'tracks': []}
    users = {p['participant_id']: p for p in manifest.get('participants', [])}
    names = {pid: p['name'] for pid, p in users.items() if p.get('name')}
    windows = {}
    events = [json.loads(line) for line in (folder / 'events.jsonl').read_text(encoding='utf-8').splitlines()]
    for event in events:
        if event['event'] != 'chunk':
            continue
        start = (event['start_ms'] - epoch) / 1000
        end = start + event['sample_count'] / event['sample_rate']
        windows.setdefault(event['track_id'], []).append({
            'start': start, 'end': end, 'participant_id': event.get('participant_id'),
            'identity_blocked': event.get('identity_blocked', False),
            'rms': event.get('rms', 0)
        })
        if event.get('participant_id') and event.get('participant_name'):
            names[event['participant_id']] = event['participant_name']
    windows, evidence['speaker_timeline'] = attribute_windows(windows, events, epoch, users)
    from sole_remote_identity import sole_remote_identity
    sole_remote = sole_remote_identity(manifest, events)
    evidence['sole_remote_inference'] = sole_remote
    word_indexes = {tid: IntervalIndex(chunks) for tid, chunks in windows.items()}
    warnings, utterances = list(additional_warnings or []), []
    warnings.append('Transcript and extracted findings are machine-generated; review wording, names and task ownership before sharing.')
    if verified:
        warnings.append('Speaker names use human listening verification for this recording interval. Automatic Google Meet speaker-to-name mapping is not validated.')
    if evidence['speaker_timeline']['counts'].get('active_speaker_timeline'):
        warnings.append('Some names use time-aligned Meet speaker activity and a single audible track. This is inferred identity, not voice recognition; validate names and timing on the live call.')
    if manifest.get('session_kind') == 'synthetic_fixture':
        warnings.append('SYNTHETIC VALIDATION: fictional generated speech and fixture participant metadata. This is not a real meeting or a validation of Google Meet identity mapping.')
    if manifest.get('errors'):
        warnings.append('Capture recorded errors; some audio may be missing. Review manifest.json.')
    for tid, track in tracks.items():
        if track['health'] != 'nonzero_audio':
            continue
        print(f'Transcribing {track["label"]}...', flush=True)
        clip = output_dir / 'analysis_audio' / Path(track['path']).name
        offset = crop_recording(folder / track['path'], clip, track['start_ms'], epoch,
                                epoch + duration * 1000)
        if offset is None:
            continue
        with wave.open(str(clip), 'rb') as reader:
            clip_duration = reader.getnframes() / reader.getframerate()
        received_pct = interval_coverage([
            {'start': c['start'] - offset, 'end': c['end'] - offset}
            for c in windows.get(tid, [])], clip_duration)
        if received_pct < 99:
            warnings.append(f'{track["label"]}: only {received_pct:.1f}% of the analyzed track interval contains received samples; timestamp gaps were padded with silence. The transcript may be incomplete.')
        track_evidence = {'track': track['label'], 'clip': str(clip),
                          'clip_offset_seconds': offset,
                          'recording_interval_received_pct': round(received_pct, 2)}
        evidence['tracks'].append(track_evidence)
        try:
            result = (transcriber or transcribe_audio)(clip)
            track_evidence['transcription'] = result
        except Exception as exc:
            track_evidence['transcription_error'] = type(exc).__name__
            warnings.append(f'Transcription failed for {track["label"]}: {type(exc).__name__}; transcript is incomplete.')
            continue
        words = []
        for segment in result.get('segments', []):
            words.extend(segment.get('words') or [{'start': segment['start'], 'end': segment['end'], 'word': segment['text']}])
        local = []
        for word in words:
            start, end = offset + word['start'], offset + word['end']
            text = word.get('word', word.get('text', '')).strip()
            if end <= 0 or start >= duration or end <= start or not text:
                continue
            start, end = max(0, start), min(duration, end)
            nearby = word_indexes[tid].overlapping(start, end) if tid in word_indexes else []
            pid = source_for_word(start, end, nearby)
            identity_source = None
            if pid:
                identity_source = ('active_speaker_timeline' if any(
                    c.get('identity_source') == 'active_speaker_timeline' and c['participant_id'] == pid
                    and c['start'] < end and c['end'] > start for c in nearby) else 'stream_metadata')
            manual = verified.get(track['label'])
            if not pid and sole_remote and tid == sole_remote['track_id']:
                pid = sole_remote['participant_id']
                identity_source = sole_remote['identity_source']
            if manual and manual['start'] <= start and end <= manual['end']:
                pid = manual['participant_id']
                identity_source = 'human_verified'
            speaker = pid or f'UNKNOWN_{track["label"]}'
            if local and local[-1]['speaker'] == speaker and local[-1]['identity_source'] == identity_source and start - local[-1]['end'] < .8:
                local[-1]['text'] += ' ' + text
                local[-1]['end'] = max(local[-1]['end'], end)
            else:
                local.append({'speaker': speaker, 'start': max(0, start), 'end': end, 'text': text,
                              'track': track['label'], 'identity_source': identity_source})
        utterances.extend(local)
    caption_matches = []
    for utterance in utterances:
        if utterance.get('identity_source') == 'human_verified':
            continue
        match = match_caption(utterance, manifest.get('captions', []), users, epoch)
        if match:
            conflict = (not utterance['speaker'].startswith('UNKNOWN_')
                        and utterance['speaker'] != match['participant_id'])
            caption_matches.append({'start': utterance['start'], 'end': utterance['end'],
                                    'original_speaker': utterance['speaker'], 'conflict': conflict, **match})
            if conflict:
                utterance['speaker'] = f'UNKNOWN_{utterance["track"]}'
                utterance['identity_source'] = 'conflicting_identity'
            elif utterance['speaker'].startswith('UNKNOWN_'):
                utterance['speaker'] = match['participant_id']
                utterance['identity_source'] = 'caption_text_and_time_match'
    if caption_matches:
        warnings.append('Some names are inferred from matching Meet caption text and timing. This is utterance-level evidence, not a permanent audio-track identity; review names before sharing.')
    if any(m['conflict'] for m in caption_matches):
        warnings.append('Conflicting caption and audio identity evidence was found. Affected speech remains UNKNOWN.')
    evidence['caption_matches'] = caption_matches
    (output_dir / 'analysis_evidence.json').write_text(json.dumps(evidence, indent=2), encoding='utf-8')
    utterances.sort(key=lambda t: (t['start'], t['end']))
    if not utterances:
        raise RuntimeError('No transcript could be recovered. ' + ' '.join(warnings))
    transcript = '\n'.join(f'[{u["start"]:.2f}–{u["end"]:.2f}s] {names.get(u["speaker"], u["speaker"])}: {u["text"]}' for u in utterances)
    if any(u['speaker'].startswith('UNKNOWN_') for u in utterances):
        warnings.append('Some speech could not be linked to a named participant. UNKNOWN labels refer to transport audio and may contain multiple people; those participation figures are provisional.')
    warnings.append('Overlapping speech is counted as an interruption candidate; it can also be agreement or backchannel speech.')
    observations = {}
    if analyze_video and any(f.get('participant_id') for f in manifest.get('video_frames', [])):
        try:
            video_diagnostics = {}
            observations = visual_observations(folder, manifest, epoch, video_diagnostics)
            evidence['video_diagnostics'] = video_diagnostics
            for pid, counts in video_diagnostics.items():
                if counts['black_frames']:
                    warnings.append(f"{names.get(pid, pid)}: {counts['black_frames']} of {counts['candidate_frames']} named video frames were black. Camera visibility/capture failed; these are not inattention observations.")
        except Exception as exc:
            warnings.append(f'Visual analysis failed ({type(exc).__name__}); engagement is unavailable.')
    if not observations:
        warnings.append('No identity-linked face observations are available; visual engagement cannot be measured for this session.')
    evidence['speech_face_links'] = speech_face_links(utterances, observations)
    jev = {}
    if use_jev and observations:
        try:
            from jev_analysis import analyze as analyze_jev
            jev = analyze_jev(folder, observations, duration)
            evidence['jev'] = jev
            warnings.append('Jev experimental visual classification uses sampled camera images via OpenRouter. It measures visible orientation, not mental attention.')
            if jev['errors']:
                warnings.append('Some Jev requests failed; unclassified frames remain unavailable.')
        except Exception as exc:
            warnings.append(f'Jev visual classification unavailable ({type(exc).__name__}); local head pose retained.')
    (output_dir / 'analysis_evidence.json').write_text(json.dumps(evidence, indent=2), encoding='utf-8')
    coverage = {pid: min(100, 100 * len(obs) / max(1, duration)) for pid, obs in observations.items()}
    if extractor is None:
        from combined import extract_all
        extractor = extract_all
    extracted = extractor(transcript)
    if extracted is None:
        warnings.append('Summary/decision/task extraction failed; manual review needed.')
    visible_video = {f.get('participant_id') for f in manifest.get('video_frames', [])}
    present = [{'name': p['name'], 'camera_on': True if pid in visible_video else None, 'is_presenting': False}
               for pid, p in users.items() if p.get('name') and not p.get('is_self') and not p.get('parent_id')]
    report = build_report(
        transcript, utterances, interruption_counts(utterances), [],
        speaker_names=names, duration_seconds=duration, video_coverage=coverage,
        engagement_by_person=observations, present=present,
        summary=extracted.summary if extracted else '',
        decisions=extracted.decisions if extracted else [],
        action_items=[i.model_dump() for i in extracted.action_items] if extracted else [],
        pending_topics=extracted.pending_topics if extracted else [], analysis_warnings=warnings,
    )
    from claim_evidence import attach_claim_evidence
    if not any(not p.engagement_unavailable for p in report.participants):
        report.overall_engagement_pct = None
    attach_claim_evidence(report, extracted)
    report.face_associations = [dict(name=names.get(pid, pid), participant_id=pid,
        identity_source='Time-scoped participant ID from captured video metadata',
        face_samples=len(observations.get(pid, [])), coverage_pct=coverage.get(pid),
        linked_turns=sum(link['participant_id'] == pid and link['status'] == 'linked'
                         for link in evidence['speech_face_links']),
        status='observed' if observations.get(pid) else 'unavailable')
        for pid, user in users.items() if user.get('name') and not user.get('is_self') and not user.get('parent_id')]
    known = {p.participant_id for p in report.participants}
    for item in report.face_associations:
        item['jev'] = jev.get('participants', {}).get(item['participant_id'],
            {'classified_samples':0,'coverage_pct':0,'camera_facing_pct':None,'status':'unavailable'} if use_jev else None)
    for pid, user in users.items():
        if pid not in known and user.get('name') and not user.get('is_self') and not user.get('parent_id'):
            report.participants.append(ParticipantStats(name=user['name'], participant_id=pid, engagement_unavailable=True))
    from review_frames import attach_review_frames
    attach_review_frames(report, folder, observations)
    paths = generate_report(report, observations, str(output_dir))
    (output_dir / 'utterances.json').write_text(json.dumps(utterances, indent=2), encoding='utf-8')
    (output_dir / 'engagement.json').write_text(json.dumps(observations, indent=2), encoding='utf-8')
    print(f'Report written: {paths["html"]}', flush=True)
    return report


def speech_face_links(utterances, observations):
    """Join by participant ID and time, never by face similarity or tile order."""
    from bisect import bisect_left, bisect_right
    series = {pid: sorted(items, key=lambda item: item['timestamp']) for pid, items in observations.items()}
    times = {pid: [item['timestamp'] for item in items] for pid, items in series.items()}
    links = []
    for index, utterance in enumerate(utterances):
        pid = utterance['speaker']
        timestamps = times.get(pid, [])
        matching = series.get(pid, [])[bisect_left(timestamps, utterance['start']):bisect_right(timestamps, utterance['end'])]
        links.append({'utterance_index': index, 'participant_id': None if pid.startswith('UNKNOWN_') else pid,
                      'start': utterance['start'], 'end': utterance['end'],
                      'identity_source': utterance.get('identity_source'),
                      'face_sample_count': len(matching),
                      'frame_paths': [item['frame_path'] for item in matching if item.get('frame_path')],
                      'status': 'linked' if matching else 'unavailable'})
    return links


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('capture_directory')
    parser.add_argument('--output-dir')
    parser.add_argument('--skip-video', action='store_true')
    parser.add_argument('--speaker-verification', help='Explicitly apply scoped human listening labels from a JSON sidecar')
    args = parser.parse_args()
    analyze_capture(args.capture_directory, args.output_dir, analyze_video=not args.skip_video,
                    speaker_verification=args.speaker_verification)

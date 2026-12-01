"""Bounded, bot-free recording and analysis workers. No model runs during capture."""
import argparse
import hashlib
import json
import os
import re
import sys
import time
import wave
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for directory in ('audio', 'llm', 'aggregator', 'output', 'vision'):
    sys.path.insert(0, str(ROOT / directory))


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write(path, value):
    path = Path(path)
    temp = path.with_name(path.name + '.' + uuid.uuid4().hex + '.tmp')
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding='utf-8')
    try:
        for attempt in range(8):
            try:
                temp.replace(path)
                break
            except PermissionError:
                if attempt == 7:
                    raise
                # Windows readers / OneDrive may briefly hold the destination.
                time.sleep(min(.025 * 2**attempt, .2))
    finally:
        try:
            temp.unlink(missing_ok=True)
        except PermissionError:
            pass


def stage(folder, state, label, **extra):
    write(folder / 'status.json', dict(state=state, stage=label, updated=time.time(), **extra))


def pad_audio_gap(writer, info, timestamp):
    """Keep device callback pauses from shifting later speech earlier."""
    expected = info['offset'] + info['samples'] / info['rate']
    missing = round((timestamp - expected) * info['rate']) if timestamp - expected > .25 else 0
    padded = missing
    while missing:
        chunk = min(missing, info['rate'])
        writer.writeframesraw(b'\0' * chunk * 2 * info['channels'])
        info['samples'] += chunk
        missing -= chunk
    return padded


def record(folder):
    import queue
    from concurrent.futures import ThreadPoolExecutor
    import cv2
    import mss
    import numpy as np
    import pyaudiowpatch as pa
    from audio_devices import select_devices
    config = read(folder / 'config.json')
    cv2.setNumThreads(1)
    epoch = time.monotonic()
    manifest = {'mode': 'desktop', 'tracks': {}, 'frames': [], 'warnings': [], 'duration': 0}
    streams, writers, queues = {}, {}, {}
    levels, last_received = {}, {}
    overflow = []
    frame_pool = ThreadPoolExecutor(max_workers=1)
    pending_frame = None
    def capture_frame(monitor, name):
        # MSS contexts belong to their creating thread. Screen grab / JPEG /
        # disk stalls must never block draining real-time audio callbacks.
        with mss.MSS() as frame_screen:
            timestamp = time.monotonic() - epoch
            pixels = cv2.cvtColor(np.array(frame_screen.grab(monitor)), cv2.COLOR_BGRA2BGR)
        if pixels.shape[1] > 1600:
            pixels = cv2.resize(pixels, (1600, round(pixels.shape[0] * 1600 / pixels.shape[1])))
        if not cv2.imwrite(str(folder / name), pixels, [cv2.IMWRITE_JPEG_QUALITY, 75]):
            raise RuntimeError('Could not save screenshot')
        return {'path':name, 'time':timestamp}
    try:
        with pa.PyAudio() as audio, mss.MSS() as screen:
            devices, _, _, output = select_devices(audio, pa, config.get('output_device', ''), config.get('microphone_device', ''))
            manifest['output_device'] = output['name']
            monitor = screen.monitors[config['monitor']]
            for label, device in devices.items():
                rate = int(device['defaultSampleRate'])
                channels = min(2, int(device['maxInputChannels']))
                inbox = queue.Queue(maxsize=1024)
                queues[label] = inbox
                info = {'path': label + '.wav', 'rate': rate, 'channels': channels,
                        'offset': None, 'samples': 0, 'device': device['name']}
                manifest['tracks'][label] = info
                writer = wave.open(str(folder / info['path']), 'wb')
                writer.setparams((channels, 2, rate, 0, 'NONE', 'not compressed'))
                writers[label] = writer

                def callback(data, count, timing, status, label=label, inbox=inbox, rate=rate):
                    try:
                        inbox.put_nowait((max(0, time.monotonic() - epoch - count / rate), data))
                    except queue.Full:
                        overflow.append(label)
                    if status:
                        warning = f'{label}: audio device discontinuity (status {status}); gaps are padded, timing may be approximate.'
                        if warning not in manifest['warnings']:
                            manifest['warnings'].append(warning)
                    return (None, pa.paContinue)

                streams[label] = audio.open(format=pa.paInt16, channels=channels, rate=rate,
                    input=True, input_device_index=device['index'], frames_per_buffer=1024,
                    stream_callback=callback, start=False)
            for stream in streams.values():
                stream.start_stream()
            next_frame = next_status = 0

            def drain():
                for label, inbox in queues.items():
                    last_data = None
                    # Bounded snapshots keep one busy input from starving the
                    # other. Final WAV headers are written once on close.
                    for _ in range(inbox.qsize()):
                        timestamp, data = inbox.get_nowait()
                        last_data = data
                        info = manifest['tracks'][label]
                        if info['offset'] is None:
                            info['offset'] = timestamp
                        # WASAPI loopback may stop callbacks while no application
                        # is playing sound. Preserve those gaps on the timeline.
                        pad_audio_gap(writers[label], info, timestamp)
                        writers[label].writeframesraw(data)
                        info['samples'] += len(data) // (2 * info['channels'])
                        last_received[label] = time.monotonic()
                    if last_data is not None:
                        samples = np.frombuffer(last_data, np.int16).astype(np.float32)
                        levels[label] = round(float(np.sqrt(np.mean(samples * samples))), 1)

            while not (folder / 'stop').exists():
                elapsed = time.monotonic() - epoch
                if elapsed >= config['duration']:
                    break
                drain()
                if pending_frame is not None and pending_frame.done():
                    try:
                        manifest['frames'].append(pending_frame.result())
                    except Exception as exc:
                        warning = 'Screen sample unavailable: ' + type(exc).__name__
                        if warning not in manifest['warnings']:
                            manifest['warnings'].append(warning)
                    pending_frame = None
                if overflow:
                    raise RuntimeError('Audio device reported dropped samples; recording stopped to avoid a misleading transcript')
                if elapsed > 8 and any(time.monotonic() - last_received.get(k, epoch) > 8 for k in streams if k != 'remote'):
                    raise RuntimeError('An audio device stopped supplying samples. Saved audio is retained')
                if elapsed >= next_frame:
                    if pending_frame is None:
                        name = f'frame_{len(manifest["frames"]):05d}.jpg'
                        pending_frame = frame_pool.submit(capture_frame, monitor, name)
                    next_frame = elapsed + 2
                if elapsed >= next_status:
                    label = 'Recording — you can speak now' if manifest['tracks']['remote']['samples'] else 'Recording — waiting for meeting audio; check the output device'
                    stage(folder, 'recording', label, elapsed=round(elapsed, 1), levels=levels,
                          devices={'remote':output['name'], 'mic':devices['mic']['name']})
                    next_status = elapsed + 1
                time.sleep(.05)
            for stream in streams.values():
                stream.stop_stream()
            drain()
    finally:
        frame_pool.shutdown(wait=False, cancel_futures=True)
        for stream in streams.values():
            try:
                stream.close()
            except Exception:
                pass
        for writer in writers.values():
            writer.close()
        manifest['duration'] = time.monotonic() - epoch
        if not manifest['tracks'].get('remote', {}).get('samples'):
            manifest['warnings'].append('No system audio was captured. Check the Windows default output device before another meeting.')
        write(folder / 'manifest.json', manifest)
    stage(folder, 'saved', 'Recording saved')


def transcribe(folder, transcriber=None):
    import numpy as np
    from transcribe_assemblyai import transcribe_assemblyai, CACHE_NAMESPACE
    from asr_options import validate_options
    options = validate_options(read(folder/'config.json').get('transcription'))
    manifest = read(folder / 'manifest.json')
    rows, warnings = [], list(manifest.get('warnings', []))
    for label, track in manifest['tracks'].items():
        stage(folder, 'transcribing', f'Transcribing {"your microphone" if label == "mic" else "meeting audio"}')
        path = folder / track['path']
        # Streaming RMS check avoids reading hour-long recordings into RAM.
        count, energy = 0, 0.0
        with wave.open(str(path), 'rb') as audio:
            while data := audio.readframes(65536):
                samples = np.frombuffer(data, np.int16).astype(np.float64)
                count += samples.size
                energy += float(np.dot(samples, samples))
        if not count or (energy / count) ** .5 < 60:
            warnings.append(f'{label}: no usable speech-level audio recorded; check the input/output device if you expected speech.')
            continue
        with path.open('rb') as source:
            digest = hashlib.file_digest(source, 'sha256').hexdigest()
        cache = folder / f'{CACHE_NAMESPACE}_diarize_{digest}.json'
        # Full transcript: do not discard hesitations before timing/diarization.
        # Included in the cache fingerprint, so cleaned older output is retained.
        kwargs = {'disfluencies': True}
        if options['language'] != 'en':
            kwargs['language'] = options['language']
        if label == 'remote' and options['remote_speakers'] is not None:
            kwargs['speakers_expected'] = options['remote_speakers']
        if options['keyterms']:
            kwargs['keyterms'] = options['keyterms']
        if kwargs:
            setting_hash=hashlib.sha256(json.dumps(kwargs,sort_keys=True).encode()).hexdigest()[:16]
            cache=folder/f'{CACHE_NAMESPACE}_diarize_{digest}_{setting_hash}.json'
        if cache.exists():
            result = read(cache)
        else:
            # Both channels are diarized: a shared room mic can contain several people.
            result = (transcriber or transcribe_assemblyai)(path, diarize=True, job_path=cache.with_suffix('.job.json'), timeout_seconds=240, **kwargs)
            write(cache, result)
        for segment in result['segments']:
            start = segment['start'] + (track.get('offset') or 0)
            end = min(manifest['duration'], segment['end'] + (track.get('offset') or 0))
            if start > manifest['duration'] or end < start:
                continue
            speaker = f'{label.upper()}_{segment.get("speaker", "UNKNOWN")}'
            if len(segment['text'].split()) <= 3 and end - start > 4:
                warning = 'ASR assigned unusually long spans to short utterances. Speaking-time and overlap statistics need listening verification; original timestamps are retained.'
                if warning not in warnings:
                    warnings.append(warning)
            rows.append({'start': start, 'end': end, 'speaker': speaker, 'text': segment['text'], 'track': label})
    rows.sort(key=lambda row: (row['start'], row['end']))
    if not rows:
        raise RuntimeError('No speech recovered. Audio is saved; check devices and retry transcription.')
    for index, row in enumerate(rows):
        row['id'] = index
        row['name'] = ''
    if options['language'] == 'en' and any(re.search(r'[\u0900-\u097f]', row['text']) for row in rows):
        warnings.append('Transcript contains Devanagari script despite the English ASR setting. Verify the spoken language and wording before relying on the summary.')
    # A retry can change clusters, timing or row count. Never apply names from
    # an older transcript to different speech; retain the old review for recovery.
    transcript_path = folder / 'transcript.json'
    review_path = folder / 'review.json'
    if review_path.exists() and (not transcript_path.exists() or read(transcript_path).get('rows') != rows):
        review_path.replace(folder / f'review_before_retry_{time.time_ns()}.json')
    write(transcript_path, {'rows': rows, 'warnings': warnings, 'transcription_options':options})
    stage(folder, 'review', 'Review speakers, then build report')


def validate_review(original, submitted, duration):
    if not isinstance(submitted, dict) or not isinstance(submitted.get('rows'), list):
        raise ValueError('A transcript review is required')
    if len(submitted['rows']) != len(original['rows']):
        raise ValueError('Keep all transcript rows; clear unwanted text instead of deleting rows')
    clean = []
    for baseline, row in zip(original['rows'], submitted['rows']):
        if not isinstance(row, dict) or row.get('id') != baseline['id']:
            raise ValueError('Transcript row order changed')
        name, text = row.get('name', ''), row.get('text', '')
        if not isinstance(name, str) or len(name) > 100 or not isinstance(text, str) or len(text) > 10000:
            raise ValueError('Invalid speaker name or transcript text')
        clean.append({**baseline, 'name': name.strip(), 'text': text.strip()})
    regions = submitted.get('regions', [])
    if not isinstance(regions, list) or len(regions) > 24:
        raise ValueError('Too many face regions')
    names = {row['name'] for row in clean if row['name'] and row['text']}
    for region in regions:
        if not isinstance(region, dict) or not isinstance(region.get('name'), str) or region.get('name') not in names or region.get('confirmed') is not True:
            raise ValueError('Face region must use a reviewed speaker name and confirmed stable layout')
        box = region.get('box', [])
        if not isinstance(box, (list, tuple)) or len(box) != 4 or any(type(v) not in (float, int) or not 0 <= v <= 1 for v in box):
            raise ValueError('Invalid face region')
        x, y, w, h = box
        if w < .02 or h < .02 or x + w > 1.001 or y + h > 1.001:
            raise ValueError('Face region lies outside the image')
        if any(type(region.get(k)) not in (int, float) for k in ('start', 'end')) or not 0 <= region['start'] < region['end'] <= duration:
            raise ValueError('Invalid face region interval')
        region['start'], region['end'] = float(region['start']), float(region['end'])
    for i, a in enumerate(regions):
        for b in regions[i+1:]:
            if min(a['end'], b['end']) <= max(a['start'], b['start']):
                continue
            ax, ay, aw, ah = a['box']
            bx, by, bw, bh = b['box']
            overlap = max(0, min(ax+aw, bx+bw)-max(ax,bx)) * max(0, min(ay+ah, by+bh)-max(ay,by))
            if a['name'] == b['name'] or overlap > .2 * min(aw*ah, bw*bh):
                raise ValueError('Conflicting face regions: use one non-overlapping tile per person and time interval')
    if submitted.get('require_faces'):
        if not names:
            raise ValueError('Review speaker names first so their voices can be associated with confirmed face tiles')
        missing = names - {r['name'] for r in regions}
        if missing:
            raise ValueError('Confirm a face tile for: ' + ', '.join(sorted(missing)) + '. For an audio-only report, turn off Include face association.')
    return {'rows': clean, 'regions': regions, 'require_faces':bool(submitted.get('require_faces')),
            'warnings': original.get('warnings', [])}


def visual(folder, manifest, review):
    """Only user-confirmed named tile regions; no biometric identity inference."""
    if not review.get('regions'):
        return {}, {}
    import cv2
    from vision_runtime import load_mediapipe
    mp = load_mediapipe()
    from engagement import _get_landmarker, _yaw_pitch_from_matrix
    cv2.setNumThreads(1)
    detector = _get_landmarker()
    series, attempted = {}, {}
    for frame in manifest['frames']:
        regions = [r for r in review['regions'] if r['start'] <= frame['time'] < r['end']]
        if not regions:
            continue
        pixels = cv2.imread(str(folder / frame['path']))
        if pixels is None:
            continue
        height, width = pixels.shape[:2]
        seen = set()
        for region in regions:
            name = region['name']
            if name in seen:
                continue
            seen.add(name)
            attempted[name] = attempted.get(name, 0) + 1
            x, y, w, h = region['box']
            crop = pixels[int(y*height):int((y+h)*height), int(x*width):int((x+w)*width)]
            result = detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)))
            matrices = result.facial_transformation_matrixes or []
            if len(matrices) != 1:
                continue
            yaw, pitch = _yaw_pitch_from_matrix(matrices[0])
            series.setdefault(name, []).append({'timestamp': frame['time'], 'yaw': float(yaw), 'pitch': float(pitch),
                'engaged': bool(abs(yaw) <= 25 and abs(pitch) <= 20), 'frame_path': frame['path'],
                'box': region['box'], 'identity_source': 'human_confirmed_tile'})
    # Denominator is ALL scheduled session samples, including outside confirmed regions.
    expected = max(1, len(manifest['frames']), int(manifest['duration'] / 2))
    return series, {name: round(100 * len(series.get(name, [])) / expected, 1) for name in attempted}


def face_links(rows, observations, regions):
    """Join reviewed speech and observed faces by explicit identity AND time."""
    links = []
    for row in rows:
        name = row.get('name') or None
        matching = [o for o in observations.get(name, []) if row['start'] <= o['timestamp'] <= row['end']]
        confirmed = [r for r in regions if r['name'] == name and r['start'] <= row['start'] and row['end'] <= r['end']]
        links.append({'utterance_id': row['id'], 'name': name, 'start':row['start'], 'end':row['end'],
            'identity_source':'human_confirmed_name_and_tile' if confirmed else None,
            'status':'linked' if confirmed and matching else 'confirmed_tile_no_sample_in_turn' if confirmed else 'unavailable',
            'frame_paths':[o['frame_path'] for o in matching] if confirmed else [],
            'face_sample_count':len(matching) if confirmed else 0})
    return links


def report(folder, extractor=None):
    from build_report import build_report
    from interruptions import summarize as overlap_counts
    from report_generator import generate_report
    from combined import extract_all, CombinedResult, PROMPT_TEMPLATE
    manifest = read(folder / 'manifest.json')
    original = read(folder / 'transcript.json')
    review = validate_review(original, read(folder / 'review.json'), manifest['duration'])
    rows = [{**r, 'speaker': r['name'] or 'UNKNOWN_' + r['speaker']} for r in review['rows'] if r['text']]
    if not rows:
        raise ValueError('There is no retained speech to report')
    transcript = '\n'.join(f'[{r["start"]:.2f}–{r["end"]:.2f}s] {r["speaker"]}: {r["text"]}' for r in rows)
    warnings = review['warnings'] + ['Names and tile regions come from supplied review labels; automatic name attribution and verified transcript wording are not claimed.',
        'Head orientation is an observable visual proxy, not a measurement of mental attention.',
        'Interruption counts are overlapping-turn candidates, not validated social interruptions. Speaking time uses approximate ASR spans.',
        'Microphone echo may duplicate remote speech. Review both tracks and clear duplicated transcript rows.']
    stage(folder, 'analysing', 'Building summary, decisions and tasks')
    cache = folder / ('extraction_' + hashlib.sha256((PROMPT_TEMPLATE + transcript).encode()).hexdigest() + '.json')
    extracted = CombinedResult.model_validate(read(cache)) if cache.exists() else (extractor or extract_all)(transcript)
    if extracted is None:
        raise RuntimeError('Summary service failed. Transcript is saved; retry Build report.')
    write(cache, extracted.model_dump())
    stage(folder, 'analysing', 'Analyzing confirmed face regions')
    try:
        observations, coverage = visual(folder, manifest, review)
    except Exception as exc:
        observations, coverage = {}, {}
        warnings.append('Visual analysis unavailable: ' + type(exc).__name__)
    if not observations:
        warnings.append('No confirmed usable face observations; per-person visual engagement is unavailable.')
    if any(not r['name'] for r in review['rows'] if r['text']):
        warnings.append('Some voices remain unnamed; speaker clusters can merge or split real people.')
    output = ROOT / 'reports' / ('desktop_' + folder.name)
    output.mkdir(parents=True, exist_ok=True)
    links = face_links(rows, observations, review['regions'])
    value = build_report(transcript, rows, overlap_counts(rows), [], speaker_names={r['speaker']:r['speaker'] for r in rows},
        duration_seconds=manifest['duration'], summary=extracted.summary, decisions=extracted.decisions,
        action_items=[item.model_dump() for item in extracted.action_items], pending_topics=extracted.pending_topics,
        engagement_by_person=observations, video_coverage=coverage, analysis_warnings=warnings)
    from claim_evidence import attach_claim_evidence
    attach_claim_evidence(value, extracted)
    value.face_associations = [{'name': name, 'identity_source':('Supplied name and reviewed tile' if any(r['name'] == name for r in review['regions']) else 'No confirmed face tile'),
        'face_samples':len(observations.get(name, [])), 'coverage_pct':coverage.get(name),
        'linked_turns':sum(link['name'] == name and link['status'] == 'linked' for link in links),
        'status':'observed' if observations.get(name) else 'unavailable'}
        for name in sorted({r['name'] for r in rows if r['name']})]
    from review_frames import attach_review_frames
    attach_review_frames(value, folder, observations)
    generate_report(value, observations, str(output))
    write(output / 'review_evidence.json', review)
    write(output / 'face_association.json', {'links':links, 'people':value.face_associations,
        'note':'Identity is manually confirmed, not automatic face or voice recognition. Sparse frames may miss short speech turns.'})
    write(output / 'engagement.json', observations)
    stage(folder, 'done', 'Report ready', report_url='/report/desktop_' + folder.name)
    return value


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('operation', choices=['record', 'transcribe', 'report'])
    parser.add_argument('folder', type=Path)
    args = parser.parse_args()
    try:
        {'record': record, 'transcribe': transcribe, 'report': report}[args.operation](args.folder)
    except Exception as exc:
        stage(args.folder, 'failed', 'Work stopped; saved files retained', error=f'{type(exc).__name__}: {exc}')
        raise

"""Local-only listening/transcription artifacts for a recorded capture."""
import json
import sys
import wave
from pathlib import Path


def main(folder):
    import numpy as np
    import torch
    import whisper
    torch.set_num_threads(4)
    folder = Path(folder)
    manifest = json.loads((folder / 'manifest.json').read_text(encoding='utf-8'))
    output = folder / 'local_review'
    output.mkdir(exist_ok=True)
    epoch, finish = manifest['started_at_ms'], manifest['ended_at_ms']
    events = [json.loads(line) for line in (folder / 'events.jsonl').read_text(encoding='utf-8').splitlines()]
    model = whisper.load_model('base.en', device='cpu')
    rows = []
    signals = []
    for track in manifest['tracks']:
        if track['health'] != 'nonzero_audio':
            continue
        with wave.open(str(folder / track['path'])) as source:
            rate = source.getframerate()
            start = max(0, round((epoch - track['start_ms']) * rate / 1000))
            end = min(source.getnframes(), round((finish - track['start_ms']) * rate / 1000))
            source.setpos(start)
            pcm = source.readframes(max(0, end - start))
        clip = output / track['path']
        with wave.open(str(clip), 'wb') as dest:
            dest.setparams((1, 2, rate, 0, 'NONE', 'not compressed'))
            dest.writeframes(pcm)
        received_ms = 0
        for event in events:
            if event['event'] == 'chunk' and event['track_id'] == track['track_id']:
                a = event['start_ms']
                b = a + event['sample_count'] / event['sample_rate'] * 1000
                received_ms += max(0, min(finish, b) - max(epoch, a))
        print(f'Locally transcribing {track["label"]} with cached Whisper base.en...', flush=True)
        result = model.transcribe(str(clip), fp16=False, language='en', condition_on_previous_text=False)
        (output / f'{track["label"]}.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
        (output / f'{track["label"]}.txt').write_text(result['text'].strip(), encoding='utf-8')
        signals.append(np.frombuffer(pcm, dtype='<i2').astype(float))
        row = {'track': track['label'], 'output_slot': track.get('output_slot'),
               'recording_interval_received_pct': round(100 * received_ms / max(1, finish - epoch), 2),
               'text': result['text'].strip(), 'identity_verified': False}
        rows.append(row)
        print(json.dumps(row), flush=True)
    correlation = None
    if len(signals) == 2:
        length = min(map(len, signals))
        if length and all(s[:length].std() > 0 for s in signals):
            correlation = float(np.corrcoef(signals[0][:length], signals[1][:length])[0, 1])
    summary = {'model': 'local Whisper base.en; diagnostic transcription, not manually scored',
               'tracks': rows, 'waveform_correlation': correlation, 'cloud_uploads': False}
    (output / 'validation.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(f'Local review saved to {output}', flush=True)


if __name__ == '__main__':
    main(sys.argv[1])

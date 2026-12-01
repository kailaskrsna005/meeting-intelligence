"""Measured hosted diarization on the existing AMI first-three-minute fixture."""
import json
import sys
import time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'audio'), str(ROOT / 'app')]
from desktop_pipeline import read, write
from transcribe_assemblyai import transcribe_assemblyai
from ami_ground_truth import load_ground_truth

out = ROOT / 'reports/presentation_validation_2026-10-13'
out.mkdir(parents=True, exist_ok=True)
source = ROOT / 'data/benchmarks/ES2002a/ES2002a.Mix-Headset.first3min.wav'
cache = out / 'ami_raw_asr.json'
started = time.monotonic()
cached = cache.exists()
result = read(cache) if cached else transcribe_assemblyai(source, diarize=True, job_path=out/'ami_job.json', timeout_seconds=300)
write(cache, result)
elapsed = time.monotonic() - started
from pyannote.core import Annotation, Segment, Timeline
from pyannote.metrics.diarization import DiarizationErrorRate
reference_rows = load_ground_truth(str(source.parent/'annotations'), 'ES2002a', max_end=180)
def annotation(rows):
    value = Annotation()
    for i, row in enumerate(rows):
        if row['end'] > row['start']:
            value[Segment(row['start'], row['end']), str(i)] = row['speaker']
    return value
reference, hypothesis = annotation(reference_rows), annotation(result['segments'])
metric = DiarizationErrorRate(collar=0, skip_overlap=False)
scored_start = min(r['start'] for r in reference_rows)
detail = metric(reference, hypothesis, uem=Timeline([Segment(scored_start,180)]), detailed=True)
mapping = metric.optimal_mapping(reference, hypothesis)
summary = {'test':'AMI ES2002a first 180 seconds', 'provider':'AssemblyAI',
    'model_requested':result.get('model_requested'), 'model_used':result.get('model_used'),
    'cached':cached, 'provider_wall_seconds':round(elapsed,2),
    'reference_speakers':len(reference.labels()), 'predicted_speakers':len(hypothesis.labels()),
    'der_percent':round(100*detail['diarization error rate'],2),
    'seconds':{k:float(v) for k,v in detail.items() if k!='diarization error rate'},
    'collar_seconds':0, 'overlap_included':True, 'optimal_label_mapping':mapping,'scored_interval':[scored_start,180],
    'evaluation_note':'Raw automatic output. Unannotated opening chatter before the first manual turn is excluded. ASR segment spans compared to manual speech segments; segmentation and overlap errors count. No manual relabeling or speaker-count hint.',
    'acceptance_target_der_percent':20, 'accuracy_pass':bool(detail['diarization error rate']<=.20)}
write(out/'ami_metrics.json',summary)
write(out/'ami_reference.json',reference_rows)
(out/'ami_transcript.txt').write_text('\n'.join(f"[{r['start']:.2f}-{r['end']:.2f}] {r['speaker']}: {r['text']}" for r in result['segments']),encoding='utf-8')
print(json.dumps(summary,indent=2),flush=True)

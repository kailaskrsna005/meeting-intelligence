"""Score cached candidates against manual AMI segments, with identical grouping."""
import json
import re
import xml.etree.ElementTree as ET
from pathlib import Path
from pyannote.core import Annotation, Segment, Timeline
from pyannote.metrics.diarization import DiarizationErrorRate
from scipy.optimize import linear_sum_assignment
from ami_ground_truth import load_ground_truth

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'reports/accuracy_comparison_2026-10-14'

def annotation(rows):
    a = Annotation()
    for i, r in enumerate(rows):
        if r['end'] > r['start']:
            a[Segment(r['start'], r['end']), str(i)] = str(r.get('speaker', 'UNKNOWN'))
    return a

def main():
    reference_words=[]
    for path in sorted((ROOT/'data/benchmarks/ES2002a/annotations').glob('*.words.xml')):
        for word in ET.parse(path).getroot().findall('w'):
            if word.get('punc')=='true' or word.get('starttime') is None:continue
            if float(word.get('starttime'))<180:
                reference_words.append((float(word.get('starttime')),word.text or '',path.name.split('.')[1]))
    def tokens(text):
        return re.findall(r"[a-z0-9]+(?:'[a-z0-9]+)?",text.lower().replace('’',"'"))
    scored_start=50.163  # First manually annotated turn; opening chatter has no reference.
    ref_items=[(token,start,speaker) for start,text,speaker in sorted(reference_words) if start>=scored_start for token in tokens(text)]
    ref=[x[0] for x in ref_items]
    def edit_distance(a,b):
        row=list(range(len(b)+1))
        for i,x in enumerate(a,1):
            nxt=[i]
            for j,y in enumerate(b,1):
                nxt.append(min(row[j]+1,nxt[-1]+1,row[j-1]+(x!=y)))
            row=nxt
        return row[-1]
    reference=annotation(load_ground_truth(str(ROOT/'data/benchmarks/ES2002a/annotations'),'ES2002a',max_end=180))
    paths=[ROOT/'reports/presentation_validation_2026-10-13/ami_raw_asr.json', *OUT.glob('ami_*.json')]
    scores=[]
    for path in paths:
        value=json.loads(path.read_text(encoding='utf-8'))
        if not isinstance(value,dict) or 'segments' not in value:continue
        hyp=annotation(value['segments']).crop(Segment(scored_start,180),mode='intersection')
        metric=DiarizationErrorRate(collar=0,skip_overlap=False)
        detail=metric(reference,hyp,uem=Timeline([Segment(scored_start,180)]),detailed=True)
        hyp_words=tokens(' '.join(w['word'] for s in value['segments'] for w in s.get('words',[]) if scored_start<=w['start']<180))
        hyp_items=[(token,w['start'],str(s.get('speaker','UNKNOWN'))) for s in value['segments'] for w in s.get('words',[]) if scored_start<=w['start']<180 for token in tokens(w['word'])]
        # Independent lexical/timing anchors, one-to-one, excluding unmatched words.
        used=set(); pairs=[]
        for token,t,speaker in hyp_items:
            candidates=[(abs(t-rt),i,rs) for i,(rw,rt,rs) in enumerate(ref_items) if i not in used and rw==token and abs(t-rt)<=1]
            if candidates:
                _,i,rs=min(candidates); used.add(i); pairs.append((speaker,rs))
        labels=sorted({p[0] for p in pairs})
        # Rectangular assignment also handles a model inventing >4 clusters.
        matrix=[[sum(a==label and b==ref_label for a,b in pairs) for ref_label in 'ABCD'] for label in labels]
        best=0
        if matrix:
            ii,jj=linear_sum_assignment(matrix,maximize=True)
            best=sum(matrix[i][j] for i,j in zip(ii,jj))
        scores.append({'candidate':path.stem,'speakers':len(hyp.labels()),'der_percent':round(detail.pop('diarization error rate')*100,2),
            'wer_percent':round(edit_distance(ref,hyp_words)/len(ref)*100,2) if ref else None,
            'reference_words':len(ref), 'hypothesis_words':len(hyp_words),
            'matched_word_speaker_check':{'matched_words':len(pairs),'reference_word_coverage_percent':round(len(pairs)/len(ref)*100,2),
                'wrong_speaker_words':len(pairs)-best,'note':'Exact token within 1 second, one-to-one matching; best label permutation. Diagnostic only; excludes missed/mistranscribed words.'},
            'components_seconds':{k:round(float(v),3) for k,v in detail.items()},
            'label_mapping':metric.optimal_mapping(reference,hyp)})
    result={'fixture':'AMI ES2002a first 180 seconds','scored_interval':[scored_start,180],'reference_speakers':4,'collar':0,'overlap_included':True,
        'note':'Opening chatter before 50.163s is unannotated and excluded for ALL candidates. DER: ASR spans versus manual speech segments, including silence boundaries and overlap. WER: manual words sorted by start time; lowercase, punctuation removed, apostrophes retained; no number expansion or filler removal. Overlap ordering affects WER. known_count and verbatim candidates receive the true number of speakers (4); others do not.',
        'results':scores}
    (OUT/'ami_scores.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result,indent=2))

if __name__=='__main__':main()

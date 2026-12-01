"""Replay saved evidence without changing originals; --cloud refreshes text extraction only."""
import argparse
import hashlib
import json
import sys
from pathlib import Path
from collections import Counter

ROOT = Path(__file__).resolve().parents[1]
for directory in ('app','bot','llm','aggregator','output'):
    sys.path.insert(0,str(ROOT/directory))
from desktop_pipeline import read, visual, face_links, validate_review
from build_report import MeetingReport
from combined import CombinedResult, extract_all, verify_commitments
from claim_evidence import attach_claim_evidence
from report_generator import generate_report
from analyze_capture import analyze_capture

OUT = ROOT/'reports/identity_validation_2026-10-14'


def save(path, value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,indent=2,ensure_ascii=False),encoding='utf-8')


def main(cloud=False):
    OUT.mkdir(parents=True,exist_ok=True)
    results = []
    for suffix in ('1791913130','1791913340','1791913573'):
        folder = ROOT/'desktop_sessions'/('three_person_'+suffix)
        source = ROOT/'reports'/('desktop_'+folder.name)
        files = [folder/'manifest.json',folder/'review.json',folder/'transcript.json',source/'report.json']
        hashes = {str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
        review = validate_review(read(folder/'transcript.json'),read(folder/'review.json'),read(folder/'manifest.json')['duration'])
        observations, coverage = visual(folder,read(folder/'manifest.json'),review)
        links = face_links(review['rows'],observations,review['regions'])
        for link in links:
            assert all(any(o['frame_path']==path and link['start']<=o['timestamp']<=link['end']
                for o in observations.get(link['name'],[])) for path in link['frame_paths'])
        report = MeetingReport.model_validate(read(source/'report.json'))
        extraction_path = OUT/folder.name/'extraction.json'
        extraction = CombinedResult.model_validate(read(extraction_path)) if extraction_path.exists() else None
        if cloud and extraction is None:
            extraction = extract_all(report.transcript)
            if extraction is None:
                raise RuntimeError('Extraction failed; saved source preserved')
            save(extraction_path,extraction.model_dump())
            save(extraction_path.with_name('commitment_audit_complete.json'),{'policy':'v1'})
        elif cloud and not extraction_path.with_name('commitment_audit_complete.json').exists():
            extraction = verify_commitments(report.transcript, extraction)
            save(extraction_path,extraction.model_dump())
            save(extraction_path.with_name('commitment_audit_complete.json'),{'policy':'v1'})
        if extraction is not None:
            report.summary = extraction.summary
            report.decisions = extraction.decisions
            report.action_items = [item.model_dump() for item in extraction.action_items]
            report.pending_topics = extraction.pending_topics
        attach_claim_evidence(report,extraction)
        for person in report.face_associations:
            name = person['name']
            person.update(face_samples=len(observations.get(name,[])),coverage_pct=coverage.get(name),
                linked_turns=sum(l['name']==name and l['status']=='linked' for l in links))
        generate_report(report,observations,str(OUT/folder.name))
        save(OUT/folder.name/'face_links.json',links)
        save(OUT/folder.name/'engagement.json',observations)
        assert all(hashlib.sha256((ROOT/p).read_bytes()).hexdigest()==value for p,value in hashes.items())
        result = dict(session=folder.name,source_hashes=hashes,originals_unchanged=True,
            face_samples={k:len(v) for k,v in observations.items()},coverage=coverage,
            linked_turns=sum(l['status']=='linked' for l in links),turns=len(links),
            identity_basis='Previously reviewed names and time-scoped tiles; not automatic recognition',
            claim_status_counts=dict(Counter(e['status'] for e in report.claim_evidence)))
        result['withheld_claims'] = report.withheld_claims
        results.append(result)
        print(json.dumps(result,ensure_ascii=True),flush=True)
    folder = ROOT/'bot/_captures/1790512123_1f2e83'
    evidence = read(folder/'report/analysis_evidence.json')
    cached = {t['track']:t['transcription'] for t in evidence['tracks']}
    def transcribe(path):
        return cached[Path(path).stem]
    def extract(_):
        return CombinedResult(summary='Cached bot replay: no new extraction.',decisions=[],action_items=[],pending_topics=[])
    # First demonstrate honest abstention without manual labels, then known scoped labels.
    for mode,verification in [('automatic',None),('reviewed',folder/'local_review/speaker_verification.json')]:
        output = OUT/('bot_'+mode)
        analyze_capture(folder,output,transcriber=transcribe,extractor=extract,
            speaker_verification=verification,analyze_video=True)
        turns = read(output/'utterances.json')
        named = sum(not t['speaker'].startswith('UNKNOWN_') for t in turns)
        if mode=='automatic':
            assert named==0, 'Old capture lacks identity evidence; must abstain'
        else:
            assert named==len(turns)
        results.append(dict(session='bot_'+mode,turns=len(turns),named_turns=named,
            face_samples=0,note='Old capture has no named frames or captions; cannot validate live auto-mapping'))
    save(OUT/'results.json',dict(results=results,automatic_live_identity_verified=False,
        note='Offline checks validate plumbing/abstention, not real-world automatic name accuracy.'))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--cloud',action='store_true')
    main(parser.parse_args().cloud)

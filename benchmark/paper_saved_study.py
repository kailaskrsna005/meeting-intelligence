"""Offline saved-data experiments. No new cloud requests or source mutations.

The one-hour workload repeats saved media in accelerated processing time. Model
boundaries are replayed/stubbed explicitly; this is not a live one-hour meeting.
"""
import copy, hashlib, json, os, platform, shutil, socket, sys, threading, time, wave
from pathlib import Path
from unittest.mock import patch
import psutil

ROOT=Path(__file__).resolve().parents[1]
for folder in ('app','bot','audio','vision','aggregator','llm','output'):
    sys.path.insert(0,str(ROOT/folder))
OUT=ROOT/'reports/paper_saved_study_2026-10-18'
SRC=ROOT/'bot/_captures/1792060349_fc7af6'
CV=ROOT/'reports/cv_holdout_2026-10-18'
def read(p): return json.loads(Path(p).read_text(encoding='utf-8'))
def save(p,obj): Path(p).write_text(json.dumps(obj,indent=2,ensure_ascii=False),encoding='utf-8')
def digest(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def hashes(folder):return {str(p.relative_to(folder)):digest(p) for p in folder.rglob('*') if p.is_file()}

def measured(name,fn):
    process=psutil.Process();samples=[];stop=threading.Event()
    def sample():
        while not stop.is_set():
            samples.append(dict(t=time.perf_counter(),rss=process.memory_info().rss))
            stop.wait(.1)
    before=process.cpu_times();start=time.perf_counter();thread=threading.Thread(target=sample,daemon=True);thread.start()
    try:result=fn()
    finally:stop.set();thread.join()
    elapsed=time.perf_counter()-start;after=process.cpu_times();cpu=after.user+after.system-before.user-before.system
    metrics=dict(wall_seconds=round(elapsed,3),cpu_seconds=round(cpu,3),mean_cpu_one_core_pct=round(100*cpu/elapsed,2),
      mean_cpu_machine_pct=round(100*cpu/elapsed/psutil.cpu_count(),2),peak_sampled_rss_mb=round(max(s['rss'] for s in samples)/1024**2,2),samples=len(samples))
    save(OUT/f'{name}_resources.json',metrics);save(OUT/f'{name}.json',result)
    print(name,json.dumps(metrics),flush=True);return result

def saved_replay():
    from bot_manager import BotManager
    folder=OUT/'workspace/bot/_captures'/SRC.name
    shutil.copytree(SRC,folder)
    (folder/'report').rename(folder/'previous_report')
    m=BotManager(OUT/'workspace');m._analyze(folder,'deepgram')
    status=m.status();assert status['state']=='done',status
    return dict(status=status,scope='Production manager replay; cached ASR/extraction; no network. Source retains existing human speaker review.',
                outputs=[p.name for p in (folder/'report').iterdir() if p.is_file()])

def cv_comparison():
    samples=read(CV/'sample.json');preds={p['id']:p['result']['answers']['visible_orientation'] for p in read(CV/'predictions.json')}
    refs={p['id']:p['reference'] for p in read(CV/'reference_labels.json')['labels']}
    rows=[dict(id=s['id'],reference=refs[s['id']],**preds[s['id']]) for s in samples]
    accepted=[r for r in rows if r['choice'] in ('camera_facing','turned_away') and r['confidence']>=.8]
    from jev_analysis import analyze
    folder=OUT/'sparse';folder.mkdir();shutil.copy2(CV/'frame_01.jpg',folder/'face.jpg')
    result=analyze(folder,{'P1':[dict(timestamp=1,frame_path='face.jpg')]},180,
      classifier=lambda _:read(CV/'predictions.json')[0]['result'])
    assert result['participants']['P1']['camera_facing_pct'] is None
    return dict(n=len(rows),raw_agreement=sum(r['choice']==r['reference'] for r in rows),accepted=len(accepted),
      accepted_agreement=sum(r['choice']==r['reference'] for r in accepted),coverage_pct=100*len(accepted)/len(rows),
      sparse_180sec_one_frame=result['participants']['P1'],
      scope='Recomputed saved responses against existing AI-assisted labels; same-call diagnostic. Sparse case is a controlled fixture.',rows=rows)

def claim_guards():
    from combined import CombinedResult,CommitmentAudit,CommitmentCheck,verify_commitments
    candidate=CombinedResult.model_validate(read(SRC/'analysis_cache/extraction_f3d0de2046a1f8ac08837eb70017f10b5aac42d0118ce2c7a528250561766082.json'))
    transcript=(SRC/'report/transcript.txt').read_text(encoding='utf-8')
    audit=CommitmentAudit(checks=[CommitmentCheck(kind='action_item',index=i,supported=True,reason='Controlled positive audit fixture') for i in range(len(candidate.action_items))])
    with patch('combined.call_with_schema',return_value=audit):
        valid=verify_commitments(transcript,candidate)
        damaged=candidate.model_copy(deep=True)
        for c in damaged.evidence:c.quotes=['[0s] Nonexistent source line.']
        bad=verify_commitments(transcript,damaged)
    with patch('combined.call_with_schema',return_value=None):offline=verify_commitments(transcript,candidate)
    assert not bad.action_items and not offline.action_items
    return dict(saved_candidates=len(candidate.action_items),exact_source_retained=len(valid.action_items),
      corrupted_source_retained=len(bad.action_items),audit_unavailable_retained=len(offline.action_items),
      scope='Production citation/fail-closed logic on saved candidates with controlled audit responses; NOT a factuality or recall benchmark.')

def hour_audio():
    from analyze_capture import analyze_capture
    from combined import CombinedResult, transcript_chunks, verify_commitments
    import audioop
    folder=OUT/'hour_capture';folder.mkdir()
    evidence=read(SRC/'report/analysis_evidence.json');period=evidence['duration_seconds'];epoch=0
    tracks=[];transcriptions={};events=[]
    for i,tr in enumerate(evidence['tracks']):
        label=tr['track'];source=SRC/'report/analysis_audio'/f'{label}.wav'
        with wave.open(str(source),'rb') as w:
            pcm=w.readframes(w.getnframes());rate=w.getframerate();width=w.getsampwidth();channels=w.getnchannels()
        assert channels==1 and width==2
        pcm,_=audioop.ratecv(pcm,2,1,rate,16000,None)
        block_frames=len(pcm)//2;remaining=3600*16000
        with wave.open(str(folder/f'{label}.wav'),'wb') as w:
            w.setnchannels(1);w.setsampwidth(2);w.setframerate(16000)
            while remaining:
                n=min(remaining,block_frames);w.writeframesraw(pcm[:n*2]);remaining-=n
        tracks.append(dict(track_id=label,label=label,path=f'{label}.wav',health='nonzero_audio',start_ms=0,sample_rate=16000))
        events.append(dict(event='chunk',track_id=label,start_ms=0,sample_count=3600*16000,sample_rate=16000,rms=.1))
        segments=[];period_audio=block_frames/16000
        k=0
        while k*period_audio<3600:
            offset=k*period_audio
            for seg in tr['transcription']['segments']:
                seg=copy.deepcopy(seg)
                if seg['start']+offset>=3600:continue
                seg['start']+=offset;seg['end']=min(3600,seg['end']+offset)
                words=[]
                for word in seg.get('words',[]):
                    if word['start']+offset>=3600:continue
                    word['start']+=offset;word['end']=min(3600,word['end']+offset);words.append(word)
                if 'words' in seg:seg['words']=words
                segments.append(seg)
            k+=1
        transcriptions[label]=dict(segments=segments,backend='saved_response_replay')
    save(folder/'manifest.json',dict(started_at_ms=0,ended_at_ms=3600000,usable_audio=True,tracks=tracks,participants=[],video_frames=[],session_kind='saved_media_stress_replay'))
    (folder/'events.jsonl').write_text('\n'.join(json.dumps(e) for e in events),encoding='utf-8')
    # Metadata represents materialized replay files, not the original network reception.
    def extractor(text):
        (folder/'long_transcript.txt').write_text(text,encoding='utf-8')
        return CombinedResult(summary='Offline hour-long repeated-media stress replay. No new LLM inference was performed.',decisions=[],action_items=[],pending_topics=[])
    report=analyze_capture(folder,transcriber=lambda p:transcriptions[p.stem],extractor=extractor,analyze_video=False,
      additional_warnings=['STRESS REPLAY: repeated saved audio with replayed transcripts. No live meeting or fresh model inference.'])
    transcript=(folder/'long_transcript.txt').read_text(encoding='utf-8');chunks=transcript_chunks(transcript)
    assert ''.join(chunks)==transcript and all(len(c)<=18000 for c in chunks)
    turns=read(folder/'report/utterances.json')
    assert report.duration_seconds==3600 and all(0<=u['start']<u['end']<=3600 for u in turns)
    # Probe the production audit size guard using a real source line and an explicit test candidate.
    from combined import ClaimCitation, CommitmentAudit, CommitmentCheck
    candidate=CombinedResult(summary='',decisions=['Controlled size-limit probe'],action_items=[],pending_topics=[],evidence=[ClaimCitation(kind='decision',index=0,quotes=[transcript.splitlines()[0]])])
    audit=CommitmentAudit(checks=[CommitmentCheck(kind='decision',index=0,supported=True,reason='Fixture')])
    with patch('combined.call_with_schema',return_value=audit) as model:
        checked=verify_commitments(transcript,candidate);called=model.call_count
    return dict(duration_seconds=3600,audio_tracks=len(tracks),audio_sample_rate=16000,
      materialized_audio_bytes=sum((folder/t['path']).stat().st_size for t in tracks),transcript_chars=len(transcript),
      utterances=len(turns),last_utterance_end=max(u['end'] for u in turns),chunks=len(chunks),max_chunk_chars=max(map(len,chunks)),
      audit_probe_model_calls=called,audit_probe_retained=len(checked.decisions),audit_probe_withheld=[w.model_dump() for w in checked.withheld_claims],
      scope='3600 seconds of repeated saved audio, accelerated local processing; replayed ASR and explicit report extraction fixture. No new ASR/LLM inference, live capture or one-hour wall-clock soak.')

def hour_cv():
    from analyze_capture import visual_observations
    from jev_analysis import analyze
    folder=OUT/'hour_cv';folder.mkdir()
    sample=read(CV/'sample.json');preds={p['id']:p['result'] for p in read(CV/'predictions.json')}
    frames=[];participants=[dict(participant_id=f'P{i+1}',name=f'Participant {i+1}') for i in range(3)]
    for s in sample:shutil.copy2(CV/s['frame_path'],folder/s['frame_path'])
    for second in range(0,3600,2):
        for person in range(3):
            s=sample[person*8+(second//2)%8]
            frames.append(dict(timestamp_ms=second*1000,participant_id=f'P{person+1}',path=s['frame_path'],identity_source='meet_video_element_participant_id'))
    manifest=dict(ended_at_ms=3600000,participants=participants,video_frames=frames)
    diagnostics={};obs=visual_observations(folder,manifest,0,diagnostics)
    count=sum(map(len,obs.values()));assert count>0
    def cached_response(path):return preds[int(path.stem.split('_')[1])]
    jev=analyze(folder,obs,3600,classifier=cached_response)
    # For a fresh hour, force unique cache keys but return saved answers. JPEG trailing
    # bytes preserve visible pixels; this is a cache/request-budget test, not new images.
    fresh=OUT/'hour_cv_unique_cache';fresh.mkdir();unique={}
    for pid,items in obs.items():
        unique[pid]=[]
        for i,item in enumerate(items):
            path=f'{pid}_{i}_{Path(item["frame_path"]).stem}.jpg'
            (fresh/path).write_bytes((folder/item['frame_path']).read_bytes()+f'\nSTRESS-{pid}-{i}'.encode())
            unique[pid].append(dict(timestamp=item['timestamp'],frame_path=path))
    budget=analyze(fresh,unique,3600,classifier=lambda p:preds[int(p.stem.split('_')[-1])])
    return dict(duration_seconds=3600,input_frames=len(frames),unique_visual_contents=24,valid_pose_observations=count,
      diagnostics=diagnostics,cached_classifier_api_equivalent_calls=jev['api_calls'],
      cached_orientation={p:{k:v for k,v in r.items() if k!='samples'} for p,r in jev['participants'].items()},
      fresh_cache_request_budget=budget['api_calls'],fresh_cache_orientation={p:{k:v for k,v in r.items() if k!='samples'} for p,r in budget['participants'].items()},
      scope='Actual local face/pose inference on repeated saved crops. Identity metadata is constructed. Jev responses replayed, not fresh cloud inference. Unique-cache variant isolates the 120-request limit.')

def main():
    if OUT.exists():raise RuntimeError('Evidence directory already exists; choose a new run ID')
    OUT.mkdir();before=hashes(SRC);cv_before=hashes(CV)
    save(OUT/'environment.json',dict(python=sys.version,platform=platform.platform(),logical_cpus=psutil.cpu_count(),physical_cpus=psutil.cpu_count(logical=False),ram_gb=round(psutil.virtual_memory().total/1024**3,2),sampling_seconds=.1,resource_scope='Current offline benchmark process, includes in-process inference; excludes cloud compute.'))
    results={}
    with patch('socket.socket.connect',side_effect=RuntimeError('Paper experiment is offline')):
        for name,fn in [('saved_replay',saved_replay),('cv_comparison',cv_comparison),('claim_guards',claim_guards),('hour_audio',hour_audio),('hour_cv',hour_cv)]:
            results[name]=measured(name,fn)
    unchanged=before==hashes(SRC) and cv_before==hashes(CV);assert unchanged
    save(OUT/'source_hashes.json',dict(bot=before,cv=cv_before))
    save(OUT/'results.json',dict(source_unchanged=unchanged,tests=results))
    print('All saved-data experiments completed; source hashes unchanged',flush=True)
if __name__=='__main__':main()

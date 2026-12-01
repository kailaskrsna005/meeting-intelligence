"""Local 1 Hz resource monitor; never records media or sends data externally."""
import argparse
import csv
import json
import platform
import statistics
import time
from datetime import datetime, timezone
from pathlib import Path
import psutil
import requests

ROOT=Path(__file__).resolve().parents[1]
URL='http://127.0.0.1:5055'
def save(path,data):path.write_text(json.dumps(data,indent=2),encoding='utf-8')
def now():return datetime.now(timezone.utc).isoformat()
def stats(values):
    return {'mean':statistics.mean(values),'peak':max(values),'samples':len(values)} if values else None

def monitor(output,max_seconds):
    output.mkdir(parents=True,exist_ok=False)
    session=requests.Session();session.trust_env=False
    initial=session.get(URL+'/api/bot/status',timeout=3).json()
    if initial.get('state') in ('joining','recording','stopping','analysing'):
        raise RuntimeError('Start monitor before starting the meeting for a complete baseline')
    pid=next(c.pid for c in psutil.net_connections(kind='tcp') if c.status=='LISTEN' and c.laddr.port==5055)
    parent=psutil.Process(pid)
    cpu_count=psutil.cpu_count() or 1
    save(output/'environment.json',{'utc_started':now(),'platform':platform.platform(),
        'python':platform.python_version(),'logical_cpus':cpu_count,'physical_cpus':psutil.cpu_count(logical=False),
        'total_memory_bytes':psutil.virtual_memory().total,'server_pid':pid,'sample_interval_seconds':1,
        'method':'App CPU = summed user+system CPU-time deltas of server and descendants / wall interval; 100% means one logical CPU. Also divided by logical CPU count for machine-capacity %. App RSS sum can double-count shared pages. Whole-machine CPU includes human Meet browser and all other applications. Short-lived processes between samples may be missed. Timings are observed polling transitions, approximately one-second resolution, not internal stage instrumentation.'})
    previous={};rows=[];events=[];capture=None;last_phase=None;started=time.monotonic();last=started
    psutil.cpu_percent(None)
    fields=['utc','elapsed_s','phase','capture_id','stage','app_cpu_one_core_pct','app_cpu_machine_pct','app_rss_mb','machine_cpu_pct','machine_used_memory_mb','process_count','poll_error']
    terminal=False
    with (output/'samples.csv').open('w',newline='',encoding='utf-8') as file:
        writer=csv.DictWriter(file,fieldnames=fields);writer.writeheader()
        while time.monotonic()-started<max_seconds:
            tick=time.monotonic();dt=max(.001,tick-last);last=tick
            error=''
            try:status=session.get(URL+'/api/bot/status',timeout=3).json()
            except Exception as exc:status={};error=type(exc).__name__
            active=status.get('state') in ('joining','recording','stopping','analysing')
            if capture is None and active:capture=status.get('capture_id')
            elapsed=round(tick-started,3)
            phase=('baseline' if elapsed<10 else 'waiting') if capture is None else status.get('state','unreachable')
            if phase!=last_phase:
                events.append({'utc':now(),'elapsed_s':elapsed,'phase':phase,'stage':status.get('stage'),'capture_id':capture})
                save(output/'events.json',events);last_phase=phase;print(phase,flush=True)
            processes=[]
            try:processes=[parent]+parent.children(recursive=True)
            except psutil.Error:pass
            current={};delta=0;rss=0
            for process in processes:
                try:
                    key=(process.pid,process.create_time());cpu=process.cpu_times();total=cpu.user+cpu.system
                    current[key]=total;rss+=process.memory_info().rss
                    if key in previous:delta+=max(0,total-previous[key])
                except psutil.Error:continue
            previous=current
            row=dict(utc=now(),elapsed_s=elapsed,phase=phase,capture_id=capture or '',stage=status.get('stage',''),
                app_cpu_one_core_pct=round(100*delta/dt,3),app_cpu_machine_pct=round(100*delta/dt/cpu_count,3),
                app_rss_mb=round(rss/1048576,3),machine_cpu_pct=psutil.cpu_percent(None),
                machine_used_memory_mb=round(psutil.virtual_memory().used/1048576,3),process_count=len(current),poll_error=error)
            writer.writerow(row);file.flush();rows.append(row)
            save(output/'monitor_status.json',{'utc':now(),'phase':phase,'capture_id':capture,'samples':len(rows),'running':True})
            if capture and status.get('capture_id')==capture and phase in ('done','failed'):
                terminal=True;save(output/'final_app_status.json',status);break
            time.sleep(max(.01,1-(time.monotonic()-tick)))
    result={'capture_id':capture,'complete_terminal_observation':terminal,'phases':{},'events':events}
    for phase in dict.fromkeys(r['phase'] for r in rows):
        subset=[r for r in rows if r['phase']==phase and not r['poll_error']]
        result['phases'][phase]={metric:stats([r[metric] for r in subset[1:]]) for metric in ('app_cpu_one_core_pct','app_cpu_machine_pct','app_rss_mb','machine_cpu_pct')}
    analysis=next((e for e in events if e['phase']=='analysing'),None)
    ending=next((e for e in events if e['phase'] in ('done','failed')),None)
    result['observed_processing_seconds']=round(ending['elapsed_s']-analysis['elapsed_s'],3) if analysis and ending else None
    if capture:
        folder=ROOT/'bot/_captures'/capture
        if (folder/'manifest.json').exists():
            manifest=json.loads((folder/'manifest.json').read_text(encoding='utf-8'))
            result['recorded_duration_seconds']=((manifest.get('ended_at_ms') or 0)-(manifest.get('started_at_ms') or 0))/1000
            result['capture_directory']=str(folder)
        for filename in ('validation.json','report.json','analysis_evidence.json'):
            source=folder/'report'/filename
            if source.exists():(output/filename).write_bytes(source.read_bytes())
    save(output/'summary.json',result)
    save(output/'monitor_status.json',{'utc':now(),'running':False,'capture_id':capture,'terminal':terminal})
    print('Saved '+str(output/'summary.json'),flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,required=True);parser.add_argument('--max-seconds',type=int,default=3600)
    args=parser.parse_args();monitor(args.output,args.max_seconds)

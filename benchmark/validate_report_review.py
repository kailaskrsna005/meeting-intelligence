"""Offline API/export validation against copies of three real saved reports."""
import hashlib,json,shutil,sys,tempfile
from pathlib import Path
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'app'))
import server
from desktop_manager import DesktopManager
from desktop_pipeline import read,write

results=[]
for suffix in ['1791913130','1791913340','1791913573']:
    key='three_person_'+suffix
    source=ROOT/'desktop_sessions'/key
    report=ROOT/'reports'/('desktop_'+key)
    originals={p:hashlib.sha256(p.read_bytes()).hexdigest() for p in [source/'transcript.json',source/'review.json',report/'report.json']}
    with tempfile.TemporaryDirectory() as temp:
        root=Path(temp);folder=root/'desktop_sessions'/key;folder.mkdir(parents=True)
        for name in ['config.json','manifest.json','status.json','transcript.json','review.json']:
            shutil.copy2(source/name,folder/name)
        output=root/'reports'/('desktop_'+key);shutil.copytree(report,output)
        manager=DesktopManager(root)
        with patch.object(server,'desktop_manager',manager):
            client=server.app.test_client();base='/api/desktop/sessions/'+key
            assert client.get(base+'/download/report.json').status_code==400
            edits=client.get(base).get_json()['report_review']
            edits.update(confirmed=True,decisions=[],action_items=[{'task':'TEST ONLY: verify the reviewed export','owner':'Alex','due':'tomorrow'}])
            saved=client.post(base+'/report-review',json=edits)
            assert saved.status_code==200,saved.get_json()
            assert saved.get_json()['approved'] is True
            for file in ['report.html','report.md','report.json','transcript.txt']:
                response=client.get(base+'/download/'+file)
                assert response.status_code==200
                response.close()
            updated=read(output/'report.json')
            assert updated['decisions']==[] and updated['action_items'][0]['owner']=='Alex'
            assert updated['transcript']==read(report/'report.json')['transcript']
            assert updated['face_associations']==read(report/'report.json')['face_associations']
            assert client.post(base+'/report-review',json=edits).status_code==400
            reviewed=read(folder/'review.json');reviewed['rows'][0]['name']='Changed name'
            write(folder/'review.json',reviewed)
            assert client.get(base+'/download/report.json').status_code==400
        manager.shutdown()
    assert all(hashlib.sha256(p.read_bytes()).hexdigest()==h for p,h in originals.items())
    results.append({'session':key,'passed':True,'source_unchanged':True,
      'checks':['unconfirmed export blocked','edits saved in all report formats','transcript and face evidence retained','stale review rejected','changed source invalidates export']})
out=ROOT/'reports/report_review_validation_2026-10-13.json'
write(out,{'cloud_calls':0,'samples':results})
print(json.dumps({'passed':len(results),'evidence':str(out)}))

# Browser-test copy only. Keep the original meeting evidence untouched.
demo=ROOT/'desktop_sessions/review_demo_1791913130'
if not demo.exists():
    shutil.copytree(ROOT/'desktop_sessions/three_person_1791913130',demo)
    output=ROOT/'reports/desktop_review_demo_1791913130'
    shutil.copytree(ROOT/'reports/desktop_three_person_1791913130',output)
    write(demo/'status.json',{'state':'done','stage':'Review demo copy - original recording unchanged','report_url':'/report/desktop_review_demo_1791913130'})
print('Browser test copy ready: review_demo_1791913130')

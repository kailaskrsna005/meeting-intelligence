"""Fetch just the four word annotation files needed for the existing fixture."""
from pathlib import Path
import requests
import zipfile

ROOT=Path(__file__).resolve().parents[1]
folder=ROOT/'data/benchmarks/ES2002a/annotations'
archive=folder/'ami_public_manual_1.6.2.zip'
url='https://groups.inf.ed.ac.uk/ami/AMICorpusAnnotations/ami_public_manual_1.6.2.zip'
if not archive.exists():
    partial=archive.with_suffix('.download')
    with requests.get(url,stream=True,timeout=60) as response:
        response.raise_for_status()
        total=0
        with partial.open('wb') as output:
            for chunk in response.iter_content(1024*1024):
                total+=len(chunk)
                if total>150*1024*1024:raise RuntimeError('Annotation archive unexpectedly large')
                output.write(chunk)
    partial.replace(archive)
with zipfile.ZipFile(archive) as z:
    for speaker in 'ABCD':
        name=f'ES2002a.{speaker}.words.xml'
        matches=[n for n in z.namelist() if n.endswith('/words/'+name) or n=='words/'+name]
        if len(matches)!=1:raise RuntimeError('Expected annotation missing')
        (folder/name).write_bytes(z.read(matches[0]))
        print(name,flush=True)

import json
import sys
import tempfile
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'vision'))
from jev_analysis import analyze


class JevAnalysisTests(unittest.TestCase):
    def test_sparse_frame_caches_but_never_scores(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp);(p/'frame.jpg').write_bytes(b'fixture')
            sample={'a':[dict(timestamp=1,frame_path='frame.jpg')]}
            answer={'answers':{'visible_orientation':{'choice':'camera_facing','confidence':.96}}}
            result=analyze(p,sample,180,classifier=lambda _:answer)
            self.assertIsNone(result['participants']['a']['camera_facing_pct'])
            def forbidden(_):raise AssertionError('Cache must prevent repeat upload')
            cached=analyze(p,sample,180,classifier=forbidden)
            self.assertEqual(cached['api_calls'],0)
            self.assertEqual(cached['participants']['a']['classified_samples'],1)

    def test_person_scores_do_not_mix_and_uncertainty_abstains(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp);samples={}
            for pid in ['a','b']:
                samples[pid]=[]
                for i in range(5):
                    name=f'{pid}{i}.jpg';(p/name).write_text(name)
                    samples[pid].append(dict(timestamp=i*2,frame_path=name))
            def classify(path):
                return {'answers':{'visible_orientation':{'choice':'camera_facing' if path.name.startswith('a') else 'uncertain','confidence':.95}}}
            result=analyze(p,samples,20,classifier=classify)
            self.assertEqual(result['participants']['a']['camera_facing_pct'],100)
            self.assertIsNone(result['participants']['b']['camera_facing_pct'])

    def test_provider_failures_are_bounded(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp);(p/'f.jpg').write_bytes(b'x')
            def failed(_):raise RuntimeError('Unavailable')
            result=analyze(p,{'a':[dict(timestamp=i*2,frame_path='f.jpg') for i in range(10)]},60,classifier=failed)
            self.assertEqual(result['api_calls'],3)
            self.assertEqual(result['errors'],3)
            self.assertIsNone(result['participants']['a']['camera_facing_pct'])

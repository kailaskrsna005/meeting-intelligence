import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
import cv2
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'vision'))
from review_frames import attach_review_frames


class ReviewFramesTests(unittest.TestCase):
    def test_gallery_filters_uncertain_and_spacing_and_separates_people(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);cv2.imwrite(str(root/'face.jpg'),np.full((20,20,3),120,dtype=np.uint8))
            samples=[dict(timestamp=t,frame_path='face.jpg',label=label,confidence=c)
                     for t,label,c in [(1,'turned_away',.9),(2,'turned_away',.9),(8,'uncertain',.99),(9,'turned_away',.4),(12,'turned_away',.95)]]
            r=SimpleNamespace(face_associations=[dict(name='A',jev={'samples':samples}),dict(name='B',jev={'samples':[]})])
            attach_review_frames(r,root,{})
            self.assertEqual([x['timestamp'] for x in r.face_associations[0]['review_frames']],[1,12])
            self.assertTrue(r.face_associations[0]['review_frames'][0]['image'].startswith('data:image/jpeg;base64,'))
            self.assertEqual(r.face_associations[1]['review_frames'],[])

    def test_external_paths_are_not_embedded(self):
        with tempfile.TemporaryDirectory() as tmp:
            r=SimpleNamespace(face_associations=[dict(name='A')])
            attach_review_frames(r,Path(tmp),{'A':[dict(timestamp=1,frame_path='../outside.jpg',engaged=False)]})
            self.assertEqual(r.face_associations[0]['review_frames'],[])

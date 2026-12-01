import sys
import unittest
import numpy as np
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
for directory in ('bot', 'llm', 'aggregator', 'output', 'vision'):
    sys.path.insert(0, str(ROOT / directory))
from analyze_capture import source_for_word, visual_observations
from speaker_timeline import attribute_windows
from build_report import MeetingReport
from claim_evidence import attach_claim_evidence
from report_generator import generate_html, generate_markdown


class IdentityClaimGuards(unittest.TestCase):
    def test_insufficient_coverage_has_no_percentage_chart(self):
        from report_generator import _engagement_chart_png
        from build_report import ParticipantStats
        report = MeetingReport(duration_seconds=180, transcript='', participants=[ParticipantStats(
            name='Alice', participant_id='a', engagement_unavailable=True,
            video_coverage_pct=100/180)])
        observations = {'a':[dict(timestamp=1,engaged=True)]}
        self.assertIsNone(_engagement_chart_png(report, observations))
        html = generate_html(report, observations)
        self.assertIn('Back to dashboard', html)
        self.assertIn('Insufficient usable face coverage', html)

    def test_video_uses_valid_roster_source_and_sorts_observations(self):
        frames = [dict(participant_id=pid,timestamp_ms=t,path='fixture.jpg',identity_source=source)
            for pid,t,source in [('a',2000,'stream_metadata'),('a',1000,'stream_metadata'),
                ('stranger',1500,'stream_metadata'),('presenter',1500,'stream_metadata'),
                ('a',1500,'conflicting_video_identity')]]
        manifest = dict(video_frames=frames,ended_at_ms=3000,participants=[
            dict(participant_id='a',name='Alice'),dict(participant_id='presenter',name='Alice share',parent_id='a')])
        fake_mp = SimpleNamespace(Image=lambda **kw:kw,ImageFormat=SimpleNamespace(SRGB=1))
        detector = SimpleNamespace(detect=lambda _:SimpleNamespace(facial_transformation_matrixes=[1]))
        fake_engagement = SimpleNamespace(_get_landmarker=lambda:detector,
            _yaw_pitch_from_matrix=lambda _:(0,0),_smooth_track=lambda _:None,YAW_THRESHOLD=25,PITCH_THRESHOLD=20)
        with patch.dict(sys.modules, {'mediapipe':fake_mp,'engagement':fake_engagement}), \
                patch('cv2.imread',return_value=np.full((8,8,3),128,dtype=np.uint8)), patch('cv2.cvtColor',return_value=1):
            observations = visual_observations(Path('.'),manifest,0)
        self.assertEqual(list(observations),['a'])
        self.assertEqual([o['timestamp'] for o in observations['a']],[1,2])
        diagnostics = {}
        with patch.dict(sys.modules, {'mediapipe':fake_mp,'engagement':fake_engagement}), \
                patch('cv2.imread',return_value=np.zeros((8,8,3),dtype=np.uint8)), \
                patch.object(detector, 'detect', side_effect=AssertionError('Black frames must skip inference')):
            self.assertEqual(visual_observations(Path('.'),manifest,0,diagnostics), {})
        self.assertEqual(diagnostics['a']['black_frames'], 2)
        self.assertEqual(diagnostics['a']['accepted'], 0)

    def test_conflicting_source_cannot_use_highlight_fallback(self):
        events = [dict(event='speaker_activity', timestamp_ms=t, participant_id='a') for t in (0, 250)]
        chunks = {'t':[dict(start=0, end=.25, participant_id=None, rms=.2, identity_blocked=True)]}
        output, _ = attribute_windows(chunks, events, 0, {'a':{'name':'Alice'}})
        self.assertIsNone(output['t'][0]['participant_id'])
        self.assertIsNone(source_for_word(0, .25, output['t']))

    def test_unknown_and_presenting_sources_are_not_named(self):
        for user in ({}, {'name':'Alice','parent_id':'x'}, {'name':'Bot','is_self':True}):
            chunks = {'t':[dict(start=0,end=1,participant_id='a',rms=.2)]}
            out, _ = attribute_windows(chunks, [], 0, {'a':user})
            self.assertIsNone(source_for_word(0, 1, out['t']))

    def test_conflicted_fraction_blocks_otherwise_strong_word_match(self):
        self.assertIsNone(source_for_word(0,1,[dict(start=0,end=.95,participant_id='a'),
            dict(start=.95,end=1,participant_id=None,identity_blocked=True)]))

    def test_quotes_must_include_original_speaker_and_timestamp(self):
        line = '[1.00–2.00s] Alice: I will send the slides.'
        report = MeetingReport(duration_seconds=3, participants=[], transcript=line,
            decisions=['Send slides','Release tomorrow'], summary='Slides discussed.')
        extracted = SimpleNamespace(evidence=[
            dict(kind='decision',index=0,quotes=[line]),
            dict(kind='decision',index=1,quotes=[line.replace('Alice','Bob'),'I will send the slides.'])])
        attach_claim_evidence(report, extracted)
        self.assertEqual([x['status'] for x in report.claim_evidence],
            ['missing_source_unreviewed','source_located_unreviewed','missing_source_unreviewed'])
        for rendered in (generate_html(report), generate_markdown(report)):
            self.assertIn('not confirmed facts', rendered)
            self.assertIn('No validated citation', rendered)
            self.assertIn('Source located; unreviewed', rendered)
        self.assertEqual(report.findings_status, 'machine_generated_unreviewed')

    def test_reviewed_status_is_not_independent_truth_claim(self):
        report = MeetingReport(duration_seconds=1,participants=[],transcript='',findings_status='human_reviewed')
        self.assertIn('not independent verification', generate_markdown(report))


if __name__ == '__main__':
    unittest.main()

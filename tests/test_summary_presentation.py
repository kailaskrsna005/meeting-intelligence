import sys
import unittest
from pathlib import Path
sys.path[:0] = [str(Path(__file__).resolve().parents[1]/n) for n in ('llm','aggregator','output')]
from build_report import MeetingReport
from report_generator import generate_html

class SummaryPresentationTests(unittest.TestCase):
    def test_topic_paragraphs_escape_text_and_notes_are_collapsed(self):
        report=MeetingReport(duration_seconds=180,participants=[],transcript='Example',
            summary='Overview: Discussed <design>.\n\nDelivery: Friday was proposed.',
            analysis_warnings=['Missing camera samples'])
        html=generate_html(report,{})
        self.assertIn('<p>Overview: Discussed &lt;design&gt;.</p>',html)
        self.assertIn('<p>Delivery: Friday was proposed.</p>',html)
        self.assertNotIn('#fff8e1',html)
        start=html.index('<details class="analysis-details">')
        self.assertGreater(html.index('Missing camera samples'),start)
        self.assertIn('Draft report',html[:start])

if __name__=='__main__': unittest.main()

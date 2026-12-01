import sys
import unittest
from pathlib import Path
from unittest.mock import patch
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'llm'))
from combined import CombinedResult, CommitmentAudit, CommitmentCheck, ClaimCitation, extract_all, transcript_chunks, MAX_TRANSCRIPT_CHARS, verify_commitments


class LongExtractionTests(unittest.TestCase):
    def test_chunks_preserve_all_text_and_bound_large_lines(self):
        text = 'a' * 25000 + '\n' + ('Speaker: A task.\n' * 2500)
        chunks = transcript_chunks(text)
        self.assertEqual(''.join(chunks), text)
        self.assertTrue(all(len(c) <= MAX_TRANSCRIPT_CHARS for c in chunks))

    def test_later_decisions_reconcile_earlier_pending_topics(self):
        early = CombinedResult(summary='Discussed release.', decisions=[], action_items=[], pending_topics=['Release date'])
        late = CombinedResult(summary='Agreed Friday.', decisions=['Release Friday'], action_items=[], pending_topics=[])
        audit = CommitmentAudit(checks=[CommitmentCheck(kind='decision',index=0,supported=True,reason='Fixture')])
        with patch('combined.call_with_schema', side_effect=[early, late, late, audit]) as call:
            result = extract_all('a' * (MAX_TRANSCRIPT_CHARS + 100))
        self.assertEqual(result.pending_topics, [])
        self.assertIn('Release date', call.call_args_list[2].args[0])
        self.assertIn('Release Friday', call.call_args_list[2].args[0])

    def test_unsupported_commitment_and_failed_audit_are_withheld(self):
        result = CombinedResult(summary='Proposal',decisions=['Adopt freemium'],action_items=[],pending_topics=[])
        rejected = CommitmentAudit(checks=[CommitmentCheck(kind='decision',index=0,supported=False,reason='Clarification only')])
        for audit in (None,rejected):
            with patch('combined.call_with_schema',return_value=audit):
                checked = verify_commitments('So you want freemium? Yes.',result)
            self.assertEqual(checked.decisions,[])
            self.assertEqual(len(checked.withheld_claims),1)
            self.assertEqual(result.decisions,['Adopt freemium'])

    def test_accepted_commitment_needs_exact_citation_and_indices_remap(self):
        line = '[1-2s] Alice: We agreed to release Friday.'
        result = CombinedResult(summary='Release',decisions=['Adopt freemium','Release Friday'],
            action_items=[],pending_topics=[],evidence=[ClaimCitation(kind='decision',index=1,quotes=[line])])
        audit = CommitmentAudit(checks=[CommitmentCheck(kind='decision',index=i,supported=True,reason='Fixture') for i in (0,1)])
        with patch('combined.call_with_schema',return_value=audit):
            checked = verify_commitments(line,result)
        self.assertEqual(checked.decisions,['Release Friday'])
        self.assertEqual(checked.evidence[0].index,0)
        self.assertEqual(checked.withheld_claims[0].reason,'No exact source citation validated')

    def test_partial_failure_does_not_claim_complete_extraction(self):
        with patch('combined.call_with_schema', return_value=None):
            self.assertIsNone(extract_all('a' * (MAX_TRANSCRIPT_CHARS + 100)))


if __name__ == '__main__':
    unittest.main()

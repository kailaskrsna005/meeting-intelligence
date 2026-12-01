"""Check citations locally. A matching quote is evidence, not factual confirmation."""
import re


def normalized(text):
    return re.sub(r'\s+', ' ', text).strip()


def attach_claim_evidence(report, extracted=None):
    citations = getattr(extracted, 'evidence', []) if extracted is not None else []
    lines = {normalized(line): line for line in report.transcript.splitlines() if line.strip()}
    entries = [('summary', 0, report.summary)] if report.summary else []
    entries += [('decision', i, text) for i, text in enumerate(report.decisions)]
    entries += [('action_item', i, text) for i, text in enumerate(report.action_items)]
    entries += [('pending_topic', i, text) for i, text in enumerate(report.pending_topics)]
    report.findings_status = 'machine_generated_unreviewed'
    report.claim_evidence = []
    report.withheld_claims = [c.model_dump() if hasattr(c,'model_dump') else c
                             for c in getattr(extracted, 'withheld_claims', [])]
    for kind, index, claim in entries:
        quotes = []
        for citation in citations:
            value = citation.model_dump() if hasattr(citation, 'model_dump') else citation
            if value.get('kind') != kind or value.get('index') != index:
                continue
            for quote in value.get('quotes', []):
                source = lines.get(normalized(quote))
                if source and source not in quotes:
                    quotes.append(source)
        report.claim_evidence.append(dict(kind=kind, index=index, claim=claim,
            status='source_located_unreviewed' if quotes else 'missing_source_unreviewed', quotes=quotes))
    return report

"""Parses AMI Corpus manual annotations (NXT-XML) into plain speaker
turns for diarization evaluation.

Downloaded from https://groups.inf.ed.ac.uk/ami/AMICorpusAnnotations/
ami_public_manual_1.6.2.zip (CC BY 4.0, same license as the ES2002a
recording already in data/benchmarks/ -- see PROGRESS.md).

Only the segments/<meeting>.<speaker>.segments.xml files are needed --
each <segment> element already carries transcriber_start/transcriber_end
as direct attributes, so there's no need to resolve NITE's cross-file
word-level pointers (<nite:child href="...words.xml#...">) at all. That
turned out to make this much simpler than the general NXT-XML format
suggests: no word-level parsing, no cross-referencing, just a flat list
of timed segments per speaker file.
"""

import xml.etree.ElementTree as ET

SPEAKERS = ["A", "B", "C", "D"]


def parse_speaker_segments(xml_path: str, speaker_label: str) -> list[dict]:
    root = ET.parse(xml_path).getroot()
    return [
        {
            "speaker": speaker_label,
            "start": float(seg.attrib["transcriber_start"]),
            "end": float(seg.attrib["transcriber_end"]),
        }
        for seg in root.findall("segment")
    ]


def load_ground_truth(annotations_dir: str, meeting_id: str, max_end: float | None = None) -> list[dict]:
    """Returns [{"speaker": "A"/"B"/"C"/"D", "start": ..., "end": ...}, ...]
    across all 4 real speakers, sorted by start time. max_end: drop/clip
    segments beyond this timestamp -- for evaluating against a shorter
    slice (e.g. the first3min audio) instead of the full meeting."""
    all_segments = []
    for speaker in SPEAKERS:
        xml_path = f"{annotations_dir}/{meeting_id}.{speaker}.segments.xml"
        all_segments.extend(parse_speaker_segments(xml_path, speaker))

    if max_end is not None:
        clipped = []
        for seg in all_segments:
            if seg["start"] >= max_end:
                continue
            clipped.append({**seg, "end": min(seg["end"], max_end)})
        all_segments = clipped

    all_segments.sort(key=lambda s: s["start"])
    return all_segments


if __name__ == "__main__":
    segments = load_ground_truth("data/benchmarks/ES2002a/annotations", "ES2002a", max_end=180.0)
    print(f"{len(segments)} ground-truth segments in the first 3 minutes:\n")
    for s in segments[:15]:
        print(f"  [{s['start']:6.1f}s -> {s['end']:6.1f}s] speaker {s['speaker']}")
    print("  ...")
    speaking_time = {}
    for s in segments:
        speaking_time[s["speaker"]] = speaking_time.get(s["speaker"], 0.0) + (s["end"] - s["start"])
    print("\nSpeaking time per speaker:")
    for speaker, seconds in sorted(speaking_time.items()):
        print(f"  {speaker}: {seconds:.1f}s")

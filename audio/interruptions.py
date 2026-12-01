"""Interruption detection: pure logic on top of a diarization timeline.

No ML here -- a turn from speaker B counts as interrupting speaker A if it
starts before A's turn has ended and the speakers differ. That's it.
"""

from itertools import combinations


def find_interruptions(turns: list[dict]) -> list[dict]:
    """turns: list of {"speaker": str, "start": float, "end": float}.

    Returns a list of interruption events: each one records who was
    speaking, who cut in, and when.
    """
    events = []
    for a, b in combinations(sorted(turns, key=lambda t: t["start"]), 2):
        if a["speaker"] == b["speaker"]:
            continue
        # b starts while a is still talking -> b interrupted a
        if a["start"] <= b["start"] < a["end"]:
            events.append(
                {
                    "interrupted": a["speaker"],
                    "interrupter": b["speaker"],
                    "time": b["start"],
                }
            )
    return events


def summarize(turns: list[dict]) -> dict[str, dict]:
    """Per-speaker counts: interruptions made vs. received."""
    speakers = {t["speaker"] for t in turns}
    counts = {s: {"interruptions_made": 0, "interruptions_received": 0} for s in speakers}
    for event in find_interruptions(turns):
        counts[event["interrupter"]]["interruptions_made"] += 1
        counts[event["interrupted"]]["interruptions_received"] += 1
    return counts


if __name__ == "__main__":
    import sys

    sys.path.insert(0, "audio")
    from diarize import diarize

    path = sys.argv[1] if len(sys.argv) > 1 else "data/sample_meetings/sample_audio.mp4"
    turns = diarize(path)

    events = find_interruptions(turns)
    print("--- Interruption events ---\n")
    for e in events:
        print(f"[{e['time']:6.1f}s] {e['interrupter']} interrupted {e['interrupted']}")

    print("\n--- Per-speaker summary ---\n")
    for speaker, counts in summarize(turns).items():
        print(f"{speaker}: made {counts['interruptions_made']}, received {counts['interruptions_received']}")

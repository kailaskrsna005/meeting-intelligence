"""Read the meeting roster from a frame, using a vision model.

The problem this solves is one our geometric pipeline kept failing at,
in three different ways on the same recording:

  - A picture-in-picture window showed the same people a second time, so
    one participant became two identities ("two faces in a frame are two
    people" is a safe assumption right up until it isn't).
  - Figma's blue selection rectangles in the SHARED CONTENT looked like
    Meet's active-speaker border, producing 16 "tiles" for 4 people.
  - Participants with cameras off have no face at all, so they simply did
    not exist to a face-based pipeline -- including, on a real recording,
    the person actually presenting.

Every one of those is a question about what the SCREEN MEANS, not about
where pixels are. A vision model answers them directly: it knows an
inset window is the same meeting shown twice, that a coloured circle with
initials is a participant with their camera off, and that the label
"(Presenting)" names the presenter. It also reads the name under each
tile, which is the only route to real names for someone with no face.

DELIBERATELY NOT PER-FRAME. This runs a handful of times per meeting --
once per layout epoch -- and produces a ROSTER: who is here, what they
are called, whether their camera is on, who is presenting. Per-frame
measurement (head pose, who is currently speaking) stays with the
geometric pipeline, which is deterministic, free, and fast. The division
is: the model reads the layout, the CV measures the people.

HONEST LIMITS:
  - Non-deterministic. Two calls on the same frame can differ. Anything
    load-bearing should be cross-checked against the geometric pipeline
    rather than trusted outright.
  - Needs network and an API key. Falls back to returning nothing, and
    callers must work without a roster.
  - It reports what is VISIBLE. Participants not rendered on screen
    (paginated out of a large call) cannot be counted by looking.

STOPGAP, NOT A FIX: Gemini's free tier is 20 requests/DAY, shared with
the LLM chain, and a couple of rebuilds can exhaust it for the rest of
the day (see PROGRESS.md, 2026-09-22). When that happens, read_roster()
falls back once to OpenRouter's free-tier vision models
(_read_roster_via_openrouter) so work isn't blocked until midnight
Pacific. This is explicitly temporary: free OpenRouter models rotate
and several were themselves upstream-rate-limited the day this was
written, which is why several are tried in order rather than one.
"""

import base64
import sys
from pathlib import Path

import cv2
from pydantic import BaseModel

sys.path.insert(0, str(Path(__file__).parent.parent / "llm"))


class RosterParticipant(BaseModel):
    name: str | None = None          # as printed on their tile, if legible
    camera_on: bool
    is_presenting: bool = False
    # Rough tile position, so the roster can be matched to detected faces:
    # "top-left", "top-right", "bottom-left", "bottom-right", "left", "right", etc.
    position: str | None = None


class Roster(BaseModel):
    participants: list[RosterParticipant]
    screen_is_shared: bool
    # Set when the frame contains an inset/picture-in-picture copy of the
    # meeting. That is the thing that was silently doubling participants.
    has_picture_in_picture: bool = False
    notes: str | None = None


PROMPT = """You are looking at one frame from a screen recording of a video call.

Identify the PARTICIPANTS of the call. For each one, report:
- their name exactly as printed on their tile, or null if you cannot read it
- whether their camera is on (a live video image) or off (a coloured circle, \
initials, avatar or still image)
- whether they are presenting (the interface usually labels this)
- roughly where their tile sits

Rules that matter:
- Count each person ONCE. If the frame contains a small inset or \
picture-in-picture copy of the same call, the people in it are the SAME people \
as in the main view, not extra participants. Set has_picture_in_picture if you \
see such an inset.
- A participant with their camera off is still a participant. Include them.
- Faces that appear inside SHARED CONTENT (a document, a design file, a \
video being shown) are NOT participants. Ignore them.
- Report only what is visible in this frame.

Also report whether someone is sharing their screen."""


def _frame_to_jpeg_b64(frame, max_width: int = 1280) -> str:
    if frame.shape[1] > max_width:
        scale = max_width / frame.shape[1]
        frame = cv2.resize(frame, (max_width, int(frame.shape[0] * scale)),
                           interpolation=cv2.INTER_AREA)
    ok, buffer = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
    if not ok:
        raise RuntimeError("could not encode the frame")
    return base64.b64encode(buffer.tobytes()).decode("ascii")


class QuotaExhausted(Exception):
    """Daily request quota is gone. Distinct from a transient failure
    because retrying the SAME provider makes it strictly worse."""


# Tried in order; the loop moves on at the first non-200, since a free
# model can be upstream-rate-limited independently of your own quota.
# All confirmed to accept image input via OpenRouter's own model list
# (not from marketing copy -- that list has been wrong before). Only
# nex-agi/nex-n2.5-mini was actually reachable when this was tested
# (2026-09-22): gemma-4 routes through Google AI Studio -- the same
# upstream as the Gemini quota this exists to work around -- and
# qwen3.8-27b was independently rate-limited that same day. Free-tier
# availability rotates; re-check https://openrouter.ai/api/v1/models
# (filter for input_modalities containing "image" and id ending ":free")
# if this whole list ever goes dark.
OPENROUTER_VISION_MODELS = [
    "nex-agi/nex-n2.5-mini:free",
    "nex-agi/nex-n2.5-pro:free",
    "qwen/qwen3.8-27b:free",
]

_ROSTER_JSON_SHAPE = """Return ONLY a JSON object, no markdown code fences, matching exactly this shape:
{"participants": [{"name": string|null, "camera_on": bool, "is_presenting": bool, "position": string|null}], \
"screen_is_shared": bool, "has_picture_in_picture": bool, "notes": string|null}"""


def _read_roster_via_openrouter(frame) -> Roster | None:
    """Fallback used only when Gemini's own daily quota is gone (see
    QuotaExhausted) but a report still needs a roster today. See the
    module docstring's STOPGAP note -- this exists to not block a day's
    work behind a quota reset at midnight Pacific, not to replace Gemini.

    Every failure here (missing key, network error, a model that's
    itself rate-limited, a response that doesn't parse) is swallowed and
    moves on to the next model or returns None -- exactly like
    _read_roster_once, since a missing roster has always been survivable
    and this is already the fallback path.
    """
    import os

    import requests
    from dotenv import load_dotenv

    load_dotenv()
    api_key = os.environ.get("OPENROUTER_API_KEY")
    if not api_key:
        return None

    b64 = _frame_to_jpeg_b64(frame)
    for model in OPENROUTER_VISION_MODELS:
        try:
            response = requests.post(
                "https://openrouter.ai/api/v1/chat/completions",
                headers={
                    "Authorization": f"Bearer {api_key.strip()}",
                    "Content-Type": "application/json",
                },
                json={
                    "model": model,
                    "messages": [{
                        "role": "user",
                        "content": [
                            {"type": "text", "text": PROMPT + "\n\n" + _ROSTER_JSON_SHAPE},
                            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                        ],
                    }],
                    "response_format": {"type": "json_object"},
                    "temperature": 0.1,
                },
                timeout=30,
            )
            if response.status_code != 200:
                print(f"  [roster: OpenRouter {model} unavailable ({response.status_code}), trying next]")
                continue
            content = response.json()["choices"][0]["message"]["content"]
            return Roster.model_validate_json(content)
        except Exception as e:
            print(f"  [roster: OpenRouter {model} failed: {str(e)[:120]}]")
            continue
    print("  [roster: all OpenRouter fallback models unavailable -- continuing without a roster]")
    return None


def read_roster(frame, attempts: int = 2) -> Roster | None:
    """Ask the vision model who is in this frame. Returns None on any
    failure -- a missing roster must never stop the pipeline, which has
    always worked without one.

    Retries 503 "high demand", which is transient. Does NOT retry 429
    against Gemini itself: the free tier allows 20 requests PER DAY, so
    retrying a quota error spends the little that is left and still
    fails. Learned the expensive way -- a single report burned through
    the day's quota because five sampled frames each retried twice.
    Instead, a 429 falls back once to OpenRouter (see
    _read_roster_via_openrouter) so the day's work isn't blocked on
    Gemini's own reset."""
    import time

    for attempt in range(attempts):
        try:
            result = _read_roster_once(frame)
        except QuotaExhausted:
            return _read_roster_via_openrouter(frame)
        if result is not None:
            return result
        if attempt + 1 < attempts:
            time.sleep(1.5 * (attempt + 1))
    return None


def _read_roster_once(frame) -> Roster | None:
    try:
        import os

        from dotenv import load_dotenv
        from google import genai
        from google.genai import types as genai_types

        load_dotenv()
        api_key = os.environ.get("GEMINI_API_KEY")
        if not api_key:
            return None

        client = genai.Client(api_key=api_key.strip())
        response = client.models.generate_content(
            model="gemini-3-flash-preview",
            contents=[
                genai_types.Part.from_bytes(
                    data=base64.b64decode(_frame_to_jpeg_b64(frame)),
                    mime_type="image/jpeg",
                ),
                PROMPT,
            ],
            config=genai_types.GenerateContentConfig(
                temperature=0.1,
                response_mime_type="application/json",
                response_schema=Roster,
            ),
        )
        return Roster.model_validate_json(response.text)
    except Exception as e:
        text = str(e)
        if "RESOURCE_EXHAUSTED" in text or "429" in text:
            print("  [roster: daily Gemini quota exhausted -- skipping]")
            raise QuotaExhausted(text) from e
        print(f"  [roster unavailable: {text[:120]}]")
        return None


def _cache_path(video_path: str) -> Path:
    return Path(video_path).with_suffix(".roster.json")


def read_roster_from_video(
    video_path: str, timestamps: list[float] | None = None, use_cache: bool = True
) -> Roster | None:
    """Cached per recording. The roster of a finished meeting cannot
    change, so re-reading it on every rebuild spends a scarce daily quota
    (20 requests/day on the free tier) to recompute a constant. One
    recording was rebuilt three times in an afternoon, paying for the
    same answer each time."""
    cache = _cache_path(video_path)
    if use_cache and cache.exists():
        try:
            roster = Roster.model_validate_json(cache.read_text(encoding="utf-8"))
            print(f"      (roster from cache: {cache.name})")
            return roster
        except Exception:
            pass  # unreadable cache is not a reason to fail; just re-read

    roster = _read_roster_from_video_uncached(video_path, timestamps)
    if roster is not None:
        try:
            cache.write_text(roster.model_dump_json(indent=2), encoding="utf-8")
        except Exception:
            pass  # caching is an optimisation, never a requirement
    return roster


def _read_roster_from_video_uncached(video_path: str, timestamps: list[float] | None = None) -> Roster | None:
    """Sample a few frames and take the roster with the most participants.

    Several frames rather than one because a single frame can catch a
    transition, a menu covering a tile, or the moment before someone
    joins. Taking the largest roster is the right merge here: a
    participant seen in any frame was in the meeting, while one missed in
    a frame is simply a frame that did not show them.
    """
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    duration = total / fps if fps else 0

    if timestamps is None:
        # Spread across the meeting, avoiding the very start (people still
        # joining) and the very end (people leaving).
        # THREE samples, and we stop at the first good one. The free
        # tier allows 20 requests per day in total, shared with the LLM
        # chain -- so each extra frame is a meaningful fraction of a
        # day's budget, not a free improvement.
        timestamps = [duration * f for f in (0.4, 0.65, 0.2)] if duration else [0.0]

    best: Roster | None = None
    try:
        for timestamp in timestamps:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(timestamp * fps))
            ok, frame = cap.read()
            if not ok:
                continue
            roster = read_roster(frame)
            if roster and (best is None or len(roster.participants) > len(best.participants)):
                best = roster
            # Stop as soon as a frame yields a plausible roster. Sampling
            # more frames finds the occasional extra participant, but not
            # often enough to justify spending a scarce daily quota on
            # every meeting.
            if best and len(best.participants) >= 2:
                break
    except QuotaExhausted:
        pass  # keep whatever earlier frames produced
    finally:
        cap.release()
    return best


if __name__ == "__main__":
    path = sys.argv[1]
    print(f"Reading the roster from '{path}'...")
    roster = read_roster_from_video(path)
    if roster is None:
        raise SystemExit("no roster (no API key, or the call failed)")

    print(f"\nscreen shared: {roster.screen_is_shared}"
          f"   picture-in-picture present: {roster.has_picture_in_picture}")
    print(f"{len(roster.participants)} participant(s):\n")
    for p in roster.participants:
        bits = ["camera on" if p.camera_on else "camera OFF"]
        if p.is_presenting:
            bits.append("PRESENTING")
        if p.position:
            bits.append(p.position)
        print(f"  {p.name or '(name not legible)':22} {', '.join(bits)}")
    if roster.notes:
        print(f"\nnotes: {roster.notes}")


# ---------------------------------------------------------------------
# Matching roster names onto measured identities


def _reading_order_key(position: str | None, fallback: int) -> tuple:
    """Sort key approximating reading order from a coarse position label.

    The model returns things like "top right" or "centre left" rather
    than coordinates, so the only reliable structure is vertical band
    then horizontal band. Entries with no position sort last, in the
    order they were reported, rather than being dropped.
    """
    if not position:
        return (2, 2, fallback)
    text = position.lower()
    row = 0 if "top" in text else (2 if "bottom" in text else 1)
    if "left" in text:
        column = 0
    elif "right" in text:
        column = 2
    else:
        column = 1
    return (row, column, fallback)


def match_roster_to_people(
    roster: Roster,
    positions: dict[str, tuple[float, float]],
    frame_size: tuple[int, int],
    coverage: dict[str, float] | None = None,
) -> dict[str, str]:
    """Map measured person ids to real names. Returns {person_id: name}.

    Matching is by READING ORDER, not by comparing the model's position
    text to pixel coordinates. Two reasons, both observed: the model's
    positions are coarse and sometimes wrong (on a real frame it placed
    two different people at "top right"), while the RELATIVE arrangement
    of tiles is something it gets right. Ordering both lists the same way
    and pairing them uses the reliable part and discards the unreliable
    part.

    Refuses rather than guesses. Names are only assigned when the number
    of camera-on participants matches the number of measured faces --
    otherwise the pairing is ambiguous, and a wrong name on a row of
    attention statistics is far worse than no name at all. Participants
    with cameras off are never matched to a face, because they do not
    have one.
    """
    if not roster or not positions:
        return {}

    visible = [p for p in roster.participants if p.camera_on and p.name]
    if not visible:
        return {}

    # Face identity often produces MORE ids than there are people --
    # fragments from spurious detections, picture-in-picture copies, a
    # face inside shared content. Requiring an exact count match meant
    # names were almost never applied: a real run had 2 people on camera
    # and 4 person-ids, so it refused.
    #
    # Take the N best-covered faces instead, where N is the number of
    # people actually on camera. Coverage is the right ranking: a real
    # participant is visible for much of the meeting, a fragment is not.
    if coverage:
        ranked = sorted(positions, key=lambda pid: -coverage.get(pid, 0.0))
    else:
        ranked = list(positions)

    if len(ranked) < len(visible):
        # Fewer faces than people on camera -- we cannot tell which of
        # them we are looking at, so name none of them.
        return {}
    positions = {pid: positions[pid] for pid in ranked[: len(visible)]}

    width, height = frame_size
    if not width or not height:
        return {}

    visible.sort(key=lambda p: _reading_order_key(p.position, roster.participants.index(p)))

    def person_key(item):
        _person_id, (cx, cy) = item
        row = 0 if cy < height / 3 else (2 if cy > 2 * height / 3 else 1)
        column = 0 if cx < width / 3 else (2 if cx > 2 * width / 3 else 1)
        return (row, column, cx)

    ordered_people = sorted(positions.items(), key=person_key)
    return {person_id: participant.name
            for (person_id, _pos), participant in zip(ordered_people, visible)}

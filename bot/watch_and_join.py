"""Autonomous join: watches a known, recurring Meet link and joins on its
own the moment it goes live -- no prompting Claude, no manually running
meet_join.py by hand. Explicit user requirement (2026-09-22): "I can't
really keep prompting Claude to join the meet" while presenting.

WHY A KNOWN RECURRING LINK, not Calendar-based detection of arbitrary
meetings: decided scope for now (2026-09-23) -- the user reuses the same
Meet link, so polling one known URL is sufficient and needs no Google
Calendar API/OAuth setup. Calendar-based detection for genuinely new,
unknown meetings remains a stretch goal if there's time later (see
PROGRESS.md).

HOW "IS IT LIVE" GETS CHECKED: there is no lightweight status API for
this -- checking means actually attempting the real join flow via
meet_join.join_meeting(), which now raises a specific MeetingNotLive
exception (not a generic failure) when Meet shows its "You can't join
this video call" wall, i.e. nobody has started the meeting yet. The
watcher treats that as "try again later," and anything else as a real
problem worth logging loudly and backing off from -- not retrying at
the same pace, since a persistent real failure retried every 30s would
also look like automated abuse to Meet.

WHAT HAPPENS ONCE JOINED: runs track_capture.py's WebRTC hook for the
duration of the call (per-participant audio -- still silent as of
2026-09-23, see docs/BOT_AUDIO_CAPTURE_ISSUE.md; the watcher doesn't
depend on that being fixed to do its own job of joining unattended).
Detects the call ending by polling for the in-call "Leave call" control
disappearing, then goes back to watching for the next time the link
goes live.
"""

import argparse
import sys
import time
from pathlib import Path

from meet_join import MeetingNotLive, join_meeting, leave_meeting
from playwright.sync_api import TimeoutError as PlaywrightTimeoutError
from track_capture import install_capture_hook, stop_capture

# How often to check whether a not-yet-started meeting has gone live.
# Not aggressive: each check is a real (if quick) page load, and Meet's
# own abuse-prevention has already been observed reacting to rapid
# repeated join attempts against one room (see PROGRESS.md, 2026-09-23)
# -- this must read as occasional checking, not hammering.
POLL_INTERVAL_SECONDS = 30

# How often to check whether an ongoing call has ended.
IN_CALL_CHECK_INTERVAL_SECONDS = 20

# Safety cap so a missed "call ended" detection can't run forever.
MAX_CALL_DURATION_SECONDS = 3 * 60 * 60

# Backoff after a REAL failure (not just "not live yet"), so a
# persistent problem doesn't retry at the same rate as routine polling
# -- both because that wastes cycles on something that isn't fixing
# itself, and because rapid repeated attempts are exactly the pattern
# Meet's own abuse-prevention has reacted to before.
FAILURE_BACKOFF_SECONDS = 5 * 60


def _still_in_call(page) -> bool:
    try:
        page.get_by_role("button", name="Leave call", exact=False).wait_for(timeout=5000)
        return True
    except PlaywrightTimeoutError:
        return False
    except Exception:
        # The page itself may have navigated away or the context torn
        # down from Meet's side -- either way, not still in the call.
        return False


def _record_until_call_ends(playwright, context, page, capture) -> None:
    print(f"      [watch_and_join] recording to {capture.output_dir}")
    capture.started_at_ms = page.evaluate('Date.now()')
    started_at = time.monotonic()
    try:
        while time.monotonic() - started_at < MAX_CALL_DURATION_SECONDS:
            page.wait_for_timeout(IN_CALL_CHECK_INTERVAL_SECONDS * 1000)
            if not _still_in_call(page):
                print("      [watch_and_join] call appears to have ended")
                break
        else:
            print("      [watch_and_join] hit the max call duration safety cap -- leaving")
    finally:
        stop_capture(page, capture)


def watch(meet_url: str, headless: bool = False, analyze: bool = False) -> None:
    print(f"      [watch_and_join] watching {meet_url} -- checking every {POLL_INTERVAL_SECONDS}s")
    while True:
        output_dir = f"bot/_captures/{time.time_ns()}"
        hook, capture = install_capture_hook(output_dir)
        try:
            playwright, context, page = join_meeting(meet_url, headless=headless, pre_navigate_hook=hook)
        except MeetingNotLive:
            capture.close()
            print(f"      [watch_and_join] not live yet, rechecking in {POLL_INTERVAL_SECONDS}s")
            time.sleep(POLL_INTERVAL_SECONDS)
            continue
        except Exception as e:
            capture.close()
            print(f"      [watch_and_join] REAL join failure (not just 'not live'): {type(e).__name__}: {e}")
            print(f"      [watch_and_join] backing off {FAILURE_BACKOFF_SECONDS}s before retrying")
            time.sleep(FAILURE_BACKOFF_SECONDS)
            continue

        print("      [watch_and_join] joined -- recording until the call ends")
        try:
            _record_until_call_ends(playwright, context, page, capture)
        finally:
            leave_meeting(playwright, context)

        if analyze and any(t['nonzero_samples'] for t in capture.tracks.values()):
            try:
                from analyze_capture import analyze_capture
                analyze_capture(capture.output_dir)
            except Exception as exc:
                print(f"      [watch_and_join] report failed: {exc}; capture retained for retry")

        print(f"      [watch_and_join] back to watching -- checking every {POLL_INTERVAL_SECONDS}s")
        time.sleep(POLL_INTERVAL_SECONDS)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Watch a known, recurring Meet link and join automatically as soon as it "
        "goes live -- no manual prompting needed once this is running. Ctrl+C to stop watching."
    )
    parser.add_argument("meet_url", help="e.g. https://meet.google.com/abc-defg-hij")
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--analyze", action="store_true", help="Build the report after each meeting")
    args = parser.parse_args()

    try:
        watch(args.meet_url, headless=args.headless, analyze=args.analyze)
    except KeyboardInterrupt:
        print("\nStopped watching.")
        sys.exit(0)

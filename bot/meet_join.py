"""Open Meet for manual joining, then detect admission without clicking join controls.

Recording and report generation continue automatically after admission.
An optional chat notice must never be a prerequisite for recording.
"""

import argparse
import sys
import re
import time
from pathlib import Path

from playwright.sync_api import Page, TimeoutError as PlaywrightTimeoutError, sync_playwright

class MeetingNotLive(Exception):
    """The meeting hasn't been started by anyone yet (Meet's "You can't
    join this video call" wall). Distinct from every other join failure
    on purpose: a watcher polling a recurring link needs to tell "not
    live, try again later" (expected, routine) apart from "something is
    actually broken" (worth surfacing) -- treating both as the same
    generic RuntimeError would make a watcher either retry a broken join
    forever or alert on every ordinary poll before the meeting starts."""


PROFILE_DIR = Path(__file__).parent / "_bot_profile"
DISCLOSURE_MESSAGE = (
    "Hi! I'm an automated notetaker joining to record and transcribe this meeting. "
    "I'm not a person -- please let the host know if you'd rather I leave."
)
BOT_DISPLAY_NAME = "Meeting Notes Bot (recording)"

# How long to wait for a human to click "Admit" in the real Meet UI.
# Generous on purpose -- this is not something to time out aggressively
# on, since the whole point of guest-join is a human handles it.
ADMISSION_TIMEOUT_MS = 5 * 60 * 1000


def _screenshot_on_failure(page: Page, label: str) -> None:
    path = Path(__file__).parent / f"_failure_{label}.png"
    try:
        page.screenshot(path=str(path), timeout=3000)
        print(f"      [meet_join] saved a screenshot of the failure to {path}")
    except Exception:
        pass  # a failed screenshot must never mask the original error


def _visible(locator) -> bool:
    """A slow page probe is not proof of admission failure; retry within the outer deadline."""
    try:
        return locator.is_visible(timeout=1500)
    except PlaywrightTimeoutError:
        return False


def _is_admitted(page: Page) -> bool:
    # Leave-call alone also exists in the waiting room. Require an in-call
    # feature and exclude explicit pre-join/admission states first.
    for label in ('Ask to join', 'Join now'):
        if _visible(page.get_by_role('button', name=label, exact=True)):
            return False
    waiting = re.compile(r'asking to (?:join|be let in)|someone will let you in|please wait until.*host|waiting for.*(?:host|admi)', re.I)
    if _visible(page.get_by_text(waiting).first):
        return False
    in_call = re.compile(r'Chat with everyone|Chat with participants|In-call messages|Turn (?:on|off) captions', re.I)
    return (_visible(page.get_by_role('button', name=re.compile(r'Leave call', re.I)))
            and _visible(page.get_by_role('button', name=in_call).first))


def _wait_for_admission(page: Page, stop_requested=None) -> None:
    """Wait for the user to join and the host to admit; never press join."""
    print('      [meet_join] Click Ask to join / Join now in the browser; waiting for admission...', flush=True)
    deadline = time.monotonic() + ADMISSION_TIMEOUT_MS / 1000
    while True:
        if stop_requested and stop_requested():
            raise RuntimeError('Join cancelled by user')
        if _is_admitted(page):
            print('      [meet_join] admitted -- in the call', flush=True)
            return
        if time.monotonic() >= deadline:
            raise RuntimeError('Joining timed out. Click Ask to join in the bot browser and have the host admit it.')
        page.wait_for_timeout(500)


def _send_disclosure_message(page: Page, message: str) -> None:
    """Send a notice only when explicitly configured by the caller."""
    page.get_by_role("button", name="Chat with everyone", exact=False).click(timeout=10000)
    chat_input = page.get_by_role("textbox", name="Send a message", exact=False)
    chat_input.wait_for(timeout=10000)
    chat_input.fill(message)
    chat_input.press("Enter")
    print("      [meet_join] disclosure message sent")


def join_meeting(
    meet_url: str,
    display_name: str = BOT_DISPLAY_NAME,
    headless: bool = False,
    pre_navigate_hook=None,
    disclosure_message=None,
    stop_requested=None,
):
    """Opens `meet_url` for manual joining and waits for admission. Returns (playwright, context, page),
    all left OPEN and in the call. Callers MUST hold onto
    playwright/context and close them on exit (see leave_meeting) --
    Chrome does not close itself just because the driving Python
    process does.

    pre_navigate_hook(page): called on the fresh page BEFORE goto(), not
    after admission. This matters specifically for M2's WebRTC capture:
    Meet creates RTCPeerConnections (and starts receiving tracks from
    everyone already in the call) as soon as the page loads, well
    before our own join flow finishes -- installing the capture hook
    only after admission would silently miss every participant who was
    already there when the bot joined, catching only later joiners/
    renegotiations."""
    PROFILE_DIR.mkdir(parents=True, exist_ok=True)

    playwright = sync_playwright().start()
    context = playwright.chromium.launch_persistent_context(
        str(PROFILE_DIR),
        headless=headless,
        # channel="chrome": drive the system's real, already-installed
        # Chrome rather than Playwright's own bundled "Chrome for
        # Testing" build. Two independent reasons: that bundled build
        # hit a Windows side-by-side/manifest failure on this machine
        # that a fresh reinstall didn't fix (a real Chrome install
        # sidesteps it entirely), and a normal branded Chrome is less
        # distinguishable from an ordinary user's browser than a
        # "Testing" build is -- worth having either way, given Meet
        # already showed it can and does block automated-looking
        # clients (see the earlier remote-browser-tool block).
        channel="chrome",
        args=["--autoplay-policy=no-user-gesture-required"],
        # NOT --use-fake-device-for-media-stream / --use-fake-ui-for-
        # media-stream: tried first, and got the exact same "You can't
        # join this video call" wall a genuine browser on the same
        # machine, same network, same meeting code did NOT get seconds
        # later. Fake-media-stream flags are a well-known automation
        # signature and the most likely thing Google's bot detection
        # was reacting to. `permissions` alone is the legitimate,
        # supported way to pre-grant camera/mic access -- without a
        # real device, getUserMedia() simply reports none available,
        # which is a completely ordinary state for a real human joining
        # from a desktop with no webcam, not a bot signal.
        permissions=["camera", "microphone"],
        # Deliberately NOT --disable-blink-features=AutomationControlled
        # (which was here briefly, and WAS present during the first
        # successful join -- so that success does not yet isolate
        # whether the signed-in account alone was sufficient, only that
        # account+flag together worked). Removed on principle: that flag
        # exists specifically to suppress navigator.webdriver, a
        # bot-detection-evasion technique, and this project's chosen
        # position is to join as a real, distinct, signed-in account
        # rather than to fight Meet's automation detection directly.
        # FIRST THING NEXT SESSION: re-run the join WITHOUT this flag to
        # confirm the account switch alone is actually sufficient --
        # not yet verified in isolation.
    )
    page = context.new_page()
    try:
        if pre_navigate_hook is not None:
            pre_navigate_hook(page)
        print(f"      [meet_join] opening {meet_url}")
        page.goto(meet_url, wait_until="domcontentloaded")

        # Cheap, early check before spending any time on the rest of the
        # flow: a meeting nobody has started yet shows this exact wall
        # (confirmed on real attempts, 2026-09-23), not a name-entry
        # screen. Checking it explicitly, first, means a watcher's
        # routine "not live yet" poll doesn't have to wait out the full
        # 20s button-search timeout below just to learn that.
        try:
            page.get_by_text("You can't join this video call", exact=False).wait_for(timeout=3000)
            raise MeetingNotLive(f"{meet_url} has not been started by anyone yet")
        except PlaywrightTimeoutError:
            pass  # expected in the common case: the meeting IS live

        if stop_requested and stop_requested():
            raise RuntimeError('Join cancelled by user')
        # All pre-join controls belong to the user in the manual workflow.
        _wait_for_admission(page, stop_requested)
        page.wait_for_timeout(2000)  # keep capture callbacks running during UI settling
        if disclosure_message:
            try:
                _send_disclosure_message(page, disclosure_message)
            except Exception as exc:
                print(f"      [meet_join] optional notice not sent: {type(exc).__name__}", flush=True)
        return playwright, context, page
    except MeetingNotLive:
        # Routine, expected outcome for a watcher's poll -- no screenshot
        # (would otherwise accumulate one file per routine "not live
        # yet" check), just clean up and let the caller retry later.
        context.close()
        playwright.stop()
        raise
    except Exception:
        _screenshot_on_failure(page, label=f"join_{int(time.time())}")
        context.close()
        playwright.stop()
        raise


def leave_meeting(playwright, context) -> None:
    """Closes the browser and stops the Playwright driver. Without this,
    Chrome (and the bot's presence in the call, from Meet's side) stays
    open indefinitely after the Python process exits or is interrupted
    -- confirmed the hard way: an earlier run left an orphaned Chrome
    still sitting in a real call until it was killed by hand."""
    try:
        context.close()
    finally:
        playwright.stop()
    print("      [meet_join] left the call, browser closed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="M1: join a Google Meet call as a guest and post the disclosure message. "
        "Needs a REAL meeting to point at -- start one and pass its URL."
    )
    parser.add_argument("meet_url", help="e.g. https://meet.google.com/abc-defg-hij")
    parser.add_argument("--name", default=BOT_DISPLAY_NAME)
    parser.add_argument("--headless", action="store_true", help="Run without a visible window (harder to debug on a first run).")
    args = parser.parse_args()

    playwright, context, page = join_meeting(args.meet_url, display_name=args.name, headless=args.headless)
    print("\nJoined. Staying in the call -- press Ctrl+C to leave.")
    try:
        while True:
            page.wait_for_timeout(5000)
    except KeyboardInterrupt:
        print("\nLeaving.")
    finally:
        leave_meeting(playwright, context)
        sys.exit(0)

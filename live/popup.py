"""Opens the live transcript as a small standalone window.

Uses Chrome/Edge's `--app=` mode rather than a normal tab. That gives a
borderless window with no address bar, no tabs and its own taskbar entry
-- it reads as a small desktop app rather than a browser, which is the
point: this sits beside a meeting window while you are in the meeting.

Deliberately not a native GUI toolkit. The transcript view is already
HTML (it has to be -- it is also what the browser-based view uses), and
rendering the same thing twice in tkinter or Qt would mean maintaining
two versions of one view that must never disagree. Chrome's app mode
costs nothing and reuses the page we already have.

Falls back to the default browser, and then to simply printing the path,
because failing to open a window must never stop a meeting being
captured. The transcript file is written either way.
"""

import os
import shutil
import subprocess
import sys

WINDOW_WIDTH = 460
WINDOW_HEIGHT = 720

_CHROME_CANDIDATES = [
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
]


def _profile_dir() -> str:
    """Its own Chrome profile, so the popup window doesn't inherit or
    disturb the user's normal browsing session. Kept in temp rather than
    next to the page, since the page may now be an http:// URL."""
    import tempfile

    path = os.path.join(tempfile.gettempdir(), "meeting_analyzer_popup_profile")
    os.makedirs(path, exist_ok=True)
    return path


def _find_browser() -> str | None:
    for path in _CHROME_CANDIDATES:
        if os.path.exists(path):
            return path
    for name in ("chrome", "msedge", "chromium"):
        found = shutil.which(name)
        if found:
            return found
    return None


def open_transcript_window(
    page_path: str, width: int = WINDOW_WIDTH, height: int = WINDOW_HEIGHT, position: str = "right"
) -> bool:
    """Open `page_path` in a small app window. Returns True if a window
    was launched. Never raises -- the caller is in the middle of starting
    a meeting capture and must not be interrupted by a UI failure."""
    # Accepts either a local path or an http:// URL. The URL form is what
    # actually works: a file:// page cannot fetch() a file:// data file
    # (Chrome blocks it cross-origin), so the transcript is served over
    # localhost instead. See live/serve.py.
    if page_path.startswith("http://") or page_path.startswith("https://"):
        url = page_path
    else:
        page_path = os.path.abspath(page_path)
        if not os.path.exists(page_path):
            print(f"  [popup] page not found: {page_path}")
            return False
        url = "file:///" + page_path.replace("\\", "/")
    browser = _find_browser()

    if browser:
        # Park it near the right edge by default so it doesn't sit on top
        # of the meeting window. Falls back gracefully if the screen is
        # small -- the browser clamps the position itself.
        left = 1920 - width - 40 if position == "right" else 60
        args = [
            browser,
            f"--app={url}",
            f"--window-size={width},{height}",
            f"--window-position={max(left, 0)},80",
            # Its own profile dir, so this window doesn't inherit or
            # disturb the user's normal browser session/tabs.
            f"--user-data-dir={_profile_dir()}",
            "--no-first-run",
            "--no-default-browser-check",
        ]
        try:
            subprocess.Popen(args, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            return True
        except Exception as e:
            print(f"  [popup] could not launch app window ({e}); falling back to default browser")

    try:
        import webbrowser

        if webbrowser.open(url):
            return True
    except Exception as e:
        print(f"  [popup] could not open a browser ({e})")

    print(f"  [popup] open this file manually: {page_path}")
    return False


if __name__ == "__main__":
    target = sys.argv[1] if len(sys.argv) > 1 else "live/fast_lane_chat/chat.html"
    if not os.path.exists(target):
        from chat_view import write_chat_page

        write_chat_page(target)
        print(f"created {target}")
    print("opened" if open_transcript_window(target) else "could not open a window")

"""
Microsoft Teams — Browser Automation (Production)
====================================================
Joins a Teams meeting via the web client using Playwright.

Flow:
  1. Navigate to meeting URL
  2. Detect if Microsoft login is required → handle it or guide user
  3. Click "Continue on this browser" / "Join on the web"
  4. Handle pre-join lobby: set name, mute mic/cam, click Join
  5. Delegate unknown form fields to join_agent

Meeting End Detection:
  - "Call ended" / "Meeting has ended" banners
  - URL change away from Teams domain
  - "Rejoin" button appearing
  - Bot alone for 2 minutes (all others left)
  - 3-confirmation rule with 2-second gaps
  - 4-hour hard limit fallback

First Run:
  - Browser opens visibly → log into your Microsoft account manually
  - Session is saved to /session/ → all future runs are automatic
"""

import os
import time
import re
from playwright.sync_api import sync_playwright

SESSION_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'session')

# ── Detection Constants ──────────────────────────────────────
SILENCE_THRESHOLD = 180          # 3 minutes of silence
CONFIRMATION_REQUIRED = 3        # Must detect end 3 times in a row
CONFIRMATION_GAP = 2             # Seconds between confirmation checks
MAX_MEETING_DURATION = 4 * 3600  # 4 hours hard limit
CHECK_INTERVAL = 5               # Seconds between detection cycles
ALONE_TIMEOUT = 120              # 2 minutes alone → auto-exit

# ── Teams-specific selectors (multiple variants for resilience) ──
JOIN_BUTTON_SELECTORS = [
    # Current Teams web UI (2024-2026)
    '[data-tid="prejoin-join-button"]',
    'button[data-tid="prejoin-join-button"]',
    # Aria-label variants
    'button[aria-label="Join now"]',
    'button[aria-label="Join meeting"]',
    'button[aria-label="Join"]',
    # Text variants
    'button:has-text("Join now")',
    'button:has-text("Join meeting")',
    'button:has-text("Join")',
    # New Teams UI (2025)
    '[data-component="joinButton"]',
    'button[class*="join-button"]',
    'button[class*="joinButton"]',
    # Fallback: any button with "join" text
    'button:text-matches("join", "i")',
]

WEB_JOIN_SELECTORS = [
    'a:has-text("Continue on this browser")',
    'button:has-text("Continue on this browser")',
    'a:has-text("Join on the web instead")',
    'button:has-text("Join on the web instead")',
    'a:has-text("Join on the web")',
    'button:has-text("Join on the web")',
    # New Teams (2025)
    '[data-tid="joinOnWeb"]',
    'button[aria-label*="browser" i]',
    'a[href*="teams.microsoft.com"]:has-text("web")',
]

NAME_FIELD_SELECTORS = [
    # Pre-join name input
    '[data-tid="prejoin-display-name-input"]',
    'input[placeholder*="name" i]',
    'input[aria-label*="name" i]',
    'input[data-tid*="name" i]',
    # New Teams
    'input[placeholder*="Enter your name" i]',
    'input[id*="name" i]',
]

MIC_TOGGLE_SELECTORS = [
    '[data-tid="toggle-mute"]',
    '[data-tid="microphone-button"]',
    '[aria-label*="Microphone" i]',
    '[aria-label*="microphone" i]',
    'button[id*="microphone"]',
]

CAM_TOGGLE_SELECTORS = [
    '[data-tid="toggle-video"]',
    '[data-tid="camera-button"]',
    '[aria-label*="Camera" i]',
    '[aria-label*="camera" i]',
    'button[id*="camera"]',
]

# Login detection
LOGIN_INDICATORS = [
    'input[type="email"]',
    'input[name="loginfmt"]',
    '#i0116',  # Microsoft login email field ID
    'input[type="password"]',
    '#i0118',  # Microsoft password field ID
]


def _is_login_page(page) -> bool:
    """Check if we've landed on a Microsoft login page."""
    try:
        url = page.url
        if any(domain in url for domain in ['login.microsoftonline.com', 'login.live.com', 'account.microsoft.com']):
            return True
        for selector in LOGIN_INDICATORS:
            if page.locator(selector).is_visible(timeout=1000):
                return True
    except Exception:
        pass
    return False


def _emit(socketio, step, message, status='running'):
    """Helper to emit a status update if socketio is available."""
    if socketio:
        try:
            socketio.emit('status_update', {
                'step': step,
                'message': message,
                'status': status,
            })
        except Exception:
            pass
    print(f"[Teams] [{status.upper()}] {message}")


def join_meeting(meeting_url, socketio=None, bot_state=None, meeting_config=None):
    """
    Launch browser, navigate to Teams meeting URL, join via web client.
    Handles Microsoft login detection, pre-join lobby, and form filling.

    Args:
        meeting_url:    Full Teams meeting URL.
        socketio:       Flask-SocketIO instance for real-time UI updates.
        bot_state:      Shared bot state dict for cross-thread communication.
        meeting_config: Dict with user-supplied overrides (name, email, etc.)

    Returns:
        (browser_context, page, pw_context)
    """
    _emit(socketio, 'joining', 'Launching browser...', 'running')

    pw = sync_playwright().start()

    browser = pw.chromium.launch_persistent_context(
        user_data_dir=SESSION_DIR,
        headless=False,
        args=[
            '--use-fake-ui-for-media-stream',
            '--disable-blink-features=AutomationControlled',
            '--no-sandbox',
            '--disable-dev-shm-usage',
            '--disable-infobars',
            # Grant audio/video permissions automatically
            '--allow-running-insecure-content',
        ],
        ignore_default_args=['--enable-automation'],
        channel='chromium',
        # Grant camera/microphone permissions (we'll mute them after joining)
        permissions=['camera', 'microphone'],
    )

    page = browser.pages[0] if browser.pages else browser.new_page()

    # ── Navigate to meeting URL ──────────────────────────────
    _emit(socketio, 'joining', f'Navigating to Teams meeting...', 'running')
    try:
        page.goto(meeting_url, wait_until='domcontentloaded', timeout=60000)
    except Exception as e:
        print(f"[Teams] Navigation warning (continuing): {e}")

    page.wait_for_timeout(4000)

    # ── Detect Microsoft Login page ──────────────────────────
    if _is_login_page(page):
        _emit(socketio, 'joining',
              '⚠️ Microsoft login required. Please log in to your Teams account in the browser window. '
              'The bot will wait up to 3 minutes for you to complete login.',
              'running')
        print("[Teams] ⚠️  Login page detected — waiting for user to sign in...")

        # Wait up to 3 minutes for user to sign in and get redirected
        login_deadline = time.time() + 180
        while time.time() < login_deadline:
            if not _is_login_page(page):
                print("[Teams] Login complete — continuing...")
                _emit(socketio, 'joining', 'Login detected — continuing to meeting...', 'running')
                break
            time.sleep(3)
        else:
            print("[Teams] Warning: Login timeout — proceeding anyway")
            _emit(socketio, 'joining', 'Login timeout — attempting to proceed...', 'running')

        page.wait_for_timeout(3000)

    # ── Handle redirect: try re-navigating if on wrong page ─
    current_url = page.url
    if meeting_url not in current_url and 'teams' not in current_url.lower():
        print(f"[Teams] Re-navigating to meeting URL after login...")
        try:
            page.goto(meeting_url, wait_until='domcontentloaded', timeout=45000)
            page.wait_for_timeout(4000)
        except Exception as e:
            print(f"[Teams] Re-navigation warning: {e}")

    # ── Click "Continue on this browser" / "Join on the web" ─
    _emit(socketio, 'joining', 'Looking for web join option...', 'running')
    web_join_clicked = False
    for selector in WEB_JOIN_SELECTORS:
        try:
            btn = page.locator(selector).first
            if btn.is_visible(timeout=5000):
                btn.click()
                page.wait_for_timeout(4000)
                web_join_clicked = True
                print(f"[Teams] Clicked web join: {selector}")
                break
        except Exception:
            continue

    if not web_join_clicked:
        print("[Teams] No web-join button found — may already be in web client")

    page.wait_for_timeout(2000)

    # ── Fill Display Name in Pre-Join Lobby ─────────────────
    bot_name = (meeting_config or {}).get('name') or os.getenv('BOT_DISPLAY_NAME', 'Meeting Bot')

    for selector in NAME_FIELD_SELECTORS:
        try:
            field = page.locator(selector).first
            if field.is_visible(timeout=3000):
                current_val = field.input_value()
                if not current_val or current_val.strip() == '':
                    field.triple_click()
                    field.fill(bot_name)
                    print(f"[Teams] Set display name: {bot_name}")
                    break
                else:
                    print(f"[Teams] Name field already has value: {current_val}")
                    break
        except Exception:
            continue

    # ── Mute Microphone ──────────────────────────────────────
    for selector in MIC_TOGGLE_SELECTORS:
        try:
            btn = page.locator(selector).first
            if btn.is_visible(timeout=3000):
                aria = btn.get_attribute('aria-label') or ''
                aria_pressed = btn.get_attribute('aria-pressed') or ''
                # Only click if microphone is currently ON
                if ('mute' not in aria.lower() and 'off' not in aria.lower()) or aria_pressed == 'false':
                    btn.click()
                    page.wait_for_timeout(500)
                    print("[Teams] Microphone muted")
                else:
                    print("[Teams] Microphone already muted")
                break
        except Exception:
            continue

    # ── Turn Off Camera ──────────────────────────────────────
    for selector in CAM_TOGGLE_SELECTORS:
        try:
            btn = page.locator(selector).first
            if btn.is_visible(timeout=3000):
                aria = btn.get_attribute('aria-label') or ''
                aria_pressed = btn.get_attribute('aria-pressed') or ''
                # Only click if camera is currently ON
                if ('turn off' not in aria.lower() and 'off' not in aria.lower()) or aria_pressed == 'false':
                    btn.click()
                    page.wait_for_timeout(500)
                    print("[Teams] Camera turned off")
                else:
                    print("[Teams] Camera already off")
                break
        except Exception:
            continue

    # ── Run Join Agent (handles remaining form fields + join click) ──
    _emit(socketio, 'joining', 'Completing pre-join form and joining...', 'running')
    try:
        import join_agent
        agent_result = join_agent.run(
            page,
            platform='teams',
            meeting_config=meeting_config,
            socketio=socketio,
            bot_state=bot_state,
            session_id=f'teams_{id(page)}',
        )

        if agent_result.get('aborted'):
            print(f"[Teams] Join agent aborted: {agent_result.get('abort_reason')}")
            # Try clicking join button directly as fallback
            _try_click_join(page)
            return browser, page, pw

    except Exception as e:
        print(f"[Teams] Join agent error: {e} — trying direct join button click")
        _try_click_join(page)
        return browser, page, pw

    # Final verification: confirm we're in the meeting
    page.wait_for_timeout(5000)
    _verify_joined(page, socketio)

    return browser, page, pw


def _try_click_join(page, timeout_ms=5000):
    """
    Fallback: try clicking any join button directly.
    Returns True if a button was clicked.
    """
    for selector in JOIN_BUTTON_SELECTORS:
        try:
            btn = page.locator(selector).first
            if btn.is_visible(timeout=timeout_ms):
                btn.click()
                print(f"[Teams] Direct join click: {selector}")
                page.wait_for_timeout(3000)
                return True
        except Exception:
            continue
    print("[Teams] No join button found for direct click")
    return False


def _verify_joined(page, socketio=None):
    """
    Check if the bot successfully joined the meeting.
    Looks for in-meeting UI elements (toolbar, mute button, etc.).
    """
    in_meeting_selectors = [
        '[data-tid="calling-roster-button"]',
        '[data-tid="toggle-mute"]',
        '[aria-label*="Leave" i]',
        '[data-tid="hangup-main-button"]',
        # Audio controls visible = we're in the meeting
        '[class*="calling-unified-bar"]',
        '[class*="meeting-stage"]',
    ]
    for selector in in_meeting_selectors:
        try:
            if page.locator(selector).is_visible(timeout=3000):
                print(f"[Teams] ✓ Confirmed in meeting ({selector})")
                if socketio:
                    socketio.emit('status_update', {
                        'step': 'joining',
                        'message': 'Successfully joined Teams meeting ✓',
                        'status': 'done',
                    })
                return True
        except Exception:
            continue

    print("[Teams] Could not confirm in-meeting state — may have joined but verification failed")
    return False


def detect_meeting_end(page, recorder):
    """
    Block until the Teams meeting ends. Uses a 3-confirmation rule.
    Checks:
      1. URL no longer on Teams domain
      2. "Call ended" / "Meeting ended" banner text
      3. "Rejoin" button appearing
      4. Bot is alone for 2+ minutes (all others left)
      5. Prolonged silence (3 min)
      6. Hard limit: 4 hours
    """
    print("[Teams] Monitoring for meeting end...")
    meeting_start = time.time()
    confirmation_count = 0
    last_confirmed_reason = ""
    alone_since = None

    while True:
        try:
            elapsed = time.time() - meeting_start

            # ── Hard limit: 4 hours ──────────────────────────
            if elapsed >= MAX_MEETING_DURATION:
                print(f"[Teams] Hard limit reached ({MAX_MEETING_DURATION}s) — ending")
                return

            # ── Run all detection checks ─────────────────────
            end_detected, reason, alone_since = _check_meeting_ended(
                page, recorder, alone_since
            )

            if end_detected:
                if reason == last_confirmed_reason:
                    confirmation_count += 1
                else:
                    confirmation_count = 1
                    last_confirmed_reason = reason

                print(f"[Teams] End signal ({confirmation_count}/{CONFIRMATION_REQUIRED}): {reason}")

                if confirmation_count >= CONFIRMATION_REQUIRED:
                    print(f"[Teams] Meeting ended (confirmed {CONFIRMATION_REQUIRED}x): {reason}")
                    return

                time.sleep(CONFIRMATION_GAP)
                continue
            else:
                if confirmation_count > 0:
                    print("[Teams] End signal cleared — resetting")
                confirmation_count = 0
                last_confirmed_reason = ""

        except Exception as e:
            print(f"[Teams] Detection error: {e}")
            return

        time.sleep(CHECK_INTERVAL)


def _check_meeting_ended(page, recorder, alone_since):
    """
    Run all Teams meeting-end detection checks.
    Returns (is_ended: bool, reason: str, alone_since: float|None).
    """
    # ── Check 1: URL changed ─────────────────────────────
    try:
        current_url = page.url
        if ('teams.microsoft.com' not in current_url
                and 'teams.live.com' not in current_url):
            return True, "URL navigated away from Teams", alone_since
    except Exception:
        return True, "Page inaccessible (likely closed)", alone_since

    # ── Check 2: End/call-ended text on page ─────────────
    try:
        page_text = page.inner_text('body').lower()
        end_phrases = [
            'meeting has ended',
            'the meeting has ended',
            'you left the meeting',
            'call ended',
            "you've been removed",
            'the call has ended',
            'you were removed from the meeting',
            'your meeting has expired',
            'this meeting has ended',
            "you're done",
            'left the meeting',
        ]
        for phrase in end_phrases:
            if phrase in page_text:
                return True, f"End text: '{phrase}'", alone_since
    except Exception:
        pass

    # ── Check 3: Rejoin button appeared ──────────────────
    try:
        rejoin_selectors = [
            'button:has-text("Rejoin")',
            'button:has-text("rejoin")',
            '[data-tid="rejoin-call-button"]',
            'button:has-text("Return to call")',
            'button:has-text("Return to meeting")',
        ]
        for selector in rejoin_selectors:
            btn = page.locator(selector).first
            if btn.is_visible(timeout=500):
                return True, f"Rejoin button appeared ({selector})", alone_since
    except Exception:
        pass

    # ── Check 4: Call-ended banner (Teams-specific) ──────
    try:
        banner_selectors = [
            '[data-tid="call-ended-banner"]',
            '[class*="call-ended"]',
            '[class*="callEnded"]',
            '[data-tid="meeting-ended-dialog"]',
        ]
        for selector in banner_selectors:
            banner = page.locator(selector).first
            if banner.is_visible(timeout=500):
                return True, f"Call-ended banner visible ({selector})", alone_since
    except Exception:
        pass

    # ── Check 5: Alone in meeting for 2+ minutes ─────────
    try:
        participant_count = _get_teams_participant_count(page)
        if participant_count is not None:
            if participant_count <= 1:
                if alone_since is None:
                    alone_since = time.time()
                    print(f"[Teams] Bot appears alone (participants={participant_count}) — starting {ALONE_TIMEOUT}s countdown")
                else:
                    alone_duration = time.time() - alone_since
                    remaining = ALONE_TIMEOUT - alone_duration
                    if alone_duration >= ALONE_TIMEOUT:
                        return True, "Alone in meeting (all others left)", alone_since
                    elif int(remaining) % 30 == 0 and remaining > 0:
                        print(f"[Teams] Still alone — {int(remaining)}s until auto-exit")
            else:
                if alone_since is not None:
                    print(f"[Teams] Participants re-joined (count={participant_count}) — cancelling auto-exit")
                    alone_since = None
    except Exception:
        pass

    # ── Check 6: Prolonged silence ───────────────────────
    if recorder.is_silent(SILENCE_THRESHOLD):
        return True, f"{SILENCE_THRESHOLD}s of silence detected", alone_since

    return False, "", alone_since


def _get_teams_participant_count(page):
    """
    Try multiple strategies to get current participant count in Teams web client.
    Returns the count as an int, or None if detection fails.
    """
    # Strategy 1: Roster button badge / aria-label
    try:
        btn_selectors = [
            '[aria-label*="participant" i]',
            '[aria-label*="People" i]',
            '[data-tid="roster-button"]',
            '[data-tid="calling-roster-button"]',
            '#roster-button',
        ]
        for selector in btn_selectors:
            btn = page.locator(selector).first
            if btn.is_visible(timeout=500):
                label = btn.get_attribute('aria-label') or ''
                text = btn.inner_text() or ''
                # Extract number from "People (3)" or "3 participants"
                nums = re.findall(r'\d+', label + ' ' + text)
                if nums:
                    return int(nums[0])
    except Exception:
        pass

    # Strategy 2: Count roster list items
    try:
        list_selectors = [
            '[data-tid="roster-participant"]',
            '[class*="roster-participant"]',
            '.calling-roster-section li',
        ]
        for selector in list_selectors:
            items = page.locator(selector)
            count = items.count()
            if count > 0:
                return count
    except Exception:
        pass

    # Strategy 3: Check for alone indicators in page text
    try:
        body_text = page.inner_text('body').lower()
        alone_phrases = [
            "you're the only one here",
            'waiting for others to join',
            'no one else has joined',
            'only you are in this call',
            "you're the only one",
        ]
        for phrase in alone_phrases:
            if phrase in body_text:
                return 1
    except Exception:
        pass

    return None

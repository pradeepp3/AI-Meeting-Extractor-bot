"""
Join Agent — Generic Pre-Join Form Handler
=============================================
Scans arbitrary pre-join registration forms on Google Meet, Zoom, and Teams,
auto-fills known fields from the bot profile, classifies unknown fields via
Groq LLM, and pauses for human input when a value can't be resolved.

Architecture:
  1. scan_form_fields(page)     — discover all visible inputs/textareas
  2. classify_field(signals)    — rule-based + LLM fallback classification
  3. resolve_value(field_type)  — profile → override → LLM → None
  4. fill_or_wait_for_human()   — type values / pause for operator
  5. run()                      — top-level orchestrator called by platforms

Safety:
  - LLM never invents emails, phone numbers, or passcodes
  - All Playwright interactions wrapped in try/except
  - Zero fields discovered → skip straight to join button
"""

import os
import re
import json
import time
import hashlib
import traceback
from dotenv import load_dotenv

load_dotenv()

# ══════════════════════════════════════════════════════════════
# BOT PROFILE — loaded from .env
# ══════════════════════════════════════════════════════════════

BOT_PROFILE = {
    'name':         os.getenv('BOT_DISPLAY_NAME', 'Meeting Bot'),
    'email':        os.getenv('BOT_EMAIL', ''),
    'phone':        os.getenv('BOT_PHONE', ''),
    'company':      os.getenv('BOT_COMPANY', ''),
    'organization': os.getenv('BOT_COMPANY', ''),  # alias
}

# ══════════════════════════════════════════════════════════════
# CLASSIFICATION — keyword dictionary (easy to extend)
# ══════════════════════════════════════════════════════════════

# Maps field_type → list of keyword patterns (case-insensitive)
FIELD_KEYWORDS = {
    'name': [
        r'\bname\b', r'\bdisplay\s*name\b', r'\byour\s*name\b',
        r'\bfull\s*name\b', r'\bfirst\s*name\b', r'\blast\s*name\b',
        r'\buser\s*name\b', r'\battendee\s*name\b', r'\bparticipant\b',
    ],
    'email': [
        r'\bemail\b', r'\be-mail\b', r'\bmail\b', r'\bemail\s*address\b',
    ],
    'phone': [
        r'\bphone\b', r'\bmobile\b', r'\btel\b', r'\btelephone\b',
        r'\bcontact\s*number\b', r'\bcell\b', r'\bsms\b',
    ],
    'company': [
        r'\bcompany\b', r'\borganization\b', r'\borganisation\b',
        r'\borg\b', r'\baffiliation\b', r'\bemployer\b', r'\binstitution\b',
    ],
    'passcode': [
        r'\bpasscode\b', r'\bpassword\b', r'\bpwd\b', r'\bmeeting\s*code\b',
        r'\baccess\s*code\b', r'\bentry\s*code\b', r'\bpin\b',
        r'\bsecurity\s*code\b',
    ],
}

# Types where the LLM must NEVER invent a value
LLM_FORBIDDEN_TYPES = {'email', 'phone', 'passcode'}

# ══════════════════════════════════════════════════════════════
# LLM CLASSIFICATION CACHE
# ══════════════════════════════════════════════════════════════

_classification_cache = {}  # signal_hash -> {field_type, confidence, suggested_value}


def _signal_hash(signals):
    """Stable hash for a list of text signals."""
    combined = '|'.join(sorted(s.lower().strip() for s in signals if s))
    return hashlib.md5(combined.encode()).hexdigest()


# ══════════════════════════════════════════════════════════════
# GROQ CLIENT (lazy, shared with extractor.py pattern)
# ══════════════════════════════════════════════════════════════

_groq_client = None


def _get_groq_client():
    """Lazy-init Groq client for field classification."""
    global _groq_client
    if _groq_client is None:
        try:
            from groq import Groq
            api_key = os.getenv('GROQ_API_KEY')
            if api_key:
                _groq_client = Groq(api_key=api_key)
            else:
                print("[JoinAgent] WARNING: GROQ_API_KEY not set — LLM classification disabled")
        except ImportError:
            print("[JoinAgent] WARNING: groq package not installed — LLM classification disabled")
    return _groq_client


# ══════════════════════════════════════════════════════════════
# PART 1 — FIELD DISCOVERY
# ══════════════════════════════════════════════════════════════

def scan_form_fields(page):
    """
    Discover all visible, enabled form fields on the current page.

    Scans <input>, <textarea>, and elements with role="textbox" or
    role="combobox". For each field, extracts every available text signal:
    label text, placeholder, aria-label, name attribute, and nearby text.

    Args:
        page: Playwright Page object.

    Returns:
        List of dicts: {
            element_handle,  # Playwright Locator
            selector,        # CSS selector string for re-querying
            signals,         # List of text strings describing the field
            input_type,      # 'text', 'email', 'tel', 'password', etc.
            field_type,      # None (set later by classify_field)
            value,           # None (set later by resolve_value)
            is_required,     # bool — whether the field looks required
            tag,             # 'input', 'textarea', 'div', etc.
        }
    """
    fields = []
    seen_selectors = set()

    # Candidate selectors — covers standard inputs + rich-text divs
    candidate_selectors = [
        'input:visible',
        'textarea:visible',
        '[role="textbox"]:visible',
        '[role="combobox"]:visible',
    ]

    for base_selector in candidate_selectors:
        try:
            elements = page.locator(base_selector)
            count = elements.count()

            for i in range(count):
                try:
                    el = elements.nth(i)

                    # Skip hidden / disabled / already-processed
                    if not el.is_visible(timeout=500):
                        continue
                    if el.is_disabled(timeout=500):
                        continue

                    # Build a stable selector for this element
                    selector = _build_selector(el, page, i, base_selector)
                    if selector in seen_selectors:
                        continue
                    seen_selectors.add(selector)

                    # Determine input type
                    tag = (el.evaluate('el => el.tagName') or '').lower()
                    input_type = ''
                    if tag == 'input':
                        input_type = (el.get_attribute('type') or 'text').lower()

                    # Skip non-fillable input types
                    skip_types = {
                        'hidden', 'submit', 'button', 'image', 'file',
                        'reset', 'checkbox', 'radio',
                    }
                    if input_type in skip_types:
                        continue

                    # Gather text signals
                    signals = _extract_signals(el, page)

                    # Skip fields that look like search bars or internal controls
                    if _is_search_or_control(signals, input_type):
                        continue

                    # Check if required
                    is_required = _check_required(el, signals)

                    fields.append({
                        'element_handle': el,
                        'selector':       selector,
                        'signals':        signals,
                        'input_type':     input_type,
                        'field_type':     None,
                        'value':          None,
                        'is_required':    is_required,
                        'tag':            tag,
                    })

                except Exception as e:
                    print(f"[JoinAgent] Skipping element {i} in '{base_selector}': {e}")
                    continue

        except Exception as e:
            print(f"[JoinAgent] Error scanning '{base_selector}': {e}")
            continue

    print(f"[JoinAgent] Discovered {len(fields)} form field(s)")
    for idx, f in enumerate(fields):
        print(f"  [{idx}] type={f['input_type']!r}  signals={f['signals'][:3]}  required={f['is_required']}")

    return fields


def _build_selector(el, page, index, base_selector):
    """Build a reasonably stable CSS selector for an element."""
    try:
        # Prefer id
        el_id = el.get_attribute('id')
        if el_id:
            return f'#{el_id}'

        # Prefer name
        name = el.get_attribute('name')
        if name:
            tag = (el.evaluate('el => el.tagName') or 'input').lower()
            return f'{tag}[name="{name}"]'

        # Prefer data-tid (Teams-specific)
        data_tid = el.get_attribute('data-tid')
        if data_tid:
            return f'[data-tid="{data_tid}"]'

        # Prefer aria-label
        aria = el.get_attribute('aria-label')
        if aria:
            tag = (el.evaluate('el => el.tagName') or 'input').lower()
            return f'{tag}[aria-label="{aria}"]'

        # Placeholder fallback
        placeholder = el.get_attribute('placeholder')
        if placeholder:
            tag = (el.evaluate('el => el.tagName') or 'input').lower()
            return f'{tag}[placeholder="{placeholder}"]'

    except Exception:
        pass

    # Last resort: positional
    return f'{base_selector} >> nth={index}'


def _extract_signals(el, page):
    """
    Extract every available text signal from a form element.

    Checks: <label for=...>, aria-labelledby, placeholder, aria-label,
    name attribute, title, and nearby sibling/parent text.
    """
    signals = []

    try:
        # 1. Placeholder
        placeholder = el.get_attribute('placeholder')
        if placeholder and placeholder.strip():
            signals.append(placeholder.strip())

        # 2. aria-label
        aria_label = el.get_attribute('aria-label')
        if aria_label and aria_label.strip():
            signals.append(aria_label.strip())

        # 3. name attribute
        name_attr = el.get_attribute('name')
        if name_attr and name_attr.strip():
            signals.append(name_attr.strip())

        # 4. title attribute
        title = el.get_attribute('title')
        if title and title.strip():
            signals.append(title.strip())

        # 5. <label for="id"> association
        el_id = el.get_attribute('id')
        if el_id:
            try:
                label = page.locator(f'label[for="{el_id}"]')
                if label.count() > 0 and label.first.is_visible(timeout=300):
                    label_text = label.first.inner_text(timeout=300)
                    if label_text and label_text.strip():
                        signals.append(label_text.strip())
            except Exception:
                pass

        # 6. aria-labelledby
        labelledby = el.get_attribute('aria-labelledby')
        if labelledby:
            for ref_id in labelledby.split():
                try:
                    ref_el = page.locator(f'#{ref_id}')
                    if ref_el.count() > 0:
                        ref_text = ref_el.first.inner_text(timeout=300)
                        if ref_text and ref_text.strip():
                            signals.append(ref_text.strip())
                except Exception:
                    pass

        # 7. Nearby text — parent label wrapper or adjacent siblings
        try:
            nearby_text = el.evaluate("""el => {
                // Check if wrapped in a <label>
                let parent = el.closest('label');
                if (parent) {
                    let text = parent.textContent || '';
                    // Remove the input's own value from the text
                    let val = el.value || '';
                    text = text.replace(val, '').trim();
                    if (text) return text.substring(0, 100);
                }

                // Check previous sibling
                let prev = el.previousElementSibling;
                if (prev && prev.textContent) {
                    let t = prev.textContent.trim();
                    if (t && t.length < 100) return t;
                }

                // Check parent's previous sibling (common pattern)
                let parentEl = el.parentElement;
                if (parentEl) {
                    let pp = parentEl.previousElementSibling;
                    if (pp && pp.textContent) {
                        let t = pp.textContent.trim();
                        if (t && t.length < 100) return t;
                    }
                }

                return '';
            }""")
            if nearby_text and nearby_text.strip():
                signals.append(nearby_text.strip())
        except Exception:
            pass

        # 8. Input type as a fallback signal
        input_type = el.get_attribute('type')
        if input_type and input_type.strip() not in ('text', ''):
            signals.append(f'type:{input_type.strip()}')

    except Exception as e:
        print(f"[JoinAgent] Signal extraction error: {e}")

    # Deduplicate while preserving order
    seen = set()
    unique = []
    for s in signals:
        low = s.lower()
        if low not in seen:
            seen.add(low)
            unique.append(s)

    return unique


def _is_search_or_control(signals, input_type):
    """Filter out search bars, hidden controls, etc."""
    combined = ' '.join(signals).lower()
    skip_patterns = ['search', 'filter', 'find people', 'look up']
    for pattern in skip_patterns:
        if pattern in combined:
            return True
    if input_type == 'search':
        return True
    return False


def _check_required(el, signals):
    """Determine if a field is required."""
    try:
        # Check HTML required attribute
        required = el.get_attribute('required')
        if required is not None:
            return True

        # Check aria-required
        aria_req = el.get_attribute('aria-required')
        if aria_req and aria_req.lower() == 'true':
            return True

        # Check for asterisk in signals
        combined = ' '.join(signals)
        if '*' in combined:
            return True

    except Exception:
        pass
    return False


# ══════════════════════════════════════════════════════════════
# PART 2 — FIELD CLASSIFICATION
# ══════════════════════════════════════════════════════════════

def classify_field(signals, input_type=''):
    """
    Classify a form field based on its text signals.

    Step 1: Rule-based keyword matching against FIELD_KEYWORDS.
    Step 2: If no rule matches, call Groq LLM for classification.
    Caches results per signal signature.

    Args:
        signals:    List of text strings describing the field.
        input_type: HTML input type ('text', 'email', 'tel', 'password', etc.)

    Returns:
        dict: {field_type, confidence, suggested_value}
        - field_type: 'name', 'email', 'phone', 'company', 'passcode',
                      'custom_question', or 'unknown'
        - confidence: 'high' (rule-based) or 'medium' (LLM)
        - suggested_value: str or None (LLM-suggested for custom_question)
    """
    # ── Check cache first ────────────────────────────────────
    sig_hash = _signal_hash(signals)
    if sig_hash in _classification_cache:
        cached = _classification_cache[sig_hash]
        print(f"[JoinAgent] Cache hit: {signals[:2]} -> {cached['field_type']}")
        return cached

    # ── Step 0: Input type gives strong hints ────────────────
    type_map = {
        'email': 'email',
        'tel':   'phone',
        'password': 'passcode',
    }
    if input_type in type_map:
        result = {
            'field_type':      type_map[input_type],
            'confidence':      'high',
            'suggested_value': None,
        }
        _classification_cache[sig_hash] = result
        print(f"[JoinAgent] Type-based: {input_type} -> {result['field_type']}")
        return result

    # ── Step 1: Rule-based keyword matching ──────────────────
    combined = ' '.join(signals).lower()

    for field_type, patterns in FIELD_KEYWORDS.items():
        for pattern in patterns:
            if re.search(pattern, combined, re.IGNORECASE):
                result = {
                    'field_type':      field_type,
                    'confidence':      'high',
                    'suggested_value': None,
                }
                _classification_cache[sig_hash] = result
                print(f"[JoinAgent] Rule match: '{pattern}' in {signals[:2]} -> {field_type}")
                return result

    # ── Step 2: LLM fallback ─────────────────────────────────
    result = _classify_via_llm(signals)
    _classification_cache[sig_hash] = result
    return result


def _classify_via_llm(signals):
    """
    Call Groq LLM to classify a field the rule engine couldn't match.

    Returns:
        dict: {field_type, confidence, suggested_value}
    """
    client = _get_groq_client()
    if not client:
        return {'field_type': 'unknown', 'confidence': 'low', 'suggested_value': None}

    prompt = (
        "You are analyzing a web form field. Based on the following text signals "
        "from the field (label, placeholder, aria-label, name attribute, nearby text), "
        "classify it into exactly ONE of these categories:\n\n"
        "  name, email, phone, company, passcode, custom_question, unknown\n\n"
        "If it's 'custom_question', also provide a short, professional, generic answer "
        "that a meeting bot could use (e.g., 'Interested in learning more' for "
        "'Why are you attending?').\n\n"
        "IMPORTANT: Never invent a real email, phone number, or passcode.\n\n"
        f"Field signals: {json.dumps(signals)}\n\n"
        "Return ONLY valid JSON:\n"
        '{"field_type": "...", "suggested_value": "..." or null}'
    )

    try:
        response = client.chat.completions.create(
            model="openai/gpt-oss-120b",
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You classify web form fields. Return ONLY valid JSON, "
                        "no markdown, no explanation."
                    ),
                },
                {"role": "user", "content": prompt},
            ],
            temperature=0.0,
            max_tokens=200,
        )

        raw = response.choices[0].message.content.strip()

        # Parse the JSON response
        raw = re.sub(r'^```(?:json)?\s*', '', raw)
        raw = re.sub(r'\s*```\s*$', '', raw)

        parsed = json.loads(raw)
        field_type = parsed.get('field_type', 'unknown')
        suggested = parsed.get('suggested_value')

        # Safety: never let LLM suggest values for forbidden types
        if field_type in LLM_FORBIDDEN_TYPES:
            suggested = None

        valid_types = {'name', 'email', 'phone', 'company', 'passcode',
                       'custom_question', 'unknown'}
        if field_type not in valid_types:
            field_type = 'unknown'

        result = {
            'field_type':      field_type,
            'confidence':      'medium',
            'suggested_value': suggested,
        }
        print(f"[JoinAgent] LLM classified {signals[:2]} -> {field_type} "
              f"(suggested: {suggested!r})")
        return result

    except Exception as e:
        print(f"[JoinAgent] LLM classification failed: {e}")
        return {'field_type': 'unknown', 'confidence': 'low', 'suggested_value': None}


# ══════════════════════════════════════════════════════════════
# PART 3 — VALUE RESOLUTION
# ══════════════════════════════════════════════════════════════

def resolve_value(field_type, classification, meeting_config=None):
    """
    Look up the value to fill for a given field type.

    Priority order:
      1. Per-meeting override from meeting_config
      2. Global default from BOT_PROFILE (.env)
      3. LLM-suggested value (only for custom_question / name placeholders)
      4. None — field needs a human

    Args:
        field_type:      Classified type string.
        classification:  Full classification dict (with suggested_value).
        meeting_config:  Optional dict from frontend with overrides.

    Returns:
        str or None — the value to fill, or None if human is needed.
    """
    config = meeting_config or {}

    # ── Priority 1: Per-meeting override ─────────────────────
    override_keys = {
        'name':     ['name', 'display_name', 'bot_name'],
        'email':    ['email', 'bot_email'],
        'phone':    ['phone', 'bot_phone'],
        'company':  ['company', 'bot_company', 'organization'],
        'passcode': ['passcode', 'password', 'pwd', 'meeting_code'],
    }

    if field_type in override_keys:
        for key in override_keys[field_type]:
            val = config.get(key, '').strip()
            if val:
                print(f"[JoinAgent] Value source: meeting_config[{key}] = '{val[:20]}...'")
                return val

    # ── Priority 2: Global default from BOT_PROFILE ──────────
    if field_type in BOT_PROFILE:
        val = BOT_PROFILE[field_type].strip()
        if val:
            print(f"[JoinAgent] Value source: BOT_PROFILE[{field_type}] = '{val[:20]}...'")
            return val

    # ── Priority 3: LLM-suggested value ──────────────────────
    # Only for safe types (custom_question, name) — never for email/phone/passcode
    suggested = classification.get('suggested_value')
    if suggested and field_type not in LLM_FORBIDDEN_TYPES:
        print(f"[JoinAgent] Value source: LLM suggested = '{suggested[:30]}...'")
        return suggested

    # ── Priority 4: No value — human needed ──────────────────
    print(f"[JoinAgent] No value for field_type={field_type!r} -- human input needed")
    return None


# ══════════════════════════════════════════════════════════════
# PART 4 — FILL OR PAUSE FOR HUMAN
# ══════════════════════════════════════════════════════════════

def fill_or_wait_for_human(page, fields, socketio=None, bot_state=None,
                           session_id='default', timeout=120):
    """
    Fill form fields that have resolved values, pause for human on others.

    For each field with a value:
      - Type with realistic per-character delay (30-60ms)
      - Verify the field's actual value matches after typing

    For fields without a value:
      - Emit 'manual_input_required' via Socket.IO
      - Poll the field every 1.5s for up to `timeout` seconds
      - Consider filled when value is non-empty AND stable for 2 polls
      - On timeout: skip optional fields, abort if required

    Args:
        page:       Playwright Page object.
        fields:     List of field dicts (with element_handle, value, etc.)
        socketio:   Flask-SocketIO instance (optional).
        bot_state:  Shared bot state dict (optional).
        session_id: Unique session identifier.
        timeout:    Seconds to wait for human input (default 120).

    Returns:
        dict: {
            'success': bool,
            'filled_count': int,
            'human_filled_count': int,
            'skipped_count': int,
            'aborted': bool,
            'abort_reason': str or None,
        }
    """
    result = {
        'success':            True,
        'filled_count':       0,
        'human_filled_count': 0,
        'skipped_count':      0,
        'aborted':            False,
        'abort_reason':       None,
    }

    auto_fields = [f for f in fields if f['value'] is not None]
    human_fields = [f for f in fields if f['value'] is None]

    # ── Fill auto-resolvable fields ──────────────────────────
    for field in auto_fields:
        try:
            _fill_field(page, field)
            result['filled_count'] += 1
            print(f"[JoinAgent] [OK] Auto-filled: {field['signals'][:2]} = '{field['value'][:20]}...'")
        except Exception as e:
            print(f"[JoinAgent] [FAIL] Failed to fill {field['signals'][:2]}: {e}")

    # ── Handle fields needing human input ────────────────────
    if not human_fields:
        print("[JoinAgent] All fields auto-filled -- no human intervention needed")
        return result

    print(f"[JoinAgent] {len(human_fields)} field(s) need human input")

    # Emit Socket.IO event for the frontend
    if socketio:
        human_field_info = []
        for f in human_fields:
            human_field_info.append({
                'signals':     f['signals'],
                'selector':    f['selector'],
                'input_type':  f['input_type'],
                'field_type':  f['field_type'],
                'is_required': f['is_required'],
            })

        socketio.emit('manual_input_required', {
            'session_id': session_id,
            'fields':     human_field_info,
            'timeout':    timeout,
            'message':    (
                f"{len(human_fields)} form field(s) need your input. "
                "Please fill them in the browser window."
            ),
        })

        # Also update the pipeline status
        socketio.emit('status_update', {
            'step':    'joining',
            'message': (
                f'Pre-join form detected — {len(human_fields)} field(s) '
                f'need manual input (waiting up to {timeout}s)...'
            ),
            'status': 'running',
        })

    # ── Poll for human input ─────────────────────────────────
    poll_interval = 1.5
    start_time = time.time()
    manual_done_event = bot_state.get('manual_field_event') if bot_state else None

    for field in human_fields:
        field_start = time.time()
        remaining = timeout - (field_start - start_time)
        if remaining <= 0:
            remaining = 10  # Give at least a brief window

        filled = _poll_for_human_input(
            page, field, remaining, poll_interval, manual_done_event
        )

        if filled:
            result['human_filled_count'] += 1
            print(f"[JoinAgent] [OK] Human filled: {field['signals'][:2]}")
        else:
            # Timeout — check if required
            if field['is_required']:
                result['aborted'] = True
                result['success'] = False
                result['abort_reason'] = (
                    f"Required field '{field['signals'][0] if field['signals'] else 'unknown'}' "
                    f"was not filled within {timeout}s"
                )
                print(f"[JoinAgent] [ABORT] Required field not filled -- {result['abort_reason']}")

                if socketio:
                    socketio.emit('manual_input_timeout', {
                        'session_id': session_id,
                        'field':      field['signals'],
                        'required':   True,
                        'message':    result['abort_reason'],
                    })
                return result
            else:
                result['skipped_count'] += 1
                print(f"[JoinAgent] [SKIP] Skipped optional field: {field['signals'][:2]}")

                if socketio:
                    socketio.emit('manual_input_timeout', {
                        'session_id': session_id,
                        'field':      field['signals'],
                        'required':   False,
                        'message':    f"Optional field skipped after timeout",
                    })

    # Clear the manual input event if present
    if socketio:
        socketio.emit('manual_input_resolved', {
            'session_id': session_id,
            'message':    'All form fields handled',
        })

    return result


def _fill_field(page, field):
    """
    Type a value into a field with realistic per-character delay.
    Verifies the value was actually set.
    """
    el = field['element_handle']
    value = field['value']

    try:
        # Click to focus
        el.click(timeout=3000)
        page.wait_for_timeout(200)

        # Clear existing value
        el.fill('', timeout=3000)
        page.wait_for_timeout(100)

        # Type with human-like delay (30-60ms per character)
        el.type(value, delay=45, timeout=10000)
        page.wait_for_timeout(300)

        # Verify the value was set
        actual = _read_field_value(el)
        if actual and value.lower().strip() in actual.lower().strip():
            return True
        else:
            # Fallback: use fill() directly (faster, less human-like)
            print(f"[JoinAgent] Type verification failed, falling back to fill()")
            el.fill(value, timeout=3000)
            page.wait_for_timeout(200)
            return True

    except Exception as e:
        # Last resort: try JavaScript
        try:
            el.evaluate(f'el => {{ el.value = {json.dumps(value)}; '
                        f'el.dispatchEvent(new Event("input", {{bubbles: true}})); '
                        f'el.dispatchEvent(new Event("change", {{bubbles: true}})); }}')
            print(f"[JoinAgent] Filled via JS fallback")
            return True
        except Exception as js_err:
            print(f"[JoinAgent] All fill methods failed: {e} / JS: {js_err}")
            raise


def _read_field_value(el):
    """Read the current value of a form field."""
    try:
        # Standard input value
        val = el.input_value(timeout=1000)
        if val:
            return val
    except Exception:
        pass

    try:
        # contenteditable / role="textbox"
        val = el.inner_text(timeout=1000)
        if val:
            return val
    except Exception:
        pass

    try:
        # JavaScript fallback
        val = el.evaluate('el => el.value || el.textContent || ""')
        return val
    except Exception:
        pass

    return ''


def _poll_for_human_input(page, field, timeout, interval, manual_done_event):
    """
    Poll a field until a human fills it or timeout expires.

    Considers "filled" when value is non-empty AND unchanged for
    2 consecutive polls (avoids catching mid-typing).
    """
    start = time.time()
    last_value = ''
    stable_count = 0

    while (time.time() - start) < timeout:
        # Check if the manual_done_event was explicitly signaled
        if manual_done_event and manual_done_event.is_set():
            # Human clicked "I'm done" — check if field has value
            val = _read_field_value(field['element_handle'])
            if val.strip():
                return True

        try:
            current = _read_field_value(field['element_handle'])
        except Exception:
            # Element might have been removed (form submitted)
            return True

        if current.strip():
            if current == last_value:
                stable_count += 1
                if stable_count >= 2:
                    return True
            else:
                stable_count = 1
                last_value = current
        else:
            stable_count = 0
            last_value = ''

        # Check if page navigated away (form was submitted externally)
        try:
            page.wait_for_timeout(int(interval * 1000))
        except Exception:
            # Page closed or navigated
            return True

    return False


# ══════════════════════════════════════════════════════════════
# JOIN BUTTON — fuzzy text matching
# ══════════════════════════════════════════════════════════════

# Platform-specific join button selectors, in priority order
JOIN_BUTTON_VARIANTS = [
    # Google Meet
    'button:has-text("Join now")',
    'button:has-text("Ask to join")',
    '[jsname="Qx7uuf"]',
    # Zoom
    'button:has-text("Join")',
    '#joinBtn',
    'button.join-btn',
    'button[type="submit"]',
    # Teams (multiple UI generations 2023-2026)
    '[data-tid="prejoin-join-button"]',
    'button[data-tid="prejoin-join-button"]',
    'button:has-text("Join now")',
    'button:has-text("Join meeting")',
    'button[aria-label="Join now"]',
    'button[aria-label="Join meeting"]',
    'button[aria-label="Join"]',
    '[data-component="joinButton"]',
    'button[class*="join-button"]',
    'button[class*="joinButton"]',
    # Generic fallback
    'button:has-text("Continue")',
    'button:has-text("Enter")',
    'button:has-text("Submit")',
    'button:has-text("Next")',
]


def _click_join_button(page, platform=''):
    """
    Locate and click the join/continue button using fuzzy text matching.

    Tries platform-prioritized selectors first, then generic ones.
    """
    # Reorder based on platform
    platform_priority = {
        'meet': [
            'button:has-text("Join now")',
            'button:has-text("Ask to join")',
            '[jsname="Qx7uuf"]',
        ],
        'zoom': [
            'button:has-text("Join")',
            '#joinBtn',
            'button.join-btn',
            'button[type="submit"]',
        ],
        'teams': [
            '[data-tid="prejoin-join-button"]',
            'button[data-tid="prejoin-join-button"]',
            'button:has-text("Join now")',
            'button:has-text("Join meeting")',
            'button[aria-label="Join now"]',
            'button[aria-label="Join meeting"]',
            'button[aria-label="Join"]',
            '[data-component="joinButton"]',
            'button[class*="join-button"]',
            'button[class*="joinButton"]',
        ],
    }

    # Build ordered list: platform-specific first, then all others
    ordered = list(platform_priority.get(platform, []))
    for variant in JOIN_BUTTON_VARIANTS:
        if variant not in ordered:
            ordered.append(variant)

    for selector in ordered:
        try:
            btn = page.locator(selector).first
            if btn.is_visible(timeout=2000):
                btn.click()
                print(f"[JoinAgent] Clicked join button: {selector}")
                return True
        except Exception:
            continue

    print("[JoinAgent] WARNING: Could not find any join button!")
    return False


# ══════════════════════════════════════════════════════════════
# PART 5 — TOP-LEVEL ORCHESTRATOR
# ══════════════════════════════════════════════════════════════

def run(page, platform='', meeting_config=None, socketio=None,
        bot_state=None, session_id='default', timeout=120):
    """
    Top-level entry point — called by platform modules after page loads.

    Scans the form, classifies fields, resolves values, fills or pauses,
    then clicks the join button. Handles progressive field rendering by
    re-scanning after each fill round.

    Args:
        page:           Playwright Page object.
        platform:       'meet', 'zoom', or 'teams'.
        meeting_config: Dict with user-supplied overrides (name, email, etc.)
        socketio:       Flask-SocketIO instance.
        bot_state:      Shared bot state dict.
        session_id:     Unique session identifier.
        timeout:        Seconds to wait for human input per unknown field.

    Returns:
        dict: Summary of what happened.
    """
    config = meeting_config or {}
    print(f"\n[JoinAgent] ══════════════════════════════════════")
    print(f"[JoinAgent] Starting pre-join form agent for {platform.upper()}")
    print(f"[JoinAgent] Profile: name={BOT_PROFILE['name']!r}, "
          f"email={BOT_PROFILE['email']!r}")
    print(f"[JoinAgent] ══════════════════════════════════════\n")

    summary = {
        'total_fields':       0,
        'auto_filled':        0,
        'human_filled':       0,
        'skipped':            0,
        'scan_rounds':        0,
        'join_button_clicked': False,
        'aborted':            False,
        'abort_reason':       None,
    }

    # ── Progressive scan loop ────────────────────────────────
    # Re-scan after filling to catch fields that render dynamically
    max_scan_rounds = 5
    consecutive_empty = 0
    all_processed_selectors = set()

    for scan_round in range(max_scan_rounds):
        summary['scan_rounds'] += 1
        print(f"[JoinAgent] — Scan round {scan_round + 1}/{max_scan_rounds} —")

        # Scan for fields
        fields = scan_form_fields(page)

        # Filter out already-processed fields
        new_fields = [
            f for f in fields
            if f['selector'] not in all_processed_selectors
        ]

        if not new_fields:
            consecutive_empty += 1
            print(f"[JoinAgent] No new fields (empty streak: {consecutive_empty}/2)")
            if consecutive_empty >= 2:
                print("[JoinAgent] Two consecutive empty scans — form handling complete")
                break
            # Brief wait before next scan in case fields are loading
            page.wait_for_timeout(1500)
            continue
        else:
            consecutive_empty = 0

        # Mark these fields as processed
        for f in new_fields:
            all_processed_selectors.add(f['selector'])

        summary['total_fields'] += len(new_fields)

        # ── Classify each field ──────────────────────────────
        for field in new_fields:
            classification = classify_field(field['signals'], field['input_type'])
            field['field_type'] = classification['field_type']

            # ── Resolve value ────────────────────────────────
            value = resolve_value(
                field['field_type'], classification, config
            )
            field['value'] = value

        # ── Fill or wait ─────────────────────────────────────
        fill_result = fill_or_wait_for_human(
            page, new_fields, socketio, bot_state, session_id, timeout
        )

        summary['auto_filled']  += fill_result['filled_count']
        summary['human_filled'] += fill_result['human_filled_count']
        summary['skipped']      += fill_result['skipped_count']

        if fill_result['aborted']:
            summary['aborted'] = True
            summary['abort_reason'] = fill_result['abort_reason']
            print(f"[JoinAgent] ABORTED: {fill_result['abort_reason']}")

            if socketio:
                socketio.emit('status_update', {
                    'step':    'joining',
                    'message': f'Pre-join form failed: {fill_result["abort_reason"]}',
                    'status':  'error',
                })
            return summary

        # Brief wait for any new fields to render after filling
        page.wait_for_timeout(1500)

    # ── Click the join button ────────────────────────────────
    summary['join_button_clicked'] = _click_join_button(page, platform)

    # ── Structured log summary ───────────────────────────────
    print(f"\n[JoinAgent] ══════════════════════════════════════")
    print(f"[JoinAgent] Form agent complete:")
    print(f"  Total fields:  {summary['total_fields']}")
    print(f"  Auto-filled:   {summary['auto_filled']}")
    print(f"  Human-filled:  {summary['human_filled']}")
    print(f"  Skipped:       {summary['skipped']}")
    print(f"  Scan rounds:   {summary['scan_rounds']}")
    print(f"  Join clicked:  {summary['join_button_clicked']}")
    print(f"[JoinAgent] ══════════════════════════════════════\n")

    return summary

"""
Extractor — Groq API + LLaMA 3.3 70B (Production)
=====================================================
Extracts structured meeting insights from transcripts using the Groq API.

Features:
  - Robust JSON extraction (strips fences, finds { }, ast.literal_eval fallback)
  - Up to 3 retries with progressively stricter prompts
  - Safe empty structure if all retries fail
  - Input validation: skip LLM if transcript < 50 words
  - Chunking with 500-char overlap
  - Fuzzy deduplication using difflib (threshold 0.85)
  - Date + priority normalization
  - Speaker-labeled transcript support
  - Translation support for non-English content
"""

import os
import re
import json
import ast
import time
import difflib
import traceback
from datetime import datetime, timedelta
from groq import Groq
from dotenv import load_dotenv

load_dotenv()

# Lazy-initialized Groq client
_client = None


def _get_client() -> Groq:
    """Get or create the Groq API client with validation."""
    global _client
    if _client is None:
        api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            raise RuntimeError(
                "GROQ_API_KEY is not set. Add it to your .env file:\n"
                "  GROQ_API_KEY=gsk_your_key_here\n"
                "Get a free key at https://console.groq.com"
            )
        _client = Groq(api_key=api_key)
    return _client


# ══════════════════════════════════════════════════════════════
# MEETING TYPE REGISTRY
# ══════════════════════════════════════════════════════════════

# Canonical keys for the default corporate schema (backwards compat)
ALL_KEYS = [
    'meeting_summary', 'participants', 'deadlines', 'action_items',
    'decisions', 'key_topics', 'follow_ups', 'risks_mentioned',
]

# Recognised meeting type values
MEETING_TYPES = ('corporate', 'preplacement', 'academic', 'client', 'auto')


# ══════════════════════════════════════════════════════════════
# COMMON DATE / DEDUP RULES (injected into every prompt)
# ══════════════════════════════════════════════════════════════

_DATE_RULES = """
DATE NORMALIZATION RULES:
- Always convert to YYYY-MM-DD format where possible
- "next Friday" → calculate the actual date
- "EOD" → today's date  |  "ASAP" → tomorrow  |  "next week" → next Monday
- "Q1"→{year}-03-31  "Q2"→{year}-06-30  "Q3"→{year}-09-30  "Q4"→{year}-12-31
- If truly unknown → use "not specified"
"""

_JSON_RULES = """
RETURN ONLY valid JSON — no explanation, no markdown, no backticks.
If nothing found for a category, return empty list [].
Accuracy is more important than quantity.
"""


# ══════════════════════════════════════════════════════════════
# PER-TYPE SYSTEM PROMPTS
# ══════════════════════════════════════════════════════════════

SYSTEM_PROMPT = f"""
You are an expert meeting analyst with 10 years of experience.
Extract structured information from meeting transcripts with HIGH ACCURACY.

STRICT RULES:
- Only extract what is EXPLICITLY stated — never guess or assume
- Deadlines: must have a real date or clear timeframe mentioned
- Action items: must have a person AND a task clearly stated
- Decisions: only things the team explicitly AGREED on
- Return ONLY valid JSON — no explanation, no markdown, no backticks
- If nothing found for a category, return empty list []

DEDUPLICATION RULES:
- Each item must appear in ONLY ONE section
- If a task has a date → put in deadlines ONLY, not action_items
- decisions and key_topics must be completely different things

{_DATE_RULES}

SPEAKER ATTRIBUTION:
- If speaker labels (SPEAKER_00, etc.) are present, use them for assigned_to/made_by/raised_by
"""

SYSTEM_PROMPT_PREPLACEMENT = f"""
You are a campus recruitment analyst expert.
Extract structured placement drive / pre-placement talk information from this transcript.

STRICT RULES:
- Only extract what is EXPLICITLY stated — never guess
- Extract EVERY date mentioned (registration deadline, test dates, interview dates)
- For deadlines: set event_type to EXACTLY one of: application_deadline, test_date, interview_date, result_date, other
- CTC / salary: capture all components mentioned (base, bonus, stipend, bond, location)
- Return ONLY valid JSON — no explanation, no markdown, no backticks

{_DATE_RULES}
{_JSON_RULES}
"""

SYSTEM_PROMPT_ACADEMIC = f"""
You are an academic content analyst.
Extract structured lecture / seminar / webinar information from this transcript.

STRICT RULES:
- Only extract what is EXPLICITLY stated
- Capture core concepts, key definitions, and important examples
- For deadlines: set event_type to EXACTLY one of: assignment_due, quiz_date, exam_date, project_due, other
- Return ONLY valid JSON — no explanation, no markdown, no backticks

{_DATE_RULES}
{_JSON_RULES}
"""

SYSTEM_PROMPT_CLIENT = f"""
You are a sales & client relationship analyst.
Extract structured information from this client meeting / pitch / sales call transcript.

STRICT RULES:
- Only extract what is EXPLICITLY stated
- Identify client requirements, objections, agreed commitments, and pricing discussed
- For deadlines: set event_type to EXACTLY one of: proposal_deadline, follow_up, demo_date, contract_deadline, other
- Return ONLY valid JSON — no explanation, no markdown, no backticks

{_DATE_RULES}
{_JSON_RULES}
"""


# ══════════════════════════════════════════════════════════════
# PER-TYPE PROMPT BUILDERS
# ══════════════════════════════════════════════════════════════

def _build_prompt(transcript: str, today: str) -> str:
    """Default corporate prompt."""
    return f"""
Today's date: {today}

Analyze this meeting transcript and return this EXACT JSON:

{{
  "meeting_summary": "2-3 sentence overview",
  "participants": ["name1", "name2"],
  "deadlines": [
    {{"task": "what needs to be done", "date": "YYYY-MM-DD or not specified",
      "assigned_to": "person or team", "priority": "high/medium/low"}}
  ],
  "action_items": [
    {{"task": "specific task (NOT in deadlines)", "assigned_to": "person",
      "due_date": "YYYY-MM-DD or not specified", "priority": "high/medium/low",
      "status": "pending"}}
  ],
  "decisions": [
    {{"decision": "what was decided", "made_by": "person or team", "impact": "why this matters"}}
  ],
  "key_topics": [
    {{"topic": "topic name", "summary": "1 sentence"}}
  ],
  "follow_ups": [
    {{"topic": "what needs follow up", "owner": "person", "suggested_date": "YYYY-MM-DD or not specified"}}
  ],
  "risks_mentioned": [
    {{"risk": "risk or concern raised", "raised_by": "person or unknown"}}
  ]
}}

TRANSCRIPT:
{transcript}

Return ONLY valid JSON. No explanation. No markdown.
"""


def _build_prompt_preplacement(transcript: str, today: str) -> str:
    """Pre-Placement Talk / Campus Drive prompt."""
    return f"""
Today's date: {today}

Extract placement drive information from this transcript and return this EXACT JSON:

{{
  "company_name": "Company name mentioned in the talk",
  "company_overview": "1-2 sentences about the company",
  "job_roles": [
    {{
      "role": "Job title / position",
      "location": "Work location or Remote",
      "eligible_branches": ["CSE", "ECE"],
      "cgpa_cutoff": "minimum CGPA or not specified",
      "backlogs_allowed": "yes/no/not specified",
      "bond_years": "bond period or not specified"
    }}
  ],
  "ctc_breakdown": {{
    "total_ctc": "total package or not specified",
    "base_salary": "base salary or not specified",
    "stipend": "internship/training stipend or not specified",
    "other_components": ["ESOP", "joining bonus", "relocation"]
  }},
  "selection_process": [
    {{"round": 1, "type": "Online Assessment", "description": "brief description"}},
    {{"round": 2, "type": "Technical Interview", "description": "brief description"}}
  ],
  "deadlines": [
    {{
      "task": "clear description of what to do",
      "date": "YYYY-MM-DD or not specified",
      "event_type": "application_deadline",
      "priority": "high/medium/low"
    }}
  ],
  "key_takeaways": ["Important point 1", "Important point 2"],
  "contact_info": "HR name / email / portal link if mentioned"
}}

For deadlines.event_type use ONLY: application_deadline, test_date, interview_date, result_date, other

TRANSCRIPT:
{transcript}

Return ONLY valid JSON. No explanation. No markdown.
"""


def _build_prompt_academic(transcript: str, today: str) -> str:
    """Lecture / Seminar / Webinar prompt."""
    return f"""
Today's date: {today}

Extract academic lecture/seminar information from this transcript and return this EXACT JSON:

{{
  "lecture_topic": "Main topic of the lecture/seminar",
  "instructor": "Name of the lecturer/presenter or unknown",
  "course_or_event": "Course code, event name, or context",
  "core_concepts": [
    {{"concept": "concept name", "explanation": "1-2 sentence explanation"}}
  ],
  "key_points": ["Important point 1", "Important point 2"],
  "reading_materials": [
    {{"title": "book/paper/link", "type": "textbook/paper/website"}}
  ],
  "assignment_deadlines": [
    {{
      "task": "assignment/project description",
      "date": "YYYY-MM-DD or not specified",
      "event_type": "assignment_due",
      "priority": "high/medium/low"
    }}
  ],
  "exam_dates": [
    {{
      "exam_name": "Quiz 1 / Mid-term / Final",
      "date": "YYYY-MM-DD or not specified",
      "event_type": "exam_date",
      "topics_covered": ["topic1", "topic2"]
    }}
  ],
  "action_items": [
    {{"task": "what student needs to do", "due_date": "YYYY-MM-DD or not specified"}}
  ]
}}

For assignment_deadlines.event_type use ONLY: assignment_due, quiz_date, exam_date, project_due, other

TRANSCRIPT:
{transcript}

Return ONLY valid JSON. No explanation. No markdown.
"""


def _build_prompt_client(transcript: str, today: str) -> str:
    """Client Pitch / Sales meeting prompt."""
    return f"""
Today's date: {today}

Extract client meeting information from this transcript and return this EXACT JSON:

{{
  "meeting_summary": "2-3 sentence overview of the discussion",
  "client_name": "Client company or person name",
  "our_team": ["name1", "name2"],
  "client_requirements": ["requirement 1", "requirement 2"],
  "client_pain_points": ["pain point 1", "pain point 2"],
  "pricing_discussed": {{
    "budget_mentioned": "budget amount or not specified",
    "pricing_model": "subscription/one-time/custom/not specified",
    "notes": "any other pricing context"
  }},
  "agreed_next_steps": [
    {{"task": "what was agreed", "owner": "person/team", "date": "YYYY-MM-DD or not specified",
      "event_type": "follow_up", "priority": "high/medium/low"}}
  ],
  "objections_raised": ["objection 1", "objection 2"],
  "decisions": [
    {{"decision": "what was decided", "made_by": "person"}}
  ],
  "risks_mentioned": [
    {{"risk": "risk raised", "raised_by": "person or unknown"}}
  ]
}}

For agreed_next_steps.event_type use ONLY: proposal_deadline, follow_up, demo_date, contract_deadline, other

TRANSCRIPT:
{transcript}

Return ONLY valid JSON. No explanation. No markdown.
"""


def _build_prompt_auto_classify(transcript: str) -> str:
    """First pass for auto-detect: classify the meeting type."""
    return f"""
Read the first part of this transcript and classify the meeting type.

Return ONLY this JSON:
{{"meeting_type": "corporate"}}

Choose EXACTLY one of: corporate, preplacement, academic, client

Hints:
- preplacement: campus/placement drive, CTC, CGPA, HR, selection rounds, eligibility
- academic: lecture, professor, assignment, exam, quiz, course, syllabus
- client: client, proposal, budget, pitch, demo, pricing, contract
- corporate: team meeting, standup, sprint, project update, action items

TRANSCRIPT EXCERPT:
{transcript[:3000]}

Return ONLY the JSON. Nothing else.
"""


# ══════════════════════════════════════════════════════════════
# MAIN ENTRY POINT
# ══════════════════════════════════════════════════════════════

def extract_insights(transcript: str, meeting_type: str = 'corporate') -> dict:
    """
    Main function — extracts structured insights from transcript.
    Handles input validation, chunking, dedup, normalization, retry.

    Args:
        transcript:   The meeting transcript text (may include speaker labels).
        meeting_type: One of 'corporate', 'preplacement', 'academic', 'client', 'auto'.
                      Defaults to 'corporate' for backwards compatibility.

    Returns:
        Dict with schema-appropriate insight keys.
        Always includes 'meeting_type' key so callers can filter correctly.
    """
    meeting_type = (meeting_type or 'corporate').lower().strip()
    if meeting_type not in MEETING_TYPES:
        print(f"[Extractor] Unknown meeting_type '{meeting_type}' — falling back to 'corporate'")
        meeting_type = 'corporate'

    today = datetime.now().strftime('%Y-%m-%d')
    print(f"[Extractor] Transcript: {len(transcript)} chars | Type: {meeting_type} | Date: {today}")

    # ── Auto-detect: classify first, then re-run with correct type ──
    if meeting_type == 'auto':
        meeting_type = _auto_classify(transcript)
        print(f"[Extractor] Auto-detected meeting type: {meeting_type}")

    # ── Input validation: skip LLM for very short transcripts ──
    word_count = len(transcript.split())
    if word_count < 50:
        print(f"[Extractor] Transcript too short ({word_count} words) — skipping LLM")
        result = _empty_result_for_type(
            meeting_type,
            summary=f"Transcript too short for analysis ({word_count} words). "
                    "At least 50 words are needed for meaningful extraction.",
        )
        result['meeting_type'] = meeting_type
        return result

    chunks = _chunk_transcript(transcript)
    all_insights = []

    for i, chunk in enumerate(chunks):
        print(f"[Extractor] Processing chunk {i+1}/{len(chunks)} [{meeting_type}]...")
        result = _call_groq_with_retries(chunk, today, max_retries=3,
                                         meeting_type=meeting_type)
        if result:
            all_insights.append(result)

    if not all_insights:
        print("[Extractor] All chunks failed — returning empty result")
        result = _empty_result_for_type(meeting_type)
        result['meeting_type'] = meeting_type
        return result

    # Merge if multiple chunks
    merged = _merge_chunked_insights(all_insights, meeting_type) \
             if len(all_insights) > 1 else all_insights[0]

    # Post-processing pipeline
    if meeting_type == 'corporate':
        merged = _ensure_all_keys(merged)
        merged = _normalize_dates(merged, today)
        merged = _normalize_priorities(merged)
        merged = _deduplicate(merged)
    elif meeting_type in ('preplacement', 'client'):
        merged = _normalize_dates_flexible(merged, today)
    elif meeting_type == 'academic':
        merged = _normalize_dates_flexible(merged, today)

    # Always tag with meeting type so calendar_sync can filter correctly
    merged['meeting_type'] = meeting_type

    _log_summary(merged)
    return merged


def _auto_classify(transcript: str) -> str:
    """Ask the LLM to classify the meeting type from the first ~3000 chars."""
    try:
        response = _get_client().chat.completions.create(
            model='openai/gpt-oss-120b',
            messages=[
                {'role': 'system', 'content': 'You classify meeting transcripts. Return ONLY valid JSON.'},
                {'role': 'user', 'content': _build_prompt_auto_classify(transcript)},
            ],
            temperature=0.0,
            max_tokens=50,
        )
        raw = response.choices[0].message.content.strip()
        parsed = _parse_json_robust(raw)
        detected = parsed.get('meeting_type', 'corporate').lower().strip()
        return detected if detected in MEETING_TYPES else 'corporate'
    except Exception as e:
        print(f"[Extractor] Auto-classify failed: {e} — defaulting to 'corporate'")
        return 'corporate'


def translate_insights(insights: dict, source_language: str) -> dict:
    """
    Translate meeting_summary, action_items tasks, and decisions
    from the source language back to English using Groq.
    Only called when the detected language is not English.

    Args:
        insights:        The extracted insights dict.
        source_language: ISO language code (e.g., 'hi', 'es', 'ta').

    Returns:
        Updated insights dict with English translations.
    """
    if not source_language or source_language == 'en':
        return insights

    try:
        # Build a translation payload
        items_to_translate = {
            'meeting_summary': insights.get('meeting_summary', ''),
            'action_items': [a.get('task', '') for a in insights.get('action_items', [])],
            'decisions': [d.get('decision', '') for d in insights.get('decisions', [])],
        }

        prompt = (
            f"Translate the following meeting content from {source_language} to English.\n"
            f"Return ONLY valid JSON with the same structure.\n\n"
            f"Input:\n{json.dumps(items_to_translate, ensure_ascii=False)}\n\n"
            f"Return the translated JSON:"
        )

        response = _get_client().chat.completions.create(
            model="openai/gpt-oss-120b",
            messages=[
                {"role": "system", "content": "You are a professional translator. Return ONLY valid JSON."},
                {"role": "user", "content": prompt},
            ],
            temperature=0.1,
            max_tokens=2000,
        )

        raw = response.choices[0].message.content.strip()
        translated = _parse_json_robust(raw)

        if translated:
            # Apply translations
            if 'meeting_summary' in translated:
                insights['meeting_summary'] = translated['meeting_summary']

            translated_actions = translated.get('action_items', [])
            for i, task_text in enumerate(translated_actions):
                if i < len(insights.get('action_items', [])):
                    insights['action_items'][i]['task'] = task_text

            translated_decisions = translated.get('decisions', [])
            for i, dec_text in enumerate(translated_decisions):
                if i < len(insights.get('decisions', [])):
                    insights['decisions'][i]['decision'] = dec_text

            # Store original language in metadata
            insights['_original_language'] = source_language
            print(f"[Extractor] Translated insights from {source_language} to English [OK]")

    except Exception as e:
        print(f"[Extractor] Translation failed: {e} — keeping original language")

    return insights


# ══════════════════════════════════════════════════════════════
# GROQ API CALLS WITH RETRIES
# ══════════════════════════════════════════════════════════════

def _call_groq_with_retries(transcript: str, today: str, max_retries: int = 3,
                             meeting_type: str = 'corporate') -> dict:
    """
    Call Groq API with up to max_retries attempts.
    Uses the correct prompt builder for the given meeting_type.
    Returns None if all retries fail.
    """
    year = today[:4]

    # Select system prompt and user prompt builder
    if meeting_type == 'preplacement':
        system = SYSTEM_PROMPT_PREPLACEMENT.replace('{year}', year)
        build_fn = _build_prompt_preplacement
        fallback_template = ('{"company_name":"","job_roles":[],"ctc_breakdown":{},'
                             '"selection_process":[],"deadlines":[],"key_takeaways":[]}')
    elif meeting_type == 'academic':
        system = SYSTEM_PROMPT_ACADEMIC.replace('{year}', year)
        build_fn = _build_prompt_academic
        fallback_template = ('{"lecture_topic":"","core_concepts":[],"key_points":[],'
                             '"reading_materials":[],"assignment_deadlines":[],"exam_dates":[]}')
    elif meeting_type == 'client':
        system = SYSTEM_PROMPT_CLIENT.replace('{year}', year)
        build_fn = _build_prompt_client
        fallback_template = ('{"meeting_summary":"","client_name":"","our_team":[],'
                             '"client_requirements":[],"agreed_next_steps":[],"decisions":[]}')
    else:  # corporate (default)
        system = SYSTEM_PROMPT.replace('{year}', year)
        build_fn = _build_prompt
        fallback_template = ('{"meeting_summary":"","participants":[],"deadlines":[],'
                             '"action_items":[],"decisions":[],"key_topics":[],'
                             '"follow_ups":[],"risks_mentioned":[]}')

    for attempt in range(1, max_retries + 1):
        try:
            if attempt == 1:
                response = _get_client().chat.completions.create(
                    model='openai/gpt-oss-120b',
                    messages=[
                        {'role': 'system', 'content': system},
                        {'role': 'user', 'content': build_fn(transcript, today)},
                    ],
                    temperature=0.1,
                    max_tokens=3500,
                )
            elif attempt == 2:
                response = _get_client().chat.completions.create(
                    model='openai/gpt-oss-120b',
                    messages=[
                        {'role': 'system',
                         'content': 'Return ONLY valid JSON. No markdown, no backticks, no explanation.'},
                        {'role': 'user',
                         'content': build_fn(transcript[:6000], today)},
                    ],
                    temperature=0.0,
                    max_tokens=2500,
                )
            else:
                response = _get_client().chat.completions.create(
                    model='openai/gpt-oss-120b',
                    messages=[
                        {'role': 'system', 'content': 'Output ONLY valid JSON. Nothing else.'},
                        {'role': 'user',
                         'content': (
                             f'{fallback_template}\n\n'
                             f'Fill the above JSON from this transcript:\n\n'
                             f'{transcript[:3000]}'
                         )},
                    ],
                    temperature=0.0,
                    max_tokens=2000,
                )

            raw = response.choices[0].message.content.strip()
            print(f"[Extractor] Attempt {attempt} [{meeting_type}]: {len(raw)} chars")

            result = _parse_json_robust(raw)
            if result and isinstance(result, dict) and len(result) > 0:
                return result
            print(f"[Extractor] Attempt {attempt}: parsed but empty — retrying")

        except Exception as e:
            print(f"[Extractor] Attempt {attempt} error: {e}")
            if attempt < max_retries:
                time.sleep(1 * attempt)

    print('[Extractor] All retries exhausted — returning None')
    return None


# ══════════════════════════════════════════════════════════════
# ROBUST JSON PARSING
# ══════════════════════════════════════════════════════════════

def _parse_json_robust(text: str) -> dict:
    """
    Robust JSON extraction from LLM output.

    Strategy:
      1. Try json.loads() directly
      2. Strip ```json and ``` fences, then json.loads()
      3. Find outermost { } using bracket counting, then json.loads()
      4. Fallback to ast.literal_eval()
      5. Return empty dict if all fail
    """
    if not text or not text.strip():
        return {}

    text = text.strip()

    # ── Attempt 1: Direct JSON parse ─────────────────────
    try:
        return json.loads(text)
    except (json.JSONDecodeError, ValueError):
        pass

    # ── Attempt 2: Strip markdown code fences ────────────
    # Handle ```json ... ```, ``` ... ```, or `json ... `
    cleaned = re.sub(r'^```(?:json)?\s*\n?', '', text, flags=re.MULTILINE)
    cleaned = re.sub(r'\n?\s*```\s*$', '', cleaned, flags=re.MULTILINE)
    cleaned = cleaned.strip()

    if cleaned != text:
        try:
            return json.loads(cleaned)
        except (json.JSONDecodeError, ValueError):
            pass

    # ── Attempt 3: Find outermost { } with bracket counting ──
    json_str = _extract_outermost_json(text)
    if json_str:
        try:
            return json.loads(json_str)
        except (json.JSONDecodeError, ValueError):
            # Try fixing common issues
            fixed = _fix_json_common_issues(json_str)
            try:
                return json.loads(fixed)
            except (json.JSONDecodeError, ValueError):
                pass

    # ── Attempt 4: ast.literal_eval fallback ─────────────
    try:
        candidate = json_str or cleaned or text
        result = ast.literal_eval(candidate)
        if isinstance(result, dict):
            return result
    except (ValueError, SyntaxError):
        pass

    # ── Attempt 5: Regex-based { } extraction ────────────
    match = re.search(r'\{.*\}', text, re.DOTALL)
    if match:
        try:
            return json.loads(match.group())
        except (json.JSONDecodeError, ValueError):
            pass

    print(f"[Extractor] WARNING: All JSON parse methods failed. Preview: {text[:200]}")
    return {}


def _extract_outermost_json(text: str) -> str:
    """Find the outermost balanced { } block using bracket counting."""
    depth = 0
    start_idx = -1
    in_string = False
    escape_next = False

    for i, ch in enumerate(text):
        if escape_next:
            escape_next = False
            continue

        if ch == '\\' and in_string:
            escape_next = True
            continue

        if ch == '"' and not escape_next:
            in_string = not in_string
            continue

        if in_string:
            continue

        if ch == '{':
            if depth == 0:
                start_idx = i
            depth += 1
        elif ch == '}':
            depth -= 1
            if depth == 0 and start_idx >= 0:
                return text[start_idx:i + 1]

    return None


def _fix_json_common_issues(json_str: str) -> str:
    """Fix common JSON issues from LLM output."""
    # Remove trailing commas before } or ]
    fixed = re.sub(r',\s*([\]}])', r'\1', json_str)
    # Fix single quotes → double quotes (risky but sometimes necessary)
    # Only do this if there are no double quotes at all
    if '"' not in fixed and "'" in fixed:
        fixed = fixed.replace("'", '"')
    return fixed


# ══════════════════════════════════════════════════════════════
# POST-PROCESSING
# ══════════════════════════════════════════════════════════════

def _deduplicate(insights: dict) -> dict:
    """
    Remove cross-section duplicates using fuzzy matching (difflib).
    Priority: Deadlines > action_items > follow_ups.
    Threshold: 0.85 similarity ratio.
    """
    FUZZY_THRESHOLD = 0.85

    # Step 1: deadline tasks take priority
    deadline_tasks = [
        _normalize_str(d.get('task', ''))
        for d in insights.get('deadlines', [])
    ]

    # Remove action items that fuzzy-match any deadline
    insights['action_items'] = [
        a for a in insights.get('action_items', [])
        if not _fuzzy_match_any(
            _normalize_str(a.get('task', '')), deadline_tasks, FUZZY_THRESHOLD
        )
    ]

    # Step 2: action item tasks take priority over follow_ups
    action_tasks = [
        _normalize_str(a.get('task', ''))
        for a in insights.get('action_items', [])
    ]
    all_priority_tasks = deadline_tasks + action_tasks

    insights['follow_ups'] = [
        f for f in insights.get('follow_ups', [])
        if not _fuzzy_match_any(
            _normalize_str(f.get('topic', '')), all_priority_tasks, FUZZY_THRESHOLD
        )
    ]

    # Step 3: deduplicate within decisions (fuzzy on decision text)
    insights['decisions'] = _deduplicate_list(
        insights.get('decisions', []), key='decision', threshold=FUZZY_THRESHOLD
    )

    # Step 4: deduplicate within key_topics
    insights['key_topics'] = _deduplicate_list(
        insights.get('key_topics', []), key='topic', threshold=FUZZY_THRESHOLD
    )

    # Step 5: deduplicate within risks_mentioned
    insights['risks_mentioned'] = _deduplicate_list(
        insights.get('risks_mentioned', []), key='risk', threshold=FUZZY_THRESHOLD
    )

    # Step 6: deduplicate participants (case-insensitive)
    seen_participants = set()
    unique_participants = []
    for p in insights.get('participants', []):
        p_lower = str(p).lower().strip()
        if p_lower and p_lower not in seen_participants:
            seen_participants.add(p_lower)
            unique_participants.append(p)
    insights['participants'] = unique_participants

    return insights


def _fuzzy_match_any(text: str, candidates: list, threshold: float) -> bool:
    """Check if text fuzzy-matches any candidate above threshold."""
    if not text or not candidates:
        return False
    for candidate in candidates:
        if not candidate:
            continue
        ratio = difflib.SequenceMatcher(None, text, candidate).ratio()
        if ratio >= threshold:
            return True
    return False


def _deduplicate_list(items: list, key: str, threshold: float) -> list:
    """Remove fuzzy duplicates within a list based on a key field."""
    unique = []
    seen_texts = []

    for item in items:
        text = _normalize_str(str(item.get(key, item)))
        if not _fuzzy_match_any(text, seen_texts, threshold):
            seen_texts.append(text)
            unique.append(item)

    return unique


def _normalize_priorities(insights: dict) -> dict:
    """Force all priorities to strictly high/medium/low."""
    valid = {'high', 'medium', 'low'}

    for section in ('deadlines', 'action_items'):
        for item in insights.get(section, []):
            p = str(item.get('priority', '')).lower().strip()
            item['priority'] = p if p in valid else 'medium'

    return insights


def _normalize_dates(insights: dict, today: str) -> dict:
    """
    Normalize common date expressions to YYYY-MM-DD.
    Runs as safety net after LLM (LLM should already do this).
    """
    for section, key in [('deadlines', 'date'),
                          ('action_items', 'due_date'),
                          ('follow_ups', 'suggested_date')]:
        for item in insights.get(section, []):
            raw = item.get(key, '')
            normalized = _parse_date_str(raw, today)
            if normalized:
                item[key] = normalized

    return insights


def _parse_date_str(date_str: str, today_str: str) -> str:
    """Convert a date string to YYYY-MM-DD. Returns original if can't parse."""
    if not date_str:
        return date_str

    cleaned = date_str.strip().lower()
    skip = {'not specified', 'n/a', 'tbd', 'none', 'unknown', ''}
    if cleaned in skip:
        return 'not specified'

    today = datetime.strptime(today_str, '%Y-%m-%d')
    year  = today.year

    # Already in correct format
    if re.match(r'^\d{4}-\d{2}-\d{2}$', cleaned):
        return cleaned

    # Relative expressions
    relative = {
        'today':              today,
        'eod':                today,
        'end of day':         today,
        'asap':               today + timedelta(days=1),
        'tomorrow':           today + timedelta(days=1),
        'day after tomorrow': today + timedelta(days=2),
        'next week':          today + timedelta(weeks=1),
        'in a week':          today + timedelta(weeks=1),
        'in two weeks':       today + timedelta(weeks=2),
        'in 2 weeks':         today + timedelta(weeks=2),
        'next month':         today + timedelta(days=30),
        'in a month':         today + timedelta(days=30),
        'q1':                 datetime(year, 3, 31),
        'q2':                 datetime(year, 6, 30),
        'q3':                 datetime(year, 9, 30),
        'q4':                 datetime(year, 12, 31),
    }

    for phrase, dt in relative.items():
        if phrase in cleaned:
            return dt.strftime('%Y-%m-%d')

    # End of week → Friday
    if 'end of week' in cleaned:
        days = (4 - today.weekday()) % 7
        return (today + timedelta(days=days or 7)).strftime('%Y-%m-%d')

    # End of month
    if 'end of month' in cleaned:
        if today.month == 12:
            dt = datetime(year + 1, 1, 1) - timedelta(days=1)
        else:
            dt = datetime(year, today.month + 1, 1) - timedelta(days=1)
        return dt.strftime('%Y-%m-%d')

    # Standard format attempts
    formats = [
        '%Y-%m-%d', '%m/%d/%Y', '%d/%m/%Y',
        '%B %d, %Y', '%b %d, %Y',
        '%d %B %Y', '%d %b %Y',
        '%B %d %Y', '%m-%d-%Y',
        '%Y/%m/%d', '%d-%m-%Y',
    ]
    for fmt in formats:
        try:
            return datetime.strptime(date_str.strip(), fmt).strftime('%Y-%m-%d')
        except ValueError:
            continue

    # Return original if nothing worked
    return date_str


# ══════════════════════════════════════════════════════════════
# CHUNKING
# ══════════════════════════════════════════════════════════════

CHUNK_OVERLAP = 500  # characters of overlap between chunks


def _chunk_transcript(transcript: str, max_chars: int = 12000) -> list:
    """Split long transcripts into overlapping chunks (500-char overlap)."""
    if len(transcript) <= max_chars:
        return [transcript]

    chunks  = []
    start   = 0
    while start < len(transcript):
        end = start + max_chars
        chunks.append(transcript[start:end])
        start = end - CHUNK_OVERLAP

    print(f"[Extractor] Split into {len(chunks)} chunks ({CHUNK_OVERLAP} char overlap)")
    return chunks


def _merge_chunked_insights(all_insights: list, meeting_type: str = 'corporate') -> dict:
    """Merge insights from multiple chunks, schema-aware per meeting_type."""
    if meeting_type == 'preplacement':
        # Use first chunk for scalar fields, merge lists
        merged = {
            'company_name':      all_insights[0].get('company_name', ''),
            'company_overview':  all_insights[0].get('company_overview', ''),
            'job_roles':         [],
            'ctc_breakdown':     all_insights[0].get('ctc_breakdown', {}),
            'selection_process': all_insights[0].get('selection_process', []),
            'deadlines':         [],
            'key_takeaways':     [],
            'contact_info':      all_insights[0].get('contact_info', ''),
        }
        for ins in all_insights:
            merged['job_roles']     += ins.get('job_roles', [])
            merged['deadlines']     += ins.get('deadlines', [])
            merged['key_takeaways'] += ins.get('key_takeaways', [])
        return merged

    elif meeting_type == 'academic':
        merged = {
            'lecture_topic':        all_insights[0].get('lecture_topic', ''),
            'instructor':           all_insights[0].get('instructor', ''),
            'course_or_event':      all_insights[0].get('course_or_event', ''),
            'core_concepts':        [],
            'key_points':           [],
            'reading_materials':    [],
            'assignment_deadlines': [],
            'exam_dates':           [],
            'action_items':         [],
        }
        for ins in all_insights:
            merged['core_concepts']        += ins.get('core_concepts', [])
            merged['key_points']           += ins.get('key_points', [])
            merged['reading_materials']    += ins.get('reading_materials', [])
            merged['assignment_deadlines'] += ins.get('assignment_deadlines', [])
            merged['exam_dates']           += ins.get('exam_dates', [])
            merged['action_items']         += ins.get('action_items', [])
        return merged

    elif meeting_type == 'client':
        merged = {
            'meeting_summary':       all_insights[0].get('meeting_summary', ''),
            'client_name':           all_insights[0].get('client_name', ''),
            'our_team':              [],
            'client_requirements':   [],
            'client_pain_points':    [],
            'pricing_discussed':     all_insights[0].get('pricing_discussed', {}),
            'agreed_next_steps':     [],
            'objections_raised':     [],
            'decisions':             [],
            'risks_mentioned':       [],
        }
        for ins in all_insights:
            merged['our_team']            += ins.get('our_team', [])
            merged['client_requirements'] += ins.get('client_requirements', [])
            merged['client_pain_points']  += ins.get('client_pain_points', [])
            merged['agreed_next_steps']   += ins.get('agreed_next_steps', [])
            merged['objections_raised']   += ins.get('objections_raised', [])
            merged['decisions']           += ins.get('decisions', [])
            merged['risks_mentioned']     += ins.get('risks_mentioned', [])
        return merged

    else:  # corporate
        merged = {
            'meeting_summary': all_insights[0].get('meeting_summary', ''),
            'participants':    [],
            'deadlines':       [],
            'action_items':    [],
            'decisions':       [],
            'key_topics':      [],
            'follow_ups':      [],
            'risks_mentioned': [],
        }
        for ins in all_insights:
            merged['participants']    += ins.get('participants',    [])
            merged['deadlines']       += ins.get('deadlines',       [])
            merged['action_items']    += ins.get('action_items',    [])
            merged['decisions']       += ins.get('decisions',       [])
            merged['key_topics']      += ins.get('key_topics',      [])
            merged['follow_ups']      += ins.get('follow_ups',      [])
            merged['risks_mentioned'] += ins.get('risks_mentioned', [])
        return merged


# ══════════════════════════════════════════════════════════════
# UTILITIES
# ══════════════════════════════════════════════════════════════

def _ensure_all_keys(data: dict) -> dict:
    """Fill any missing keys with safe defaults."""
    defaults = {
        'meeting_summary': 'Summary not available',
        'participants':    [],
        'deadlines':       [],
        'action_items':    [],
        'decisions':       [],
        'key_topics':      [],
        'follow_ups':      [],
        'risks_mentioned': [],
    }
    for key, val in defaults.items():
        if key not in data:
            data[key] = val
    return data


def _normalize_str(s: str) -> str:
    """Lowercase + strip for comparison."""
    return s.lower().strip()


def _log_summary(data: dict):
    print(
        f"[Extractor] [OK] "
        f"{len(data.get('deadlines', []))} deadlines | "
        f"{len(data.get('action_items', []))} actions | "
        f"{len(data.get('decisions', []))} decisions | "
        f"{len(data.get('key_topics', []))} topics | "
        f"{len(data.get('follow_ups', []))} follow-ups | "
        f"{len(data.get('risks_mentioned', []))} risks"
    )


def _empty_result(summary: str = None) -> dict:
    return {
        'meeting_summary': summary or 'Extraction failed — check GROQ_API_KEY in .env',
        'participants':    [],
        'deadlines':       [],
        'action_items':    [],
        'decisions':       [],
        'key_topics':      [],
        'follow_ups':      [],
        'risks_mentioned': [],
    }


def _empty_result_for_type(meeting_type: str, summary: str = None) -> dict:
    """Return an appropriately-shaped empty result for the given meeting type."""
    msg = summary or 'Extraction failed — check GROQ_API_KEY in .env'
    if meeting_type == 'preplacement':
        return {'company_name': '', 'company_overview': msg, 'job_roles': [],
                'ctc_breakdown': {}, 'selection_process': [], 'deadlines': [],
                'key_takeaways': [], 'contact_info': ''}
    elif meeting_type == 'academic':
        return {'lecture_topic': '', 'instructor': '', 'course_or_event': msg,
                'core_concepts': [], 'key_points': [], 'reading_materials': [],
                'assignment_deadlines': [], 'exam_dates': [], 'action_items': []}
    elif meeting_type == 'client':
        return {'meeting_summary': msg, 'client_name': '', 'our_team': [],
                'client_requirements': [], 'client_pain_points': [],
                'pricing_discussed': {}, 'agreed_next_steps': [],
                'objections_raised': [], 'decisions': [], 'risks_mentioned': []}
    else:
        return _empty_result(summary)


def _normalize_dates_flexible(insights: dict, today: str) -> dict:
    """
    Normalize dates in non-corporate meeting schemas.
    Looks for any list whose items have a 'date' or 'suggested_date' field.
    """
    date_fields = ('date', 'suggested_date', 'due_date')
    for key, value in insights.items():
        if not isinstance(value, list):
            continue
        for item in value:
            if not isinstance(item, dict):
                continue
            for field in date_fields:
                if field in item:
                    item[field] = _parse_date_str(item[field], today)
    return insights
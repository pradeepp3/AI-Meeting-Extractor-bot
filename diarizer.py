"""
Diarizer — Speaker Diarization (pyannote.audio)
==================================================
Identifies who spoke when in a meeting recording.
Uses pyannote.audio pipeline for speaker diarization.

Features:
  - Returns segments with speaker labels and timestamps
  - Aligns Whisper word timestamps with diarization segments
  - Speaker name mapping via Socket.IO interaction
  - Graceful fallback if pyannote is not installed

Requirements:
  - pip install pyannote.audio
  - A Hugging Face token with access to pyannote/speaker-diarization-3.1
  - Set HF_TOKEN in .env

Usage:
    from diarizer import diarize_audio, align_speakers_with_transcript
    segments = diarize_audio('meeting.wav')
    labeled_transcript = align_speakers_with_transcript(segments, word_timestamps)
"""

import os
import warnings
import traceback
from dotenv import load_dotenv

load_dotenv()

# Check if pyannote is available
HAS_PYANNOTE = False
try:
    # Suppress torchcodec DLL warnings — these fire on Windows when pyannote
    # tries to load TorchCodec for audio decoding but the DLLs aren't present.
    # It's harmless: pyannote falls back to soundfile automatically.
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="torchcodec is not installed correctly")
        warnings.filterwarnings("ignore", category=UserWarning, module="pyannote")
        from pyannote.audio import Pipeline as PyannotePipeline
    HAS_PYANNOTE = True
except ImportError:
    print("[Diarizer] pyannote.audio not installed — speaker diarization unavailable")
    print("[Diarizer] Install with: pip install pyannote.audio")


def is_available():
    """Check if speaker diarization is available."""
    return HAS_PYANNOTE and bool(os.getenv("HF_TOKEN"))


def diarize_audio(audio_path, socketio=None):
    """
    Run speaker diarization on a WAV file.

    Args:
        audio_path: Path to the WAV audio file.
        socketio:   Optional Socket.IO instance for progress updates.

    Returns:
        List of segment dicts:
        [
            {
                "speaker": "SPEAKER_00",
                "start": 0.0,
                "end": 4.2,
                "text": ""  # Empty — filled by align_speakers_with_transcript
            },
            ...
        ]
        Returns empty list if pyannote is unavailable or diarization fails.
    """
    if not HAS_PYANNOTE:
        print("[Diarizer] Skipping — pyannote.audio not installed")
        return []

    hf_token = os.getenv("HF_TOKEN")
    if not hf_token:
        print("[Diarizer] Skipping — HF_TOKEN not set in .env")
        print("[Diarizer] Get a token at https://huggingface.co/settings/tokens")
        print("[Diarizer] Grant access to pyannote/speaker-diarization-3.1")
        if socketio:
            socketio.emit('status_update', {
                'step': 'diarizing',
                'message': '⚠️ Speaker diarization skipped — HF_TOKEN not configured',
                'status': 'done',
            })
        return []

    if not os.path.exists(audio_path):
        print(f"[Diarizer] Audio file not found: {audio_path}")
        return []

    try:
        if socketio:
            socketio.emit('status_update', {
                'step': 'diarizing',
                'message': 'Running speaker diarization (identifying who spoke when)...',
                'status': 'running',
            })

        print("[Diarizer] Loading pyannote pipeline...")
        pipeline = PyannotePipeline.from_pretrained(
            "pyannote/speaker-diarization-3.1",
            # pyrefly: ignore [unexpected-keyword]
            use_auth_token=hf_token,
        )

        print(f"[Diarizer] Processing: {audio_path}")
        diarization = pipeline(audio_path)

        # Convert to segment list
        segments = []
        for turn, _, speaker in diarization.itertracks(yield_label=True):
            segments.append({
                'speaker': speaker,
                'start': round(turn.start, 2),
                'end': round(turn.end, 2),
                'text': '',
            })

        # Count unique speakers
        speakers = set(seg['speaker'] for seg in segments)
        print(f"[Diarizer] Found {len(speakers)} speakers, {len(segments)} segments [OK]")

        if socketio:
            socketio.emit('status_update', {
                'step': 'diarizing',
                'message': f'Identified {len(speakers)} speakers, {len(segments)} segments ✓',
                'status': 'done',
            })
            # Emit speaker mapping request so frontend can ask user for names
            socketio.emit('speaker_mapping_request', {
                'speakers': sorted(list(speakers)),
                'segment_count': len(segments),
            })

        return segments

    except Exception as e:
        error_msg = f"Diarization failed: {str(e)}"
        print(f"[Diarizer] ERROR: {error_msg}")
        traceback.print_exc()

        if socketio:
            socketio.emit('status_update', {
                'step': 'diarizing',
                'message': f'⚠️ {error_msg} — proceeding without speaker labels',
                'status': 'done',
            })

        return []


def align_speakers_with_transcript(diarization_segments, word_timestamps):
    """
    Align Whisper word timestamps with diarization segments to assign
    speakers to each word/sentence.

    Args:
        diarization_segments: List from diarize_audio()
                              [{speaker, start, end, text}, ...]
        word_timestamps:      List from transcriber
                              [{word, start, end}, ...]

    Returns:
        Speaker-labeled transcript as a string, e.g.:
          "SPEAKER_00: Hello everyone, let's start.
           SPEAKER_01: Sure, I have the updates."
    """
    if not diarization_segments or not word_timestamps:
        return None

    # Assign each word to a speaker based on timestamp overlap
    labeled_words = []
    for word_info in word_timestamps:
        word_mid = (word_info['start'] + word_info['end']) / 2.0
        best_speaker = _find_speaker_at_time(diarization_segments, word_mid)
        labeled_words.append({
            'word': word_info['word'],
            'speaker': best_speaker or 'UNKNOWN',
            'start': word_info['start'],
            'end': word_info['end'],
        })

    # Build speaker-labeled transcript
    lines = []
    current_speaker = None
    current_words = []

    for lw in labeled_words:
        if lw['speaker'] != current_speaker:
            # Save previous speaker's line
            if current_speaker and current_words:
                lines.append(f"{current_speaker}: {' '.join(current_words)}")
            current_speaker = lw['speaker']
            current_words = [lw['word']]
        else:
            current_words.append(lw['word'])

    # Don't forget the last segment
    if current_speaker and current_words:
        lines.append(f"{current_speaker}: {' '.join(current_words)}")

    return '\n'.join(lines)


def apply_speaker_names(transcript: str, name_mapping: dict) -> str:
    """
    Replace SPEAKER_00, SPEAKER_01, etc. with real names.

    Args:
        transcript:    Speaker-labeled transcript string.
        name_mapping:  Dict like {"SPEAKER_00": "Alice", "SPEAKER_01": "Bob"}

    Returns:
        Transcript with real names substituted.
    """
    if not name_mapping or not transcript:
        return transcript

    result = transcript
    for speaker_id, real_name in name_mapping.items():
        result = result.replace(f"{speaker_id}:", f"{real_name}:")

    return result


def _find_speaker_at_time(segments, timestamp):
    """
    Find which speaker is talking at a given timestamp.
    Returns the speaker label or None.
    """
    best_match = None
    best_overlap = -1

    for seg in segments:
        if seg['start'] <= timestamp <= seg['end']:
            return seg['speaker']

        # If no exact match, find the nearest segment
        if timestamp >= seg['start']:
            distance = timestamp - seg['end']
            if distance >= 0 and (best_overlap < 0 or distance < best_overlap):
                best_overlap = distance
                best_match = seg['speaker']

    return best_match


def get_speaker_count(segments):
    """Get the number of unique speakers detected."""
    if not segments:
        return 0
    return len(set(seg['speaker'] for seg in segments))

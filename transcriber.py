"""
Transcriber — OpenAI Whisper (Production)
============================================
Converts meeting audio (WAV) to text using the local Whisper model.
Uses the 'small' model for better accuracy (vs 'base').

Features:
  - Audio preprocessing: volume normalization + noise reduction via scipy
  - Chunked transcription: splits at silence gaps for long audio
  - Progress callback: emits Socket.IO updates every ~30 seconds of audio
  - Word-level timestamps alongside transcript text
  - Multi-language support with auto-detection
  - Speaker diarization alignment (when diarizer is available)
  - Graceful fallback on any Whisper error

The model is loaded once and cached in memory for subsequent calls.
First load downloads the model (~461 MB for 'small') if not already cached.
"""

import ffmpeg_setup
import os
import time
import wave
import traceback
import numpy as np

try:
    import whisper
except ImportError:
    raise ImportError(
        "openai-whisper is required for transcription.\n"
        "Install with: pip install openai-whisper"
    )

# Optional: scipy for audio preprocessing
try:
    from scipy import signal as scipy_signal
    from scipy.io import wavfile as scipy_wavfile
    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False
    print("[Transcriber] scipy not installed — skipping audio preprocessing")


# ══════════════════════════════════════════════════════════════
# MODEL CACHE
# ══════════════════════════════════════════════════════════════

_model = None
_model_name = None


def _get_model(model_name='small'):
    """Load and cache the Whisper model. Only runs once per session."""
    global _model, _model_name
    if _model is None or _model_name != model_name:
        print(f"[Transcriber] Loading Whisper '{model_name}' model...")
        print("[Transcriber] (First run may download the model — ~461 MB for 'small')")
        _model = whisper.load_model(model_name)
        _model_name = model_name
        print(f"[Transcriber] Model loaded successfully [OK]")
    return _model


# ══════════════════════════════════════════════════════════════
# LANGUAGE CODE MAPPING
# ══════════════════════════════════════════════════════════════

LANGUAGE_MAP = {
    'auto':    None,
    'english': 'en',
    'hindi':   'hi',
    'tamil':   'ta',
    'spanish': 'es',
    'french':  'fr',
    'german':  'de',
    'arabic':  'ar',
    'chinese': 'zh',
    # Direct codes also accepted
    'en': 'en', 'hi': 'hi', 'ta': 'ta', 'es': 'es',
    'fr': 'fr', 'de': 'de', 'ar': 'ar', 'zh': 'zh',
}


# ══════════════════════════════════════════════════════════════
# MAIN ENTRY POINT
# ══════════════════════════════════════════════════════════════

def transcribe_chunk(chunk_path, lang_code=None, offset_seconds=0.0, model=None):
    """
    Transcribe a single short audio chunk (WAV file) and adjust all
    timestamps by `offset_seconds` so they align to the meeting timeline.

    Designed for real-time interval processing during live meetings.
    Reuses the pre-loaded Whisper model to avoid reload overhead.

    Args:
        chunk_path:      Absolute path to the chunk WAV file.
        lang_code:       ISO language code or None for auto-detect.
        offset_seconds:  Seconds since the start of the meeting when
                         this chunk began — used to offset timestamps.
        model:           Pre-loaded Whisper model (optional).
                         If None, _get_model('small') is called.

    Returns:
        dict with keys:
          - text:              Transcript text for this chunk.
          - word_timestamps:   List of {word, start, end} dicts (offset applied).
          - language:          Detected/forced language code.
          - segments:          Whisper segments (offset applied).
          - offset_seconds:    The offset value passed in (for stitching).
          - chunk_path:        The source file path.
    """
    if not os.path.exists(chunk_path):
        print(f"[Transcriber] Chunk not found, skipping: {chunk_path}")
        return {
            'text': '',
            'word_timestamps': [],
            'language': lang_code or 'unknown',
            'segments': [],
            'offset_seconds': offset_seconds,
            'chunk_path': chunk_path,
        }

    if model is None:
        model = _get_model('small')

    try:
        transcribe_kwargs = {
            'fp16': False,
            'verbose': False,
            'word_timestamps': True,
        }
        if lang_code:
            transcribe_kwargs['language'] = lang_code

        result = model.transcribe(chunk_path, **transcribe_kwargs)
        text = result.get('text', '').strip()
        detected_lang = result.get('language', lang_code or 'unknown')

        # Adjust all timestamps by the chunk's offset within the meeting
        adjusted_segments = []
        for seg in result.get('segments', []):
            seg = dict(seg)  # shallow copy to avoid mutating Whisper internals
            seg['start'] = round(seg.get('start', 0) + offset_seconds, 3)
            seg['end'] = round(seg.get('end', 0) + offset_seconds, 3)
            if 'words' in seg:
                adjusted_words = []
                for w in seg['words']:
                    w = dict(w)
                    w['start'] = round(w.get('start', 0) + offset_seconds, 3)
                    w['end'] = round(w.get('end', 0) + offset_seconds, 3)
                    adjusted_words.append(w)
                seg['words'] = adjusted_words
            adjusted_segments.append(seg)

        # Build word-level timestamps from adjusted segments
        word_timestamps = []
        for seg in adjusted_segments:
            for w in seg.get('words', []):
                word_timestamps.append({
                    'word': w.get('word', '').strip(),
                    'start': w.get('start', 0),
                    'end': w.get('end', 0),
                })

        return {
            'text': text,
            'word_timestamps': word_timestamps,
            'language': detected_lang,
            'segments': adjusted_segments,
            'offset_seconds': offset_seconds,
            'chunk_path': chunk_path,
        }

    except Exception as e:
        print(f"[Transcriber] Chunk transcription error at offset {offset_seconds:.1f}s: {e}")
        return {
            'text': '',
            'word_timestamps': [],
            'language': lang_code or 'unknown',
            'segments': [],
            'offset_seconds': offset_seconds,
            'chunk_path': chunk_path,
        }


def stitch_chunks(chunk_results):
    """
    Merge a list of chunk transcription results (from `transcribe_chunk`)
    into a single transcript dict in the same format as `transcribe_audio`.

    Args:
        chunk_results: List of dicts returned by `transcribe_chunk`,
                       ordered by `offset_seconds` (ascending).

    Returns:
        dict with keys: text, word_timestamps, language_detected, segments.
        Returns None if chunk_results is empty.
    """
    if not chunk_results:
        return None

    # Sort by offset just in case chunks arrive out of order
    sorted_results = sorted(chunk_results, key=lambda r: r.get('offset_seconds', 0))

    all_text = []
    all_word_timestamps = []
    all_segments = []
    detected_language = 'unknown'

    for i, result in enumerate(sorted_results):
        text = result.get('text', '').strip()
        if text:
            all_text.append(text)

        all_word_timestamps.extend(result.get('word_timestamps', []))
        all_segments.extend(result.get('segments', []))

        # Use language from the first chunk that detected one
        if detected_language == 'unknown' and result.get('language'):
            detected_language = result['language']

    return {
        'text': ' '.join(all_text),
        'word_timestamps': all_word_timestamps,
        'language_detected': detected_language,
        'segments': all_segments,
    }


def transcribe_audio(audio_path, language='auto', socketio=None):
    """
    Transcribe a WAV audio file to text.

    Args:
        audio_path: Absolute path to the WAV audio file.
        language:   Language name or code ('auto', 'english', 'hindi', 'en', etc.)
                    Set to 'auto' for Whisper's built-in language detection.
        socketio:   Optional Socket.IO instance for progress updates.

    Returns:
        dict with keys:
          - text:              Full transcript as string
          - word_timestamps:   List of {word, start, end} dicts
          - language_detected: ISO language code detected by Whisper
          - segments:          List of segment dicts from Whisper
    """
    if not os.path.exists(audio_path):
        raise FileNotFoundError(f"Audio file not found: {audio_path}")

    file_size_mb = os.path.getsize(audio_path) / (1024 * 1024)
    print(f"[Transcriber] Transcribing: {audio_path} ({file_size_mb:.1f} MB)")

    # Resolve language code
    lang_key = language.lower().strip() if language else 'auto'
    lang_code = LANGUAGE_MAP.get(lang_key, lang_key if len(lang_key) == 2 else None)
    print(f"[Transcriber] Language: {language} -> code: {lang_code or 'auto-detect'}")

    try:
        # ── Step 1: Preprocess audio ─────────────────────────
        processed_path = _preprocess_audio(audio_path)

        # ── Step 2: Get audio duration for progress tracking ─
        audio_duration = _get_audio_duration(processed_path)
        print(f"[Transcriber] Audio duration: {audio_duration:.1f}s")

        # ── Step 3: Transcribe (chunked for long audio) ──────
        model = _get_model('small')

        if audio_duration > 60:  # > 1 minute → chunked transcription
            result = _transcribe_chunked(
                model, processed_path, lang_code, audio_duration, socketio
            )
        else:
            result = _transcribe_single(
                model, processed_path, lang_code, audio_duration, socketio
            )

        # ── Step 4: Build response ───────────────────────────
        transcript_text = result.get('text', '').strip()
        detected_lang = result.get('language', lang_code or 'unknown')

        if not transcript_text:
            transcript_text = "[No speech detected in recording]"

        # Extract word-level timestamps
        word_timestamps = _extract_word_timestamps(result)

        word_count = len(transcript_text.split())
        print(f"[Transcriber] Done — {word_count} words, language: {detected_lang} [OK]")

        # Emit detected language via Socket.IO
        if socketio and lang_code is None:
            socketio.emit('status_update', {
                'step': 'transcribing',
                'message': f'Detected language: {detected_lang}',
                'status': 'running',
            })

        # Cleanup preprocessed temp file
        if processed_path != audio_path and os.path.exists(processed_path):
            try:
                os.remove(processed_path)
            except Exception:
                pass

        return {
            'text': transcript_text,
            'word_timestamps': word_timestamps,
            'language_detected': detected_lang,
            'segments': result.get('segments', []),
        }

    except Exception as e:
        # ── Fallback: return empty result with error ─────────
        error_msg = f"Transcription failed: {str(e)}"
        print(f"[Transcriber] ERROR: {error_msg}")
        traceback.print_exc()

        if socketio:
            socketio.emit('status_update', {
                'step': 'transcribing',
                'message': f'⚠️ {error_msg}',
                'status': 'error',
            })

        return {
            'text': f"[Transcription failed: {str(e)}]",
            'word_timestamps': [],
            'language_detected': 'unknown',
            'segments': [],
        }


# ══════════════════════════════════════════════════════════════
# AUDIO PREPROCESSING
# ══════════════════════════════════════════════════════════════

def _preprocess_audio(audio_path):
    """
    Normalize volume and reduce noise using scipy.
    Returns path to the preprocessed file (or original if scipy unavailable).
    """
    temp_conv_path = None
    if not HAS_SCIPY:
        return audio_path

    try:
        # Check if WAV file. If not, convert it using ffmpeg
        is_wav = True
        try:
            with wave.open(audio_path, 'rb') as wf:
                pass
        except Exception:
            is_wav = False

        if not is_wav:
            print(f"[Transcriber] Non-WAV file detected. Converting to temporary WAV format via FFmpeg...")
            base, _ = os.path.splitext(audio_path)
            temp_conv_path = f"{base}_temp_conv.wav"
            import subprocess
            _ffmpeg_bin = ffmpeg_setup.get_ffmpeg_exe()
            cmd = [_ffmpeg_bin, "-y", "-i", audio_path, "-acodec", "pcm_s16le", "-ar", "16000", "-ac", "1", temp_conv_path]
            # Capture output to avoid cluttering logs
            subprocess.run(cmd, capture_output=True, check=True)
            audio_path = temp_conv_path

        # Read the audio file
        sample_rate, audio_data = scipy_wavfile.read(audio_path)

        if audio_data.dtype != np.int16:
            # Convert to int16 if needed
            if audio_data.dtype == np.float32 or audio_data.dtype == np.float64:
                audio_data = (audio_data * 32767).astype(np.int16)
            else:
                return audio_path  # Can't process this format

        # Convert to float for processing
        audio_float = audio_data.astype(np.float64) / 32768.0

        # ── Volume Normalization (peak normalization) ────────
        peak = np.max(np.abs(audio_float))
        if peak > 0 and peak < 0.95:
            # Normalize to 95% of max to avoid clipping
            audio_float = audio_float * (0.95 / peak)
            print(f"[Transcriber] Volume normalized (peak {peak:.3f} -> 0.95)")

        # ── Simple Noise Reduction (high-pass filter) ────────
        # Remove frequencies below 80 Hz (rumble, HVAC, etc.)
        if sample_rate > 0:
            nyquist = sample_rate / 2.0
            cutoff = 80.0 / nyquist
            if 0 < cutoff < 1:
                b, a = scipy_signal.butter(4, cutoff, btype='high')
                if len(audio_float.shape) == 1:
                    audio_float = scipy_signal.filtfilt(b, a, audio_float)
                else:
                    # Multi-channel: filter each channel
                    for ch in range(audio_float.shape[1]):
                        audio_float[:, ch] = scipy_signal.filtfilt(
                            b, a, audio_float[:, ch]
                        )
                print("[Transcriber] Applied 80Hz high-pass filter")

        # Convert back to int16
        audio_int16 = np.clip(audio_float * 32768, -32768, 32767).astype(np.int16)

        # Save to temp file
        base, ext = os.path.splitext(audio_path)
        if base.endswith("_temp_conv"):
            base = base[:-10]
        processed_path = f"{base}_processed.wav"
        scipy_wavfile.write(processed_path, sample_rate, audio_int16)

        print(f"[Transcriber] Preprocessed audio saved: {processed_path}")
        return processed_path

    except Exception as e:
        print(f"[Transcriber] Preprocessing failed (using original): {e}")
        return audio_path

    finally:
        # Clean up temporary converted file
        if temp_conv_path and os.path.exists(temp_conv_path):
            try:
                os.remove(temp_conv_path)
            except Exception:
                pass


# ══════════════════════════════════════════════════════════════
# TRANSCRIPTION METHODS
# ══════════════════════════════════════════════════════════════

def _transcribe_single(model, audio_path, lang_code, duration, socketio=None):
    """Transcribe a single audio file in one pass."""
    # Emit progress at start
    if socketio:
        socketio.emit('status_update', {
            'step': 'transcribing',
            'message': f'Transcribing {duration:.0f}s of audio...',
            'status': 'running',
        })

    transcribe_kwargs = {
        'fp16': False,
        'verbose': False,
        'word_timestamps': True,
    }
    if lang_code:
        transcribe_kwargs['language'] = lang_code

    result = model.transcribe(audio_path, **transcribe_kwargs)

    return result


def _transcribe_chunked(model, audio_path, lang_code, total_duration, socketio=None):
    """
    Transcribe long audio by splitting at silence gaps.
    Emits progress updates every ~30 seconds of audio processed.
    """
    print(f"[Transcriber] Long audio ({total_duration:.0f}s) — using chunked transcription")

    # Split audio at silence gaps
    chunks = _split_at_silence(audio_path)

    if not chunks:
        # Fallback: just transcribe the whole thing
        print("[Transcriber] No silence gaps found — transcribing whole file")
        return _transcribe_single(model, audio_path, lang_code, total_duration, socketio)

    print(f"[Transcriber] Split into {len(chunks)} chunks")

    all_text = []
    all_segments = []
    detected_language = lang_code or 'unknown'
    processed_duration = 0
    last_progress_emit = 0

    transcribe_kwargs = {
        'fp16': False,
        'verbose': False,
        'word_timestamps': True,
    }
    if lang_code:
        transcribe_kwargs['language'] = lang_code

    for i, (chunk_path, chunk_offset, chunk_duration) in enumerate(chunks):
        try:
            result = model.transcribe(chunk_path, **transcribe_kwargs)

            # Use detected language from first chunk if auto-detecting
            if i == 0 and not lang_code:
                detected_language = result.get('language', 'unknown')

            text = result.get('text', '').strip()
            if text:
                all_text.append(text)

            # Adjust segment timestamps by chunk offset
            for seg in result.get('segments', []):
                seg['start'] += chunk_offset
                seg['end'] += chunk_offset
                if 'words' in seg:
                    for word in seg['words']:
                        word['start'] += chunk_offset
                        word['end'] += chunk_offset
                all_segments.append(seg)

            processed_duration += chunk_duration

            # Emit progress every ~30 seconds of audio
            if socketio and processed_duration - last_progress_emit >= 30:
                pct = int((processed_duration / total_duration) * 100)
                socketio.emit('status_update', {
                    'step': 'transcribing',
                    'message': f'Transcribing... {pct}% ({processed_duration:.0f}/{total_duration:.0f}s)',
                    'status': 'running',
                })
                last_progress_emit = processed_duration

            # Yield control to eventlet hub to allow Flask to respond to incoming status/Socket.IO requests
            time.sleep(0.01)

        except Exception as e:
            print(f"[Transcriber] Chunk {i+1} failed: {e}")
            continue

        finally:
            # Clean up chunk file
            if chunk_path != audio_path and os.path.exists(chunk_path):
                try:
                    os.remove(chunk_path)
                except Exception:
                    pass

    return {
        'text': ' '.join(all_text),
        'segments': all_segments,
        'language': detected_language,
    }


def _split_at_silence(audio_path, min_silence_ms=500, silence_thresh_db=-40,
                       max_chunk_seconds=300):
    """
    Split audio file at silence gaps.
    Returns list of (chunk_path, offset_seconds, duration_seconds).
    Falls back to fixed-interval splitting if pydub is unavailable.
    """
    try:
        from pydub import AudioSegment
        from pydub.silence import detect_silence

        audio = AudioSegment.from_wav(audio_path)
        total_ms = len(audio)

        # Find silence ranges
        silences = detect_silence(
            audio, min_silence_len=min_silence_ms, silence_thresh=silence_thresh_db
        )

        if not silences:
            # No silence found — use fixed intervals
            return _split_fixed_intervals(audio_path, max_chunk_seconds)

        # Build split points at the midpoints of silence ranges
        split_points = [0]
        for start, end in silences:
            midpoint = (start + end) // 2
            # Only split if chunk would be > 30s and < max_chunk_seconds
            if midpoint - split_points[-1] > 30000:
                split_points.append(midpoint)

        # Enforce max chunk size
        refined = [0]
        for pt in split_points[1:]:
            if pt - refined[-1] > max_chunk_seconds * 1000:
                # Insert a split at max_chunk_seconds intervals
                last = refined[-1]
                while pt - last > max_chunk_seconds * 1000:
                    last += max_chunk_seconds * 1000
                    refined.append(min(last, pt))
            else:
                refined.append(pt)
        split_points = refined

        if total_ms not in split_points:
            split_points.append(total_ms)

        # Export chunks
        base, ext = os.path.splitext(audio_path)
        chunks = []
        for i in range(len(split_points) - 1):
            start_ms = split_points[i]
            end_ms = split_points[i + 1]
            chunk = audio[start_ms:end_ms]

            chunk_path = f"{base}_chunk{i}{ext}"
            chunk.export(chunk_path, format='wav')

            offset_s = start_ms / 1000.0
            duration_s = (end_ms - start_ms) / 1000.0
            chunks.append((chunk_path, offset_s, duration_s))

        return chunks

    except ImportError:
        print("[Transcriber] pydub not installed — using fixed-interval splitting")
        return _split_fixed_intervals(audio_path, max_chunk_seconds)

    except Exception as e:
        print(f"[Transcriber] Silence detection failed: {e} — using fixed intervals")
        return _split_fixed_intervals(audio_path, max_chunk_seconds)


def _split_fixed_intervals(audio_path, interval_seconds=300):
    """
    Split audio into fixed-length chunks as a fallback.

    Fixed memory usage: reads `interval_seconds` worth of frames at a time
    rather than loading the entire file into memory at once.
    """
    try:
        with wave.open(audio_path, 'rb') as wf:
            n_channels = wf.getnchannels()
            sample_width = wf.getsampwidth()
            framerate = wf.getframerate()
            n_frames = wf.getnframes()

            if framerate == 0:
                print("[Transcriber] Fixed-interval split: framerate is 0, aborting")
                return []

            # Read at most interval_seconds worth of frames per chunk
            frames_per_chunk = int(framerate * interval_seconds)
            base, ext = os.path.splitext(audio_path)
            chunks = []
            chunk_idx = 0
            frames_read = 0

            while frames_read < n_frames:
                to_read = min(frames_per_chunk, n_frames - frames_read)
                # Streaming read — only `to_read` frames in RAM at a time
                data = wf.readframes(to_read)

                chunk_path = f"{base}_chunk{chunk_idx}{ext}"
                with wave.open(chunk_path, 'wb') as cf:
                    cf.setnchannels(n_channels)
                    cf.setsampwidth(sample_width)
                    cf.setframerate(framerate)
                    cf.writeframes(data)

                offset_s = frames_read / framerate
                duration_s = to_read / framerate
                chunks.append((chunk_path, offset_s, duration_s))

                frames_read += to_read
                chunk_idx += 1

            return chunks

    except Exception as e:
        print(f"[Transcriber] Fixed-interval splitting failed: {e}")
        return []


# ══════════════════════════════════════════════════════════════
# WORD TIMESTAMPS
# ══════════════════════════════════════════════════════════════

def _extract_word_timestamps(result):
    """Extract word-level timestamps from Whisper result."""
    word_timestamps = []

    for segment in result.get('segments', []):
        # Whisper returns word-level timestamps when word_timestamps=True
        for word_info in segment.get('words', []):
            word_timestamps.append({
                'word': word_info.get('word', '').strip(),
                'start': round(word_info.get('start', 0), 2),
                'end': round(word_info.get('end', 0), 2),
            })

    return word_timestamps


# ══════════════════════════════════════════════════════════════
# UTILITY
# ══════════════════════════════════════════════════════════════

def _get_audio_duration(audio_path):
    """Get the duration of a WAV file in seconds."""
    try:
        with wave.open(audio_path, 'rb') as wf:
            return wf.getnframes() / wf.getframerate()
    except Exception:
        return 0.0

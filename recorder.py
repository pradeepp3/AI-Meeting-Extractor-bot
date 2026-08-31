"""
Audio Recorder — WASAPI Loopback (Production)
================================================
Records system audio (what you hear through speakers/headphones)
using pyaudiowpatch on Windows. Runs in a background thread.

Features:
  - Streams audio directly to disk (constant memory usage)
  - Pre-recording ring buffer (captures 2-3 seconds before silence ends)
  - Minimum recording duration guard (never stops before 10 seconds)
  - WAV header validation after save
  - Thread-safe silence tracking for meeting-end detection
  - Robust exception handling — recording thread never dies silently
  - Interval chunk flushing — emits a numbered chunk WAV every N seconds
    so the pipeline can transcribe audio in real-time during the meeting
"""

import os
import wave
import time
import queue
import struct
import threading
import collections
import numpy as np

try:
    import pyaudiowpatch as pyaudio
except ImportError:
    raise ImportError(
        "pyaudiowpatch is required for WASAPI loopback recording.\n"
        "Install with: pip install PyAudioWPatch"
    )


class AudioRecorder:
    """
    Records system audio via WASAPI loopback device.
    Streams to disk in real-time to avoid memory issues.
    Includes a pre-buffer ring that captures the last ~3 seconds
    of audio so the very beginning of speech is never clipped.

    Interval Chunking:
    Every `chunk_interval_seconds` (default 180s / 3 min) the recorder
    saves a numbered WAV segment to `recordings/chunks/` and puts its
    absolute path onto `chunk_queue`. Callers can consume this queue
    in a background thread to transcribe audio in real-time.
    The master WAV file at `output_path` is written continuously in
    parallel — it is always the authoritative complete recording.
    """

    # ── Configuration Constants ──────────────────────────────
    PRE_BUFFER_SECONDS = 3        # Ring buffer duration before recording starts writing
    MIN_RECORDING_SECONDS = 10    # Never allow stop() before this many seconds
    CHUNK_SIZE = 4096             # Frames per audio read (increased to prevent overflows)

    def __init__(self, output_path, silence_threshold_rms=100,
                 chunk_interval_seconds=180):
        """
        Args:
            output_path:              Where to save the master WAV file.
            silence_threshold_rms:    RMS level below which audio counts as silence.
                                      Lower = more sensitive. Default 100 avoids
                                      false triggers from quiet system noise.
            chunk_interval_seconds:   How often (in seconds) to flush an interval
                                      chunk to the chunk_queue. Default 180s (3 min).
                                      Set to 0 or None to disable chunking.
        """
        self.output_path = output_path
        self.silence_threshold_rms = silence_threshold_rms
        self.chunk_interval_seconds = chunk_interval_seconds or 0

        # Recording state
        self._recording = False
        self._thread = None
        self._start_time = None
        self._error = None  # Stores any error from the recording thread

        # Silence tracking (thread-safe)
        self._last_sound_time = time.time()
        self._lock = threading.Lock()

        # Audio format — set from device info during recording
        self._sample_rate = None
        self._channels = None
        self._sample_width = 2  # 16-bit (paInt16)

        # WAV writer — opened in the recording thread
        self._wav_file = None
        self._wav_lock = threading.Lock()
        self._frames_written = 0

        # Pre-recording ring buffer — holds last N seconds of audio chunks
        # so we can flush them when recording starts writing to disk
        self._pre_buffer = None  # Initialized after we know the sample rate
        self._pre_buffer_flushed = False

        # ── Interval Chunk State ─────────────────────────────
        # Queue that receives absolute paths to completed chunk WAV files.
        # Callers should drain this queue from a separate thread.
        self.chunk_queue = queue.Queue()

        # Track chunk index and accumulated frames for current chunk window
        self._chunk_index = 0
        self._chunk_frames = []          # Raw bytes written in this interval
        self._chunk_start_time = None    # Wall-clock start of current chunk window
        self._chunk_offset_seconds = 0.0 # Seconds into the meeting when chunk started

        # Ensure output directory exists
        os.makedirs(os.path.dirname(output_path) or '.', exist_ok=True)

        # Ensure chunks sub-directory exists
        self._chunks_dir = os.path.join(
            os.path.dirname(output_path) or '.', 'chunks'
        )
        os.makedirs(self._chunks_dir, exist_ok=True)

    # ══════════════════════════════════════════════════════════
    # PUBLIC API
    # ══════════════════════════════════════════════════════════

    def start(self):
        """Start recording in a background thread."""
        if self._recording:
            return
        self._recording = True
        self._start_time = time.time()
        self._last_sound_time = time.time()
        self._error = None
        self._frames_written = 0
        self._pre_buffer_flushed = False
        self._chunk_index = 0
        self._chunk_frames = []
        self._chunk_start_time = time.time()
        self._chunk_offset_seconds = 0.0
        self._thread = threading.Thread(target=self._record_loop, daemon=True)
        self._thread.start()
        print("[Recorder] Recording started")

    def stop(self):
        """
        Stop recording and finalize the WAV file on disk.
        Enforces minimum recording duration — blocks until MIN_RECORDING_SECONDS elapsed.
        Flushes any remaining buffered chunk frames to the chunk_queue before stopping.
        """
        if not self._recording:
            return

        # Enforce minimum recording duration
        if self._start_time:
            elapsed = time.time() - self._start_time
            if elapsed < self.MIN_RECORDING_SECONDS:
                wait_time = self.MIN_RECORDING_SECONDS - elapsed
                print(f"[Recorder] Waiting {wait_time:.1f}s to meet minimum recording duration...")
                time.sleep(wait_time)

        self._recording = False
        if self._thread:
            self._thread.join(timeout=15)

        # Force-flush pre-buffer if it was never triggered during recording
        # (happens when audio is very quiet and RMS never exceeded threshold)
        # This ensures we don't lose audio that was captured in the ring buffer
        if not self._pre_buffer_flushed and self._pre_buffer:
            print("[Recorder] Pre-buffer never flushed during recording — force-flushing now")
            self._flush_pre_buffer()

        # Flush the final partial chunk (the tail of the meeting)
        self._flush_final_chunk()

        # Signal the chunk consumer that no more chunks are coming
        self.chunk_queue.put(None)

        # Close the WAV file if it's still open
        with self._wav_lock:
            if self._wav_file is not None:
                try:
                    self._wav_file.close()
                except Exception:
                    pass
                self._wav_file = None

        # Validate the WAV file
        self._validate_wav()

        if self._error:
            print(f"[Recorder] WARNING: Recording had errors: {self._error}")

        print(f"[Recorder] Recording stopped — {self._frames_written} frames written")

    def is_silent(self, threshold_seconds):
        """
        Has the audio been silent for at least `threshold_seconds`?
        Called by platform modules to detect meeting end.
        """
        with self._lock:
            elapsed = time.time() - self._last_sound_time
        return elapsed >= threshold_seconds

    @property
    def silence_duration(self):
        """How many seconds of continuous silence so far."""
        with self._lock:
            return time.time() - self._last_sound_time

    @property
    def recording_duration(self):
        """How many seconds we've been recording."""
        if self._start_time:
            return time.time() - self._start_time
        return 0.0

    @property
    def has_error(self):
        """Whether the recording thread encountered an error."""
        return self._error is not None

    def get_chunk_queue(self):
        """
        Return the chunk queue.
        Each item is either:
          - A dict: {path, chunk_index, offset_seconds, duration_seconds}
          - None:   sentinel meaning recording has fully stopped (no more chunks)
        """
        return self.chunk_queue

    # ══════════════════════════════════════════════════════════
    # INTERNAL: Recording Loop
    # ══════════════════════════════════════════════════════════

    def _record_loop(self):
        """Main recording loop — runs in the background thread."""
        p = None
        stream = None
        keepalive_stream = None

        try:
            p = pyaudio.PyAudio()

            # ── Find WASAPI Loopback Device ──────────────────
            wasapi_info = p.get_host_api_info_by_type(pyaudio.paWASAPI)
            default_speakers = p.get_device_info_by_index(
                wasapi_info['defaultOutputDevice']
            )

            loopback_device = self._find_loopback_device(p, default_speakers)

            if not loopback_device:
                self._error = "No WASAPI loopback device found"
                print(f"[Recorder] ERROR: {self._error}")
                print("[Recorder] Make sure you have audio output devices available.")
                self._write_empty_wav()
                return

            # Set audio format from device
            self._sample_rate = int(loopback_device['defaultSampleRate'])
            self._channels = loopback_device['maxInputChannels']

            print(f"[Recorder] Device: {loopback_device['name']}")
            print(f"[Recorder] Rate: {self._sample_rate} Hz, Channels: {self._channels}")
            if self.chunk_interval_seconds > 0:
                print(f"[Recorder] Interval chunking: every {self.chunk_interval_seconds}s")

            # Initialize the pre-recording ring buffer
            # Number of chunks that fit in PRE_BUFFER_SECONDS
            chunks_per_second = self._sample_rate / self.CHUNK_SIZE
            pre_buffer_size = max(1, int(chunks_per_second * self.PRE_BUFFER_SECONDS))
            self._pre_buffer = collections.deque(maxlen=pre_buffer_size)

            # ── Open WAV file for streaming writes ───────────
            self._wav_file = wave.open(self.output_path, 'wb')
            self._wav_file.setnchannels(self._channels)
            self._wav_file.setsampwidth(self._sample_width)
            self._wav_file.setframerate(self._sample_rate)

            # ── Open Audio Stream ────────────────────────────
            stream = p.open(
                format=pyaudio.paInt16,
                channels=self._channels,
                rate=self._sample_rate,
                input=True,
                input_device_index=loopback_device['index'],
                frames_per_buffer=self.CHUNK_SIZE,
            )

            # ── Start Keepalive Stream ───────────────────────
            # WASAPI loopback pauses when no audio is playing, which clips the 
            # start/end of sentences. Playing continuous silence keeps it active.
            def keepalive_callback(in_data, frame_count, time_info, status):
                return (b'\x00' * (frame_count * self._channels * self._sample_width), pyaudio.paContinue)

            try:
                keepalive_stream = p.open(
                    format=pyaudio.paInt16,
                    channels=self._channels,
                    rate=self._sample_rate,
                    output=True,
                    output_device_index=default_speakers['index'],
                    stream_callback=keepalive_callback,
                    frames_per_buffer=self.CHUNK_SIZE,
                )
                keepalive_stream.start_stream()
                print("[Recorder] Keepalive silence stream started")
            except Exception as e:
                print(f"[Recorder] WARNING: Could not start keepalive stream: {e}")

            # ── Read Loop ────────────────────────────────────
            consecutive_errors = 0
            max_consecutive_errors = 10

            while self._recording:
                try:
                    data = stream.read(self.CHUNK_SIZE, exception_on_overflow=False)
                    consecutive_errors = 0  # Reset on success

                    # Calculate RMS for silence detection
                    audio_array = np.frombuffer(data, dtype=np.int16)
                    rms = float(np.sqrt(np.mean(audio_array.astype(np.float64) ** 2)))

                    is_sound = rms > self.silence_threshold_rms

                    # Update last-sound timestamp if audio is above threshold
                    if is_sound:
                        with self._lock:
                            self._last_sound_time = time.time()

                        # First sound detected — flush the pre-buffer to capture
                        # the 2-3 seconds of audio that came before this moment
                        if not self._pre_buffer_flushed and self._pre_buffer:
                            self._flush_pre_buffer()

                    # If we haven't detected sound yet, accumulate in ring buffer
                    if not self._pre_buffer_flushed:
                        self._pre_buffer.append(data)
                    else:
                        # Normal recording — write to master WAV and chunk buffer
                        with self._wav_lock:
                            if self._wav_file is not None:
                                self._wav_file.writeframes(data)
                                self._frames_written += 1

                        # Accumulate for interval chunking
                        if self.chunk_interval_seconds > 0:
                            self._chunk_frames.append(data)
                            self._maybe_flush_interval_chunk()

                except IOError as e:
                    consecutive_errors += 1
                    if self._recording:
                        print(f"[Recorder] Read error ({consecutive_errors}): {e}")
                    if consecutive_errors >= max_consecutive_errors:
                        self._error = f"Too many consecutive read errors: {e}"
                        print(f"[Recorder] FATAL: {self._error}")
                        break

                except Exception as e:
                    consecutive_errors += 1
                    if self._recording:
                        print(f"[Recorder] Unexpected error ({consecutive_errors}): {e}")
                    if consecutive_errors >= max_consecutive_errors:
                        self._error = f"Recording loop crashed: {e}"
                        break

            # ── Cleanup stream ───────────────────────────────
            if keepalive_stream:
                try:
                    keepalive_stream.stop_stream()
                    keepalive_stream.close()
                except Exception:
                    pass

            if stream:
                try:
                    stream.stop_stream()
                    stream.close()
                except Exception:
                    pass

            # If no sound was ever detected, flush the pre-buffer anyway
            # so we at least have whatever audio was captured
            if not self._pre_buffer_flushed and self._pre_buffer:
                self._flush_pre_buffer()

            # Close and finalize WAV file
            with self._wav_lock:
                if self._wav_file is not None:
                    try:
                        self._wav_file.close()
                    except Exception:
                        pass
                    self._wav_file = None

            if os.path.exists(self.output_path):
                file_size_mb = os.path.getsize(self.output_path) / (1024 * 1024)
                print(f"[Recorder] Saved: {self.output_path} ({file_size_mb:.1f} MB)")

        except Exception as e:
            self._error = f"Fatal recording error: {e}"
            print(f"[Recorder] FATAL: {self._error}")
            import traceback
            traceback.print_exc()

            # Close WAV if partially written
            with self._wav_lock:
                if self._wav_file is not None:
                    try:
                        self._wav_file.close()
                    except Exception:
                        pass
                    self._wav_file = None

            # If no WAV exists at all, create an empty one
            if not os.path.exists(self.output_path):
                self._write_empty_wav()

        finally:
            if p is not None:
                try:
                    p.terminate()
                except Exception:
                    pass

    # ══════════════════════════════════════════════════════════
    # INTERNAL: Interval Chunk Flushing
    # ══════════════════════════════════════════════════════════

    def _maybe_flush_interval_chunk(self):
        """
        Check if the current chunk window has exceeded `chunk_interval_seconds`.
        If so, save the accumulated frames to a numbered WAV file and push
        the path onto the chunk_queue for background transcription.
        Called from the recording loop — must be fast.
        """
        if not self._sample_rate or not self._channels:
            return

        elapsed = time.time() - self._chunk_start_time
        if elapsed < self.chunk_interval_seconds:
            return

        self._save_chunk_to_queue()

    def _save_chunk_to_queue(self):
        """
        Write accumulated chunk frames to a numbered WAV file and enqueue it.
        Resets the chunk accumulator for the next window.
        """
        if not self._chunk_frames or not self._sample_rate or not self._channels:
            # Nothing to flush — just reset the timer
            self._chunk_start_time = time.time()
            return

        chunk_index = self._chunk_index
        offset_seconds = self._chunk_offset_seconds

        # Copy frames to a local list so the recording thread can continue immediately
        frames_to_write = list(self._chunk_frames)

        # Calculate duration from frame count
        frames_per_chunk = sum(
            len(f) // (self._sample_width * self._channels)
            for f in frames_to_write
        )
        duration_seconds = frames_per_chunk / self._sample_rate

        # Build chunk file path
        base_name = os.path.splitext(os.path.basename(self.output_path))[0]
        chunk_filename = f"{base_name}_chunk_{chunk_index:03d}.wav"
        chunk_path = os.path.join(self._chunks_dir, chunk_filename)

        # Define a background writer so disk I/O doesn't block the PyAudio read loop (which causes dropped frames)
        def _writer_thread():
            try:
                with wave.open(chunk_path, 'wb') as cf:
                    cf.setnchannels(self._channels)
                    cf.setsampwidth(self._sample_width)
                    cf.setframerate(self._sample_rate)
                    for frame_data in frames_to_write:
                        cf.writeframes(frame_data)

                chunk_info = {
                    'path': chunk_path,
                    'chunk_index': chunk_index,
                    'offset_seconds': offset_seconds,
                    'duration_seconds': duration_seconds,
                }
                self.chunk_queue.put(chunk_info)
                print(
                    f"[Recorder] Chunk {chunk_index:03d} flushed: "
                    f"{duration_seconds:.1f}s at offset {offset_seconds:.1f}s → {chunk_path}"
                )

            except Exception as e:
                print(f"[Recorder] ERROR flushing chunk {chunk_index}: {e}")

        # Fire and forget the writer thread
        threading.Thread(target=_writer_thread, daemon=True).start()

        # Reset accumulator regardless of success
        self._chunk_index += 1
        self._chunk_offset_seconds += duration_seconds
        self._chunk_frames = []
        self._chunk_start_time = time.time()

    def _flush_final_chunk(self):
        """
        Called by stop() to flush any remaining frames that didn't reach
        the interval boundary. This captures the tail of the meeting.
        """
        if not self.chunk_interval_seconds:
            return
        if self._chunk_frames:
            print("[Recorder] Flushing final partial chunk...")
            self._save_chunk_to_queue()

    def _flush_pre_buffer(self):
        """Write all pre-buffer chunks to the WAV file at once."""
        if self._pre_buffer_flushed:
            return
        self._pre_buffer_flushed = True

        count = len(self._pre_buffer)
        if count == 0:
            return

        with self._wav_lock:
            if self._wav_file is not None:
                for chunk in self._pre_buffer:
                    self._wav_file.writeframes(chunk)
                    self._frames_written += 1
                    # Also accumulate pre-buffer frames into the current chunk window
                    if self.chunk_interval_seconds > 0:
                        self._chunk_frames.append(chunk)

        print(f"[Recorder] Flushed {count} pre-buffer chunks (~{self.PRE_BUFFER_SECONDS}s)")
        self._pre_buffer.clear()

    def _find_loopback_device(self, p, default_speakers):
        """
        Find the WASAPI loopback device matching the default speakers.
        pyaudiowpatch exposes loopback devices with '[Loopback]' suffix
        or an 'isLoopbackDevice' flag.
        """
        target_name = default_speakers['name']

        # First pass: exact match with [Loopback] suffix
        for i in range(p.get_device_count()):
            dev = p.get_device_info_by_index(i)
            if dev['name'] == f"{target_name} [Loopback]":
                return dev

        # Second pass: isLoopbackDevice flag matching speaker name
        for i in range(p.get_device_count()):
            dev = p.get_device_info_by_index(i)
            if (dev.get('isLoopbackDevice', False)
                    and target_name in dev['name']):
                return dev

        # Third pass: any loopback device
        for i in range(p.get_device_count()):
            dev = p.get_device_info_by_index(i)
            if dev.get('isLoopbackDevice', False):
                return dev

        return None

    # ══════════════════════════════════════════════════════════
    # WAV VALIDATION & FALLBACK
    # ══════════════════════════════════════════════════════════

    def _validate_wav(self):
        """
        Validate the WAV file has a correct header and non-zero data.
        If the file is corrupt, attempt to re-write a valid empty WAV.
        """
        if not os.path.exists(self.output_path):
            print("[Recorder] WARNING: WAV file does not exist after recording!")
            self._write_empty_wav()
            return

        file_size = os.path.getsize(self.output_path)
        if file_size < 44:
            print(f"[Recorder] WARNING: WAV file too small ({file_size} bytes) — rewriting header")
            self._write_empty_wav()
            return

        try:
            with open(self.output_path, 'rb') as f:
                header = f.read(12)
                # Check RIFF header
                if header[:4] != b'RIFF' or header[8:12] != b'WAVE':
                    print("[Recorder] WARNING: Invalid WAV header — file may be corrupt")
                    return  # Don't overwrite — might have salvageable audio

            # Try to open and read basic info
            with wave.open(self.output_path, 'rb') as wf:
                n_channels = wf.getnchannels()
                sample_width = wf.getsampwidth()
                framerate = wf.getframerate()
                n_frames = wf.getnframes()

                duration_s = n_frames / framerate if framerate > 0 else 0
                print(f"[Recorder] WAV validated: {n_channels}ch, {framerate}Hz, "
                      f"{sample_width * 8}bit, {duration_s:.1f}s, {n_frames} frames")

                if n_frames == 0:
                    print("[Recorder] WARNING: WAV has 0 frames (empty recording)")

        except Exception as e:
            print(f"[Recorder] WAV validation error: {e}")

    def _write_empty_wav(self):
        """Create an empty WAV file so downstream pipeline steps don't crash."""
        try:
            with wave.open(self.output_path, 'wb') as wf:
                wf.setnchannels(self._channels or 2)
                wf.setsampwidth(self._sample_width)
                wf.setframerate(self._sample_rate or 44100)
                wf.writeframes(b'')
            print("[Recorder] Created empty WAV as fallback")
        except Exception as e:
            print(f"[Recorder] Error creating empty WAV: {e}")

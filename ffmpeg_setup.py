"""
FFmpeg Path and DLL Setup Helper
================================
Dynamically configures FFmpeg path and DLL directories on Windows,
ensuring Whisper and torchcodec can locate executables and shared libraries.
"""

import os
import sys
import glob
import shutil
from pathlib import Path

# Resolved FFmpeg executable path (set after setup_ffmpeg() runs)
_ffmpeg_exe_path = None


def get_ffmpeg_exe():
    """Return the resolved FFmpeg executable path (absolute path or 'ffmpeg' if on PATH)."""
    return _ffmpeg_exe_path or "ffmpeg"


def _add_ffmpeg_dir_to_env(ffmpeg_bin_dir):
    """Add the FFmpeg bin directory to PATH and DLL search paths."""
    path_entries = os.environ.get("PATH", "").split(";")
    if ffmpeg_bin_dir not in path_entries:
        os.environ["PATH"] = ffmpeg_bin_dir + ";" + os.environ.get("PATH", "")
        print("[FFmpeg Setup] Added FFmpeg to PATH environment variable.")

    # Add to DLL search directory (Python 3.8+ on Windows)
    if hasattr(os, "add_dll_directory"):
        try:
            os.add_dll_directory(ffmpeg_bin_dir)
            print("[FFmpeg Setup] Registered DLL directory via os.add_dll_directory() [OK]")
        except Exception as e:
            print(f"[FFmpeg Setup] Error calling os.add_dll_directory: {e}")

    return True


def _ensure_ffmpeg_alias(ffmpeg_exe):
    """Create an ffmpeg.exe alias for binaries that ship under another name."""
    ffmpeg_path = Path(ffmpeg_exe)
    if ffmpeg_path.name.lower() == "ffmpeg.exe":
        return str(ffmpeg_path.parent)

    alias_root = Path(os.environ.get("LOCALAPPDATA", str(Path.home()))) / "AI-Meeting-Extractor-bot" / "ffmpeg"
    alias_root.mkdir(parents=True, exist_ok=True)
    alias_path = alias_root / "ffmpeg.exe"

    try:
        if not alias_path.exists() or alias_path.stat().st_size != ffmpeg_path.stat().st_size:
            shutil.copy2(ffmpeg_path, alias_path)
            print(f"[FFmpeg Setup] Created ffmpeg.exe alias at: {alias_path}")
    except Exception as e:
        print(f"[FFmpeg Setup] Could not create ffmpeg.exe alias: {e}")
        return str(ffmpeg_path.parent)

    return str(alias_root)

def setup_ffmpeg():
    global _ffmpeg_exe_path

    # 1. Check if ffmpeg is already in the system PATH
    system_ffmpeg = shutil.which("ffmpeg")
    if system_ffmpeg:
        print("[FFmpeg Setup] FFmpeg already available in system PATH [OK]")
        _ffmpeg_exe_path = system_ffmpeg
        return True

    # 2. Try the bundled executable shipped by imageio-ffmpeg.
    try:
        import imageio_ffmpeg as _iio_ff
        ffmpeg_exe = _iio_ff.get_ffmpeg_exe()
        if ffmpeg_exe and os.path.exists(ffmpeg_exe):
            print(f"[FFmpeg Setup] Using bundled FFmpeg from imageio-ffmpeg: {ffmpeg_exe}")
            ffmpeg_bin_dir = _ensure_ffmpeg_alias(ffmpeg_exe)
            _add_ffmpeg_dir_to_env(ffmpeg_bin_dir)
            os.environ["IMAGEIO_FFMPEG_EXE"] = ffmpeg_exe
            # Store absolute path so callers can use it directly
            _ffmpeg_exe_path = ffmpeg_exe
            return True
    except ImportError:
        print("[FFmpeg Setup] imageio-ffmpeg not installed. Run: pip install imageio-ffmpeg")
    except Exception as e:
        print(f"[FFmpeg Setup] imageio-ffmpeg lookup failed: {e}")

    print("[FFmpeg Setup] FFmpeg not found in system PATH. Attempting dynamic location...")

    # 3. Try to find the FFmpeg directory under WinGet Packages on Windows
    if sys.platform != "win32":
        print("[FFmpeg Setup] Automatic dynamic location is only supported on Windows.")
        return False

    local_app_data = os.environ.get("LOCALAPPDATA")
    if not local_app_data:
        print("[FFmpeg Setup] LOCALAPPDATA not found in environment variables.")
        return False
        
    winget_packages_dir = os.path.join(local_app_data, "Microsoft", "WinGet", "Packages")
    if not os.path.exists(winget_packages_dir):
        print(f"[FFmpeg Setup] WinGet packages directory does not exist: {winget_packages_dir}")
        return False
        
    # Search for ffmpeg.exe in Gyan.FFmpeg.Shared folders
    search_pattern = os.path.join(winget_packages_dir, "Gyan.FFmpeg.Shared_*", "**", "ffmpeg.exe")
    ffmpeg_paths = glob.glob(search_pattern, recursive=True)
    
    # Fallback to Gyan.FFmpeg (static build) if Gyan.FFmpeg.Shared is not found
    if not ffmpeg_paths:
        search_pattern = os.path.join(winget_packages_dir, "Gyan.FFmpeg*", "**", "ffmpeg.exe")
        ffmpeg_paths = glob.glob(search_pattern, recursive=True)
        
    if not ffmpeg_paths:
        print("[FFmpeg Setup] ffmpeg.exe not found in WinGet Packages. Please install it using winget.")
        return False
        
    # Get the directory containing ffmpeg.exe
    ffmpeg_bin_dir = os.path.dirname(ffmpeg_paths[0])
    _ffmpeg_exe_path = ffmpeg_paths[0]
    print(f"[FFmpeg Setup] Found FFmpeg bin directory: {ffmpeg_bin_dir}")

    return _add_ffmpeg_dir_to_env(ffmpeg_bin_dir)

# Run setup immediately on import to ensure the environment is configured early
setup_ffmpeg()

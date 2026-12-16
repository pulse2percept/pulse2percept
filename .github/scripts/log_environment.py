#!/usr/bin/env python3
"""Print the CI environment in requirements.txt format.

Everything but the installed packages is a comment, so a saved log can be
diffed against another run or passed to `pip install -r`. CPU-only torch
versions (`+cpu`) also require
`--extra-index-url https://download.pytorch.org/whl/cpu`.
"""
import os
import platform
import subprocess
import sys


def output(*cmd):
    """Return the output of a command, or the reason it failed"""
    try:
        return subprocess.run(cmd, check=True, text=True,
                              capture_output=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError) as exc:
        return f"unavailable ({exc})"


def ffmpeg_version():
    """Return the version of the FFmpeg binary used by imageio"""
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_version()
    except Exception as exc:  # noqa: BLE001 - the install may have failed
        return f"unavailable ({exc})"


# On a pull request, the checkout is a merge commit whose subject names the
# head and base commits:
print("# commit :", output("git", "log", "-1", "--format=%H %s"))
print("# python :", sys.version.replace("\n", " "))
print("# os     :", platform.platform())
print("# runner :", os.environ.get("ImageOS", "unknown"),
      os.environ.get("ImageVersion", ""))
print("# ffmpeg :", ffmpeg_version())
# --all adds pip, setuptools, and wheel:
print(output(sys.executable, "-m", "pip", "freeze", "--all"))

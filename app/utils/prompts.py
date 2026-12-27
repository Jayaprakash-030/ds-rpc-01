"""Where the prompts are, and a short code for the exact text of each one.

The code changes with every edit, also one that isn't committed yet. It is the code that Git gives the file,
so "git show 1a2b3c4d" prints that version of the prompt.
"""

import hashlib
from pathlib import Path

PROMPT_DIR = Path(__file__).resolve().parents[1] / "prompts"


def prompt_versions():
    """The file name and code of every prompt, like {"query_router": "1a2b3c4d"}."""
    versions = {}
    for path in sorted(PROMPT_DIR.glob("*.md")):
        text = path.read_bytes()
        versions[path.stem] = hashlib.sha1(b"blob %d\0" % len(text) + text).hexdigest()[:8]
    return versions

"""Rewrite every chat in history/ in the current file format (idempotent; nothing is lost).

Older chats are converted to the slot layout (answer under "response") and thinking/response
are stored as foldable lists of lines. Usage: scripts/rewrite_history.py [--backup DIR]
"""

import argparse
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import core  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--backup", type=Path, help="copy history/*.json here first")
    args = parser.parse_args()
    files = sorted(core.HISTORY_DIR.glob("*.json"))
    if args.backup:
        args.backup.mkdir(parents=True, exist_ok=True)
        for path in files:
            shutil.copy2(path, args.backup / path.name)
    for path in files:
        core.save_session(core.load_session(path.stem))
    print(
        f"Rewrote {len(files)} chats"
        + (f" (originals copied to {args.backup})" if args.backup else "")
    )


if __name__ == "__main__":
    main()

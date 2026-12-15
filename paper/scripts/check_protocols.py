"""Verify the protocol checksums; see protocols/README.md for the published texts that differ."""

import hashlib
import sys
from pathlib import Path

PROTOCOLS = Path(__file__).resolve().parents[1] / "protocols"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    failed = False
    for record in sorted(PROTOCOLS.glob("*/PROTOCOL.sha256")):
        folder = record.parent
        recorded = record.read_text().split()[0]
        texts = [p for p in folder.glob("PROTOCOL*") if p.suffix != ".sha256"]
        match = next((p for p in texts if digest(p) == recorded), None)
        published = folder / "PUBLISHED.sha256"
        if match:
            status = f"recorded checksum verified ({match.name})"
        elif published.exists():
            expected, name = published.read_text().split()
            if digest(folder / name) == expected:
                status = f"published text verified; recorded checksum {recorded[:12]}... not recomputable"
            else:
                status, failed = "FAILED", True
        else:
            status, failed = "FAILED", True
        print(f"{folder.name}: {status}")
    sys.exit(failed)


if __name__ == "__main__":
    main()

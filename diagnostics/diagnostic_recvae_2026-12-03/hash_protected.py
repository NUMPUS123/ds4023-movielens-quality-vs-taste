"""sha256 of every file under the protected paths (relative to 'ML project/').

    python -B hash_protected.py before|after
"""
import hashlib
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]                                   # .../ML project


def lines():
    out = []
    for rel in (HERE / "protected_paths.txt").read_text().split():
        p = ROOT / rel
        files = [p] if p.is_file() else sorted(q for q in p.rglob("*") if q.is_file())
        assert files, f"missing protected path {rel}"
        out += [f"{hashlib.sha256(f.read_bytes()).hexdigest()}  {f.relative_to(ROOT)}" for f in files]
    return sorted(out, key=lambda s: s[66:])


if __name__ == "__main__":
    which = sys.argv[1]
    L = lines()
    (HERE / f"hashes_{which}.sha256").write_text("\n".join(L) + "\n")
    print(f"{len(L)} protected files hashed -> hashes_{which}.sha256")
    if which == "after":
        same = (HERE / "hashes_before.sha256").read_text() == (HERE / "hashes_after.sha256").read_text()
        print("UNCHANGED" if same else "CHANGED")
        sys.exit(0 if same else 1)

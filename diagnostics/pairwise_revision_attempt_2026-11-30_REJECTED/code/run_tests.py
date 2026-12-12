"""Run all tests without pytest:  python run_tests.py   (pytest also works)."""

import importlib
import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

failed = passed = 0
for mod_name in ("test_data", "test_models", "test_hybrid_models", "test_official", "test_pairwise"):
    mod = importlib.import_module(mod_name)
    for name in sorted(n for n in dir(mod) if n.startswith("test_")):
        try:
            getattr(mod, name)()
            passed += 1
            print(f"PASS {mod_name}.{name}")
        except Exception:
            failed += 1
            print(f"FAIL {mod_name}.{name}")
            traceback.print_exc()
print(f"\n{passed} passed, {failed} failed")
sys.exit(1 if failed else 0)

"""Offline tests for fetch_wikipedia (no network). Run: python -B tests/test_fetch_offline.py"""
import os, sys
from pathlib import Path
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import fetch_wikipedia as F

TXT = """Toy Story is a 1995 film.

== Plot ==
Woody is a toy.
He meets Buzz.

=== Escape ===
They escape from Sid.

== Cast ==
Tom Hanks as Woody
"""

def test_plot_section_with_subsection():
    h, t = F.plot_section(TXT)
    assert h == "Plot" and t == "Woody is a toy. He meets Buzz. Escape. They escape from Sid."

def test_other_headings_and_missing():
    assert F.plot_section("Lead.\n== Synopsis ==\nA story.\n")[1] == "A story."
    assert F.plot_section("Lead only.\n== Cast ==\nX\n") == (None, None)
    assert F.plot_section("Lead.\n== Plot analysis ==\nNot a plot heading.\n") == (None, None)

def test_lead_never_used():
    h, t = F.plot_section("A lead that describes the premise.\n== Reception ==\nGood.\n")
    assert h is None and t is None

def test_contact_guard_refuses_missing_and_placeholders():
    for bad in ("", "[your email address]", "<email>", "your email here"):
        os.environ["WIKIMEDIA_CONTACT"] = bad
        try:
            F.user_agent()
        except SystemExit:
            continue
        raise AssertionError(f"accepted {bad!r}")
    os.environ["WIKIMEDIA_CONTACT"] = "someone@example.org"
    ua = F.user_agent()
    assert ua.startswith("DS4023-synopsis-diagnostic-bot/0.1 (someone@example.org) Python-urllib/")
    del os.environ["WIKIMEDIA_CONTACT"]

if __name__ == "__main__":
    n = 0
    for k, f in sorted(globals().items()):
        if k.startswith("test_"):
            f(); n += 1; print("PASS", k)
    print(f"{n} passed")

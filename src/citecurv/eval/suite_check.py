"""The verdict on a whole-suite pytest run in a Colab session (the K0 cell of notebooks/50_eval.ipynb).

The eval install does not install pyalex, so the 11 tests of tests/test_openalex.py and tests/test_slice_query.py
that import it fail there (C0 2026-11-25, D0 2026-11-30, K0 2026-12-22). D0 allowed every failure of those two files.
K0 allows a failure only when it is in one of those files AND its own section of pytest's output names the missing
pyalex. The short summary line is not enough: pytest cuts it to the terminal width, and for a test that imports
pyalex inside `pytest.warns` it names "DID NOT WARN" instead. Every other failure, and a failure whose section
cannot be found, keeps the verdict at FAIL.
"""

from __future__ import annotations

import re

PYALEX_FILES = ("tests/test_openalex.py", "tests/test_slice_query.py")
PYALEX_CAUSE = "ModuleNotFoundError: No module named 'pyalex'"

_FAILED = re.compile(r"^(?:FAILED|ERROR) (\S+)", re.M)
_HEADER = re.compile(r"^_+ (\S.*?) _+$")


def failure_sections(out: str) -> dict[str, list[str]]:
    """{section title: [section texts]} of pytest's FAILURES and ERRORS blocks. A section starts at a title line
    (`____ name ____`) and ends at the next title or at a `===` line. The `_ _ _` separators inside a traceback are
    not titles."""
    sections: dict[str, list[str]] = {}
    title, body = None, []

    def close():
        if title is not None:
            sections.setdefault(title, []).append("\n".join(body))

    for line in out.splitlines():
        m = _HEADER.match(line)
        if m and set(m.group(1)) - {"_", " "}:
            close()
            title, body = m.group(1), []
        elif line.startswith("="):
            close()
            title, body = None, []
        elif title is not None:
            body.append(line)
    close()
    return sections


def _titles(test_id: str) -> tuple[str, ...]:
    """The section titles pytest gives a failed or errored test id."""
    if "::" not in test_id:
        return (f"ERROR collecting {test_id}",)
    name = test_id.split("::", 1)[1].replace("::", ".")
    return name, f"ERROR at setup of {name}", f"ERROR at teardown of {name}"


def suite_verdict(out: str, allowed_files=PYALEX_FILES, cause=PYALEX_CAUSE) -> dict:
    """{summary, failed, allowed, other, ok} of one pytest run's text (run with -rA so every FAILED and ERROR line
    is listed). ok: pytest printed a summary line, the run did not time out, and every failure is allowed."""
    failed = sorted(set(_FAILED.findall(out)))
    sections = failure_sections(out)
    allowed, other = [], []
    for test_id in failed:
        texts = [t for title in _titles(test_id) for t in sections.get(title, [])]
        ok = test_id.startswith(tuple(allowed_files)) and bool(texts) and all(cause in t for t in texts)
        (allowed if ok else other).append(test_id)
    summary = next((line for line in reversed(out.splitlines()) if " passed" in line or " failed" in line), None)
    return {"summary": summary if summary is not None else out[-300:], "failed": failed, "allowed": allowed,
            "other": other, "ok": summary is not None and "TIMEOUT" not in out and not other}

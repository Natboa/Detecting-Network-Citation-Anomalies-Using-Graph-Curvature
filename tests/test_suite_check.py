"""The suite verdict of the Colab K0 cell: only failures caused by the missing pyalex are allowed (C0 and D0 allowed
the same 11 tests by file; K0 also reads the cause from each failure's own section of pytest's output)."""

from citecurv.eval.suite_check import PYALEX_CAUSE, PYALEX_FILES, suite_verdict

PYALEX_SECTION = """\
_ test_client_bearer_mode_sends_header_not_param _

    def test_client_bearer_mode_sends_header_not_param():
        with pytest.warns(UserWarning):
>           import pyalex
E           ModuleNotFoundError: No module named 'pyalex'

During handling of the above exception, another exception occurred:
_ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _

E       Failed: DID NOT WARN. No warnings of type (<class 'UserWarning'>,) were emitted.
"""
PLAIN_PYALEX = """\
______________________ test_default_fetch_bearer_mode_group_by_query ______________________

>   import pyalex
E   ModuleNotFoundError: No module named 'pyalex'
"""
OTHER_SECTION = """\
______________________ test_default_period_is_unchanged ______________________

>       assert _sha(a) == GOLDEN
E       AssertionError: assert '8ef4' == '2748'
"""
ASSERT_IN_PYALEX_FILE = """\
______________________ test_http_errors_carry_status_and_never_the_key ______________________

>       assert err.status == 429
E       AssertionError: assert 500 == 429
"""


def _out(sections, summary_lines, last):
    return ("....F..F\n" + "=" * 30 + " FAILURES " + "=" * 30 + "\n" + "".join(sections) + "=" * 20
            + " short test summary info " + "=" * 20 + "\nPASSED tests/test_x.py::test_ok\n"
            + "".join(line + "\n" for line in summary_lines) + last + "\n")


BEARER = "FAILED tests/test_openalex.py::test_client_bearer_mode_sends_header_not_param"
FETCH = "FAILED tests/test_slice_query.py::test_default_fetch_bearer_mode_group_by_query - ModuleNotFou..."
PERIOD = "FAILED tests/test_inject_period.py::test_default_period_is_unchanged - AssertionError: assert..."


def test_only_pyalex_failures_pass():
    # broken: K0 saying FAIL on the 11 tests the eval install cannot run (the 2026-12-22 K0 run)
    v = suite_verdict(_out([PYALEX_SECTION, PLAIN_PYALEX], [BEARER, FETCH], "2 failed, 1 passed in 1.00s"))
    assert v["ok"] is True
    assert v["allowed"] == ["tests/test_openalex.py::test_client_bearer_mode_sends_header_not_param",
                            "tests/test_slice_query.py::test_default_fetch_bearer_mode_group_by_query"]
    assert v["other"] == [] and v["summary"] == "2 failed, 1 passed in 1.00s"


def test_a_failure_outside_the_pyalex_files_fails():
    # broken: an allowance that lets a real failure through beside the pyalex ones
    v = suite_verdict(_out([PYALEX_SECTION, OTHER_SECTION], [BEARER, PERIOD], "2 failed, 1 passed in 1.00s"))
    assert v["ok"] is False
    assert v["other"] == ["tests/test_inject_period.py::test_default_period_is_unchanged"]
    assert v["allowed"] == ["tests/test_openalex.py::test_client_bearer_mode_sends_header_not_param"]


def test_another_cause_inside_a_pyalex_file_fails():
    # broken: D0's rule by file alone, which would let any failure of test_openalex.py through
    line = "FAILED tests/test_openalex.py::test_http_errors_carry_status_and_never_the_key - AssertionError"
    v = suite_verdict(_out([ASSERT_IN_PYALEX_FILE, PLAIN_PYALEX], [line, FETCH], "2 failed in 1.00s"))
    assert v["ok"] is False
    assert v["other"] == ["tests/test_openalex.py::test_http_errors_carry_status_and_never_the_key"]


def test_the_cause_of_the_next_section_is_not_lent_to_the_one_before():
    # broken: a section split on the "_ _ _" traceback separator, or a section that runs on into the next one
    line = "FAILED tests/test_openalex.py::test_http_errors_carry_status_and_never_the_key"
    v = suite_verdict(_out([ASSERT_IN_PYALEX_FILE, PYALEX_SECTION], [line, BEARER], "2 failed in 1.00s"))
    assert v["other"] == ["tests/test_openalex.py::test_http_errors_carry_status_and_never_the_key"]
    assert v["allowed"] == ["tests/test_openalex.py::test_client_bearer_mode_sends_header_not_param"]


def test_a_failure_with_no_section_fails():
    # broken: allowing a pyalex-file failure whose cause cannot be read
    v = suite_verdict(_out([], [BEARER], "1 failed in 1.00s"))
    assert v["ok"] is False and v["other"] == [BEARER.split()[1]]


def test_setup_errors_collection_errors_and_class_tests_are_matched():
    # broken: an ERROR line (setup or collection) or a class test id never matched to its section
    sections = [
        "_____ ERROR at setup of test_lookup_labeled_works_retries_a_too_fast_429 _____\n"
        "E   ModuleNotFoundError: No module named 'pyalex'\n",
        "_____ ERROR collecting tests/test_openalex.py _____\nE   ModuleNotFoundError: No module named 'pyalex'\n",
        "_____ TestClient.test_p[2] _____\nE   ModuleNotFoundError: No module named 'pyalex'\n",
    ]
    lines = ["ERROR tests/test_slice_query.py::test_lookup_labeled_works_retries_a_too_fast_429",
             "ERROR tests/test_openalex.py", "FAILED tests/test_openalex.py::TestClient::test_p[2] - Mod..."]
    v = suite_verdict(_out(sections, lines, "1 failed, 2 errors in 1.00s"))
    assert v["ok"] is True and len(v["allowed"]) == 3 and v["other"] == []


def test_a_timeout_or_no_summary_fails():
    # broken: a suite that never finished read as a clean one
    assert suite_verdict("TIMEOUT: the suite did not finish inside MAX_HOURS")["ok"] is False
    assert suite_verdict("")["ok"] is False
    assert suite_verdict("PASSED tests/x.py::t\n1 passed in 1.0s\n")["ok"] is True


def test_the_allowance_is_the_pyalex_one():
    assert PYALEX_FILES == ("tests/test_openalex.py", "tests/test_slice_query.py")
    assert PYALEX_CAUSE == "ModuleNotFoundError: No module named 'pyalex'"

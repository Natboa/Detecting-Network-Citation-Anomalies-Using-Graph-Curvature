# X3 records parse check (stage U, the head's order of 2026-12-28 18:5x): read only, before x3_finish_cell.py.
# Every u/records/**/*.json must parse as JSON. Prints counts and the names of files that do not parse; never a
# value from inside a file. Writes nothing, deletes nothing. The body sits in one function, deleted in `finally`.
def _x3_parse_check(full="/content/drive/MyDrive/citecurv/full"):
    import json as _json
    from pathlib import Path as _Path

    rec = _Path(full) / "eval" / "learner" / "u" / "records"
    if not rec.is_dir():
        print(f"PARSE CHECK REFUSED: {rec} is not a folder")
        return
    files = sorted(p for p in rec.rglob("*") if p.is_file())
    jsons = [p for p in files if p.suffix == ".json"]
    other = [p.relative_to(rec).as_posix() for p in files if p.suffix != ".json"]
    bad = []
    for p in jsons:
        try:
            _json.loads(p.read_bytes().decode("utf-8"))
        except Exception as e:  # noqa: BLE001 - the kind of failure is printed, never the content
            bad.append(f"{p.relative_to(rec).as_posix()} ({type(e).__name__}, {p.stat().st_size} bytes)")
    summary = "summary.json present" if (rec / "summary.json").exists() else "summary.json absent"
    print(f"PARSE CHECK | json files {len(jsons)} | parse OK {len(jsons) - len(bad)} | do not parse {len(bad)}"
          f" | other files {len(other)} | {summary}")
    for b in bad:
        print(f"DOES NOT PARSE {b}")
    for o in other:
        print(f"NOT JSON {o}")
    print("PARSE CHECK " + ("PASS" if not bad and not other else "STOP: tell the head, delete nothing"))


# --- call (the tests run the text above this line only) ---
try:
    _x3_parse_check()
finally:
    del _x3_parse_check

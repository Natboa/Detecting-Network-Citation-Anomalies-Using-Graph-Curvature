"""Laptop side of the X3 copy (stage U, written 2026-12-28): unpack the downloaded zip into a new empty folder and
check every file. Run with python -I:

    python -I x3_copy_verify.py <zip> <expected zip sha256 from the page's ZIP line> <new empty folder>

Checks: the zip's sha256 equals the page's; COPY_LIST.txt is in it; every member is a plain relative path; every
member's bytes and sha256 equal its COPY_LIST.txt line; every member that manifest_X3.json or a manifest_X2.json in the
zip lists equals it; every manifest_X3.json key under u/records, u/report_tables or spec_X3.json is in the zip. Prints
counts and paths only, never a file's content. Exit code 0 only when everything is equal.
"""
import hashlib
import json
import sys
import zipfile
from pathlib import Path, PurePosixPath


def verify(zip_path, want_sha, dest) -> int:
    zip_path, dest = Path(zip_path), Path(dest)
    problems = []
    zb = zip_path.read_bytes()
    zsha = hashlib.sha256(zb).hexdigest()
    print(f"ZIP {zip_path.name} | bytes {len(zb)} | sha256 {zsha} | page {'EQUAL' if zsha == want_sha else 'DIFFERS'}")
    if zsha != want_sha:
        problems.append("zip sha256 differs from the page")
    if dest.exists() and any(dest.iterdir()):
        print(f"REFUSED: {dest} is not empty")
        return 2
    with zipfile.ZipFile(zip_path) as z:
        names = z.namelist()
        for n in names:
            pp = PurePosixPath(n)
            if pp.is_absolute() or ".." in pp.parts or "\\" in n or ":" in n:
                print(f"REFUSED: member name {n!r} is not a plain relative path")
                return 2
        if "COPY_LIST.txt" not in names:
            print("REFUSED: COPY_LIST.txt is missing")
            return 2
        lines = z.read("COPY_LIST.txt").decode("utf-8").splitlines()
        expect = {}
        for ln in lines:
            parts = [p.strip() for p in ln.split(" | ")]
            key = parts[0][len("FILE "):]
            expect[key] = (int(parts[1].split()[1]), parts[2].split()[1], parts[3])
        members = [n for n in names if n != "COPY_LIST.txt"]
        if sorted(members) != sorted(expect):
            problems.append(f"members and COPY_LIST.txt differ: {sorted(set(members) ^ set(expect))[:5]}")
        dest.mkdir(parents=True, exist_ok=True)
        for n in members:
            data = z.read(n)
            target = dest.joinpath(*PurePosixPath(n).parts)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
            h = hashlib.sha256(target.read_bytes()).hexdigest()
            if n in expect and (len(data), h) != expect[n][:2]:
                problems.append(f"{n}: bytes or sha256 differ from COPY_LIST.txt")
        x3_key = "eval/learner/u/manifest_X3.json"
        listed = json.loads(z.read(x3_key).decode("utf-8"))["files"] if x3_key in names else {}
        if not listed:
            problems.append("manifest_X3.json missing or empty in the zip")
        x2 = {}
        for n in members:
            if n.endswith("/manifest_X2.json"):
                x2.update(json.loads(z.read(n).decode("utf-8")).get("files") or {})
    n_x3 = n_x2 = 0
    for n in members:
        h = hashlib.sha256(dest.joinpath(*PurePosixPath(n).parts).read_bytes()).hexdigest()
        if n in listed:
            n_x3 += 1
            if listed[n] != h:
                problems.append(f"{n}: differs from manifest_X3.json")
        elif n in x2:
            n_x2 += 1
            if x2[n] != h:
                problems.append(f"{n}: differs from manifest_X2.json")
    need = [k for k in listed if k.startswith(("eval/learner/u/records/", "eval/learner/u/report_tables/"))
            or k == "eval/learner/u/spec_X3.json"]
    absent = [k for k in need if k not in members]
    if absent:
        problems.append(f"{len(absent)} files manifest_X3.json lists under records, report_tables or spec are not in "
                        f"the zip, e.g. {absent[:3]}")
    print(f"members {len(members)} | equal to COPY_LIST.txt {len(members) - sum('COPY_LIST' in p for p in problems)} "
          f"| checked against manifest_X3.json {n_x3} | against manifest_X2.json {n_x2} | not listed "
          f"{len(members) - n_x3 - n_x2}")
    for p in problems:
        print("PROBLEM", p)
    print("VERIFY", "ALL EQUAL" if not problems else f"{len(problems)} PROBLEMS")
    return 0 if not problems else 1


if __name__ == "__main__":
    sys.exit(verify(sys.argv[1], sys.argv[2], sys.argv[3]))

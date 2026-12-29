# SCRATCH (stage U, written 2026-12-28 on the laptop, not run on Colab): the byte copy of X3's files and of the
# stage's small X2 files, after eval/learner/u/manifest_X3.json exists. Colab's scratch page only, on a plain CPU
# runtime with Drive mounted, never on X3's page or runtime; only on the head's GO and Maor's yes to the download.
# Reads Drive only. Writes one zip on the runtime's own disk (/content, not Drive) and asks the browser to download it
# once. Prints per file its path, bytes, sha256 and whether a manifest lists it; prints no file's content, so no score
# reaches the page. Refuses, before any zip is written, when the manifest is missing or is not X3's of stage U, when a
# file it lists (the three feature tables included) is missing or differs, when a file under u/records or
# u/report_tables is not in it or is a .tmp, when a file to copy is missing, when a file to copy that manifest_X3.json
# or a manifest_X2.json lists differs from it, when the zip exists already, or when the files together or the zip
# itself are larger than max_bytes (10 MB, the size Maor's card names; the zip check comes before any download).
# The whole body runs in one function, called once and then deleted.
def _x3_copy(full="/content/drive/MyDrive/citecurv/full", out_dir="/content", download=True, max_bytes=10_000_000):
    import hashlib
    import json
    import zipfile
    from pathlib import Path

    full = Path(full)
    learn = full / "eval" / "learner"
    u = learn / "u"

    def rel(p):
        return Path(p).relative_to(full).as_posix()

    def sha_path(p):
        h = hashlib.sha256()
        with open(p, "rb") as f:
            for block in iter(lambda: f.read(1 << 20), b""):
                h.update(block)
        return h.hexdigest()

    def refuse(why, items=()):
        for it in items:
            print("  REFUSED ITEM", it, flush=True)
        raise RuntimeError(f"X3 COPY REFUSED: {why}; nothing zipped, nothing downloaded")

    mpath = u / "manifest_X3.json"
    if not mpath.is_file():
        refuse("eval/learner/u/manifest_X3.json does not exist")
    man = json.loads(mpath.read_text(encoding="utf-8"))
    if man.get("step") != "X3" or man.get("stage") != "U":
        refuse(f"manifest_X3.json says step {man.get('step')!r}, stage {man.get('stage')!r}, not X3 and U")
    listed = man.get("files") or {}
    reals = [int(r) for r in man.get("realisations") or []]
    if not listed or not reals:
        refuse("manifest_X3.json lists no files or no realisations")
    print(f"MANIFEST manifest_X3.json | files listed {len(listed)} | realisations {reals} | commit {man.get('commit')} | "
          f"written_utc {man.get('written_utc')} | n_records {man.get('n_records')}", flush=True)

    x2 = {}
    for r in reals:
        p = u / f"inj{r}" / "manifest_X2.json"
        if not p.is_file():
            refuse(f"u/inj{r}/manifest_X2.json does not exist")
        x2.update(json.loads(p.read_text(encoding="utf-8")).get("files") or {})

    # every file manifest_X3.json lists, checked on Drive (the feature tables are checked here and not copied)
    bad = []
    for key in sorted(listed):
        p = full / key
        if not p.is_file():
            bad.append(f"{key} | missing")
        elif sha_path(p) != listed[key]:
            bad.append(f"{key} | differs from manifest_X3.json")
    if bad:
        refuse(f"{len(bad)} files listed in manifest_X3.json are missing or differ", bad)
    n_tables = sum(1 for k in listed if k.startswith("eval/learner/u/tables/"))
    print(f"CHECKED ON DRIVE all {len(listed)} files manifest_X3.json lists ({n_tables} of them under u/tables/, "
          "not copied): EQUAL", flush=True)

    out_files = sorted(f for d in ("records", "report_tables") for f in (u / d).rglob("*") if f.is_file())
    tmp = [rel(f) for f in out_files if f.name.endswith(".tmp")]
    unlisted = [rel(f) for f in out_files if rel(f) not in listed and not f.name.endswith(".tmp")]
    if tmp or unlisted:
        refuse(f"{len(tmp)} .tmp files and {len(unlisted)} files not in manifest_X3.json under u/records or "
               "u/report_tables", [f"{k} | .tmp" for k in tmp] + [f"{k} | not listed" for k in unlisted])

    want = [mpath, u / "spec_X3.json", u / f"same_as_stored_inj{reals[0]}.json", *out_files]
    want += sorted(u.glob("heartbeat_*.txt")) + sorted(u.glob("watch_*.txt")) + sorted(u.glob("cross_host_*.json"))
    for r in reals:
        d = u / f"inj{r}"
        want += [d / "gates_X2.json", d / "manifest_X2.json", d / "scores" / "frames.json"]
    want.append(learn / "opened.json")
    missing = [rel(f) for f in want if not f.is_file()]
    if missing:
        refuse(f"{len(missing)} files to copy do not exist", missing)
    total = sum(f.stat().st_size for f in want)
    if total > max_bytes:
        refuse(f"the {len(want)} files hold {total} bytes, above the limit of {max_bytes}")
    out = Path(out_dir) / "x3_stage_u_files.zip"
    if out.exists():
        refuse(f"{out} exists already; not overwriting")

    rows, differs = [], []
    blobs = {}
    for f in want:
        data = f.read_bytes()
        h = hashlib.sha256(data).hexdigest()
        key = rel(f)
        if key in listed:
            status = "manifest_X3 EQUAL" if listed[key] == h else "manifest_X3 DIFFERS"
        elif key in x2:
            status = "manifest_X2 EQUAL" if x2[key] == h else "manifest_X2 DIFFERS"
        else:
            status = "NOT LISTED"
        if status.endswith("DIFFERS"):
            differs.append(f"{key} | {status}")
        rows.append(f"FILE {key} | bytes {len(data)} | sha256 {h} | {status}")
        blobs[key] = data
    if differs:
        refuse(f"{len(differs)} files to copy differ from the manifest that lists them", differs)
    listing = "\n".join(rows) + "\n"
    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for key, data in blobs.items():
            z.writestr(key, data)
        z.writestr("COPY_LIST.txt", listing)
    zb = out.read_bytes()
    if len(zb) > max_bytes:
        refuse(f"the zip holds {len(zb)} bytes, above the limit of {max_bytes}; it stays on the runtime's disk at {out}, "
               "not downloaded")
    for line in rows:
        print(line, flush=True)
    print(f"ZIP {out.name} | bytes {len(zb)} | sha256 {hashlib.sha256(zb).hexdigest()} | members {len(blobs) + 1} "
          f"(files {len(blobs)}, bytes of the files {total}) | COPY_LIST.txt sha256 "
          f"{hashlib.sha256(listing.encode('utf-8')).hexdigest()}", flush=True)
    if download:
        from google.colab import files as colab_files

        colab_files.download(str(out))
        print("X3 COPY CELL END (download asked once)", flush=True)
    else:
        print("X3 COPY CELL END (no download asked)", flush=True)
    return out


# --- call (the tests run the text above this line only) ---
try:
    _x3_copy()
finally:
    del _x3_copy

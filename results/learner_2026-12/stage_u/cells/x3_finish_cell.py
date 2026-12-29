# X3 FINISH (stage U, brief-stage-u.md section 2, the head's order of 2026-12-27; written before the first X3 run).
# The rest of X3 in a fresh runtime, after a runtime that ran cell 70 was lost (or its 20 h watchdog fired) after
# u/spec_X3.json was written. It reads spec_X3.json as it is (no table rebuild, no rewrite), refuses on any missing or
# disagreeing piece, keeps a heartbeat file, then runs cell 70's last lines:
#   runs, verbatim (re-indented): 9 and 12 (imports used here), 18 and 20-21 (root, realisations),
#     22-26 (scope, limit, watchdog), 27-28, 31-32, 35-36 (the freeze; stage T's branch left out), 40-41 (the X2
#     manifests), 94-95, 98 and 101 (run_learner, the summary path, the tables, the record files);
#   runs, changed: 8 imports host_key in place of load_planted; 15 is STAGE = "U" (no SET comment); 102-103
#     write_manifest, with FILES taken from the spec's tables (cell 70 collects them while saving) and
#     reading_part={...}; 104 prints the hours and the number of records, as cell 70;
#   skips: 7, 10-11, 13 (imports of the table, planting and cosine steps), 16-17, 19, 29-30, 33-34, 37-39 (stage T,
#     streams, methods), 42-93 (inputs, tables, the cosine recheck, same_as_stored, the spec: their results are on Drive), and
#     96-97 and 99-100 (the summary lines and the FILE printout: no score is printed by this cell).
# What makes run_learner reuse a record (report.py `_Store.get`): the record file u/records/<name>.json exists; its
# "settings" equal this run's (freeze_sha256, post_hoc, stage, tgn_seed, n_draws, seed, slice_works_sha256, and the
# record's own: row, or comparison, group and realisations); its "code_sha" equals the sha256 over the files on that
# record kind's path in the installed tree; every input file it lists still exists with the same sha256 (the tables,
# boosters, run scores and frames). Then make() is not called. Note: report.py builds the learner's score frames of a
# realisation before each injection record is looked up, so a second pass still scores those frames (time not measured).
# Every run_learner call appends one {"stage": "U"} entry to eval/learner/opened.json; the manifest counts them.
# Refuses before run_learner: manifest_K3.json or u/manifest_U0.json missing; u/spec_X3.json missing; u/manifest_X3.json
# already there; u/same_as_stored_inj<first>.json missing or not PASS (its own status and cosine_recomputed); the
# freeze; an X2 manifest; the spec not phase final, stage U, tgn_seed 0, this commit, out_dir, repo, labels,
# slice_works, n_draws 1000, seed 0; its realisations not those of manifest_U0.json with their own table, planted folder
# and run folders; its pooled_realisations not those of eval/learner/spec_K3b.json; its learning tables not the
# learning streams' val tables; any path it names missing; a table's code record missing. Run after setup cells 1-5, 24,
# 42 in a fresh CPU High-RAM 2026.07 runtime. The body sits in one function, called once and deleted in `finally`.
def _x3_finish():
    import threading

    from citecurv.eval.inject_run import host_key
    from citecurv.eval.learner import decide as LD
    from citecurv.eval.learner.report import run_learner

    STAGE = "U"
    ROOT = LEARN / STAGE.lower()
    NAME = "X3_finish"
    STEP = {"label": "refusals"}
    for p in (LEARN / "manifest_K3.json", ROOT / "manifest_U0.json", ROOT / "spec_X3.json"):
        if not p.exists():
            stop(f"X3 finish: {p} is missing")
    REALISATIONS = [int(r) for r in  # the streams U0 (or T0, under its addendum) planted
                    json.loads((ROOT / f"manifest_{STAGE}0.json").read_text(encoding="utf-8"))["realisations"]]
    learner_scope("X3", family="X", root=ROOT, realisations=REALISATIONS)
    MAX_HOURS = 20 if STAGE == "U" else 8
    T0 = time.time()
    watchdog = start_watchdog(MAX_HOURS)
    release_on_error("X3")

    # ---- heartbeat: one line every 2 minutes under u/ (not records/), from before the refusals; never raises
    HB = W(ROOT / f"heartbeat_{NAME}_{time.strftime('%Y%m%d-%H%M%S', time.gmtime())}.txt")
    HB.parent.mkdir(parents=True, exist_ok=True)
    hb_stop = threading.Event()

    def _mem():
        out = {}
        try:
            for f, k in (("/proc/self/status", "VmRSS"), ("/proc/meminfo", "MemAvailable")):
                for line in open(f, encoding="utf-8"):
                    if line.startswith(k + ":"):
                        out[k] = round(int(line.split()[1]) / 1048576, 2)
        except Exception:
            pass
        return out

    def _beat():
        while not hb_stop.is_set():
            try:
                m = _mem()
                disk = round(shutil.disk_usage("/content").free / 1e9, 1)
                rec = ROOT / "records"
                n_rec = sum(1 for _ in rec.iterdir()) if rec.is_dir() else 0
                with open(HB, "a", encoding="utf-8") as fh:
                    fh.write(f"{time.strftime('%Y-%m-%d %H:%M:%S', time.gmtime())} UTC | min {(time.time() - T0) / 60:.1f}"
                             f" | step {STEP['label']} | phase {getattr(MEM, 'phase', '?')} | VmRSS GB {m.get('VmRSS')}"
                             f" | MemAvailable GB {m.get('MemAvailable')} | local disk free GB {disk} | files in "
                             f"u/records {n_rec}\n")
                    fh.flush()
                    os.fsync(fh.fileno())
            except Exception:
                pass
            hb_stop.wait(120)

    hb = threading.Thread(target=_beat, name=f"heartbeat_{NAME}", daemon=True)
    hb.start()
    try:
        # ---- refusals: run_learner (and so opened.json) is not reached unless every piece is there and agrees
        if not (LEARN / "manifest_K3.json").exists():
            stop("X3: the first result (eval/learner/manifest_K3.json) does not exist yet")
        if (ROOT / "manifest_X3.json").exists():
            stop("X3 finish: u/manifest_X3.json already exists; X3 has ended")
        try:
            LD.check_freeze(LEARN, REPO_DIR)
        except ValueError as e:
            stop(f"X3: the freeze or stage T's pin refused: {e}")
        for r in REALISATIONS:
            verify_manifest(ROOT / f"inj{r}" / "manifest_X2.json")
        SAME_P = ROOT / f"same_as_stored_inj{REALISATIONS[0]}.json"
        if not SAME_P.exists():
            stop(f"X3 finish: {SAME_P.name} is missing; the tables were not checked, run cell 70")
        SAME = json.loads(SAME_P.read_text(encoding="utf-8"))
        if SAME.get("status") != "PASS" or (SAME.get("cosine_recomputed") or {}).get("status") != "PASS":
            stop(f"X3 finish: {SAME_P.name} status {SAME.get('status')!r}, cosine_recomputed "
                 f"{(SAME.get('cosine_recomputed') or {}).get('status')!r}; both must be PASS")
        SPEC = json.loads((ROOT / "spec_X3.json").read_text(encoding="utf-8"))
        for key, val in (("phase", "final"), ("stage", STAGE), ("out_dir", str(LEARN)), ("repo_root", REPO_DIR),
                         ("commit", COMMIT), ("tgn_seed", 0), ("labels", str(DRIVE / "event_labels.parquet")),
                         ("slice_works", str(LEARN / "slice_works.parquet")), ("n_draws", 1000), ("seed", 0)):
            if SPEC.get(key) != val:
                stop(f"X3 finish: spec_X3.json {key} is {SPEC.get(key)!r}, expected {val!r}")
        if [x.get("r") for x in SPEC.get("realisations") or []] != REALISATIONS:
            stop(f"X3 finish: spec_X3.json realisations {[x.get('r') for x in SPEC.get('realisations') or []]} are "
                 f"not {REALISATIONS}")
        for x in SPEC["realisations"]:
            dr = ROOT / f"inj{x['r']}"
            if x.get("planted") != str(dr) or x.get("table") != str(ROOT / "tables" / f"inj{x['r']}.parquet") \
                    or x.get("cells", {}).get("full") != str(dr / "runs" / "full_0") \
                    or any(not str(v).startswith(str(dr / "runs") + os.sep) for v in x.get("cells", {}).values()):
                stop(f"X3 finish: spec_X3.json realisation {x['r']} names other folders than u/inj{x['r']}")
        K3B = json.loads((LEARN / "spec_K3b.json").read_text(encoding="utf-8"))
        if SPEC.get("pooled_realisations") != K3B["realisations"]:
            stop("X3 finish: spec_X3.json pooled_realisations differ from spec_K3b.json realisations")
        STREAMS = learning_streams()
        for key, name in (("learning_tables", "table_val.parquet"), ("learning_truth", "truth.parquet")):
            have = {int(r): v for r, v in (SPEC.get(key) or {}).items()}
            if have != {int(r): str(LEARN / f"inj{r}" / name) for r in STREAMS}:
                stop(f"X3 finish: spec_X3.json {key} is not the learning streams' {name} ({sorted(have)})")
        paths = [SPEC["labels"], SPEC["slice_works"], *SPEC["learning_tables"].values(), *SPEC["learning_truth"].values()]
        for x in SPEC["realisations"] + SPEC["pooled_realisations"]:
            paths += [x["planted"], x["table"], *x["cells"].values(), *(f["path"] for f in x["frames"].values())]
        gone = [p for p in paths if not Path(p).exists()]
        if gone:
            stop(f"X3 finish: {len(gone)} paths named in spec_X3.json are missing, e.g. {gone[:3]}")
        FILES = []
        for x in SPEC["realisations"]:
            FILES += table_files(Path(x["table"]))
        gone = [str(p) for p in FILES if not Path(p).exists()]
        if gone:
            stop(f"X3 finish: table files missing: {gone}")
        HERE = host_key(host_fingerprint())
        print(f"X3 finish: every refusal passed | this runtime {HERE} | {len(FILES)} table files | spec read as "
              f"stored | records already on Drive "
              f"{sum(1 for _ in (ROOT / 'records').iterdir()) if (ROOT / 'records').is_dir() else 0}", flush=True)
        STEP["label"] = "reading"
        RECS = run_learner(SPEC)
        SUMMARY = ROOT / "records" / "summary.json"
        TABLES = sorted((ROOT / "report_tables").glob("*"))  # the stage's tables (review C3)
        OUT_FILES = sorted(p for p in (ROOT / "records").rglob("*") if p.is_file()) + TABLES
        OPENED = json.loads((LEARN / "opened.json").read_text(encoding="utf-8"))
        READ2 = {"note": "the reading part (run_learner) ran in this runtime from u/spec_X3.json as stored, after the "
                         "runtime that ran cell 70 was lost or stopped; records already on Drive with unchanged "
                         "settings, code and inputs were reused", "this_runtime_host": HERE,
                 "u_openings": sum(1 for o in OPENED.get("openings", []) if o.get("stage") == "U")}
        write_manifest(ROOT / "manifest_X3.json", FILES + OUT_FILES + [ROOT / "spec_X3.json"], step="X3", stage=STAGE,
                       realisations=REALISATIONS, n_records=len(RECS), reading_part=READ2)
        print(f"X3 stage {STAGE} hours", round(elapsed_h(T0), 2), "| records", len(RECS))
    finally:
        hb_stop.set()
        hb.join(timeout=10)
    watchdog.cancel()
    release(f"X3 stage {STAGE} finished")


try:
    _x3_finish()
finally:
    del _x3_finish

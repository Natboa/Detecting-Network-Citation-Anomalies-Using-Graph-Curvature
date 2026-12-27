# S2 FINISH (2026-12-25, the head's order of 14:52): the reading part of S2 seed k, in a fresh runtime, after the
# runtime that ran cell 62 was lost inside `RECS = run_learner(SPEC)`. Everything before that line was saved on Drive
# by the first runtime (host 2c4b21ef): the tables of inj0, inj1, inj2 and natural, gates_S2.json, cross_host_<key>.json
# and spec_S2.json. This cell reads spec_S2.json as it is (no rebuild, no rewrite), refuses on any missing or
# disagreeing piece, keeps a heartbeat file, then runs cell 62's own last lines. Run after setup cells 1-5, 24, 42.
# The whole body sits in one function, called once and deleted in `finally`.
def _s2_finish(K_SEED, HOST_KEY):
    import threading

    from citecurv.eval.inject_run import host_key
    from citecurv.eval.learner import decide as LD
    from citecurv.eval.learner.report import run_learner

    learner_scope("S2", family="S", k=K_SEED)
    MAX_HOURS = 6
    T0 = time.time()
    watchdog = start_watchdog(MAX_HOURS)
    release_on_error("S2")
    SK = seed_root(K_SEED)
    LCFG = learner_cfg()
    TEST_R = [int(r) for r in LCFG["realisations"]["first_test"]]

    # ---- refusals: nothing below runs (and opened.json is not touched) unless every piece is there and agrees
    for p in (LEARN / "manifest_K3.json", LEARN / f"freeze_seed_{K_SEED}.json", SK / "spec_S2.json",
              SK / "gates_S2.json", SK / f"cross_host_{HOST_KEY}.json"):
        if not p.exists():
            stop(f"S2 finish: {p} is missing")
    if (SK / f"manifest_S_{K_SEED}.json").exists():
        stop(f"S2 finish: manifest_S_{K_SEED}.json already exists; S2 seed {K_SEED} has ended")
    GATES = json.loads((SK / "gates_S2.json").read_text(encoding="utf-8"))
    want = {f"inj{r}_calibration_{c}" for r in TEST_R for c in ("full", "no_curvature")}
    if set(GATES) != want or any(v.get("status") != "PASS" for v in GATES.values()):
        stop(f"S2 finish: gates_S2.json is not the six expected gates all PASS: "
             f"{ {k: v.get('status') for k, v in GATES.items()} }")
    CROSS = json.loads((SK / f"cross_host_{HOST_KEY}.json").read_text(encoding="utf-8"))
    if CROSS.get("status") != "PASS":
        stop(f"S2 finish: cross_host_{HOST_KEY}.json status is {CROSS.get('status')}, not PASS")
    try:
        LD.check_freeze(LEARN, REPO_DIR)
        LD.check_seed_freeze(LEARN, K_SEED)
    except ValueError as e:
        stop(f"S2 finish: the freeze or the seed-{K_SEED} freeze refused: {e}")
    SPEC = json.loads((SK / "spec_S2.json").read_text(encoding="utf-8"))
    for key, val in (("commit", COMMIT), ("tgn_seed", K_SEED), ("stage", "S"), ("phase", "final"),
                     ("out_dir", str(LEARN)), ("component_tol", CROSS.get("tolerance"))):
        if SPEC.get(key) != val:
            stop(f"S2 finish: spec_S2.json {key} is {SPEC.get(key)!r}, expected {val!r}")
    # the one JSON effect: the keys of learning_tables and learning_truth are now text. run_learner reads
    # learning_tables as {int(r): ...} (report.py, _Run.__init__); learning_truth is read only by _diagnostics, which
    # runs in stage "first", not in stage S. Check the keys are the learning streams, as text of ints.
    for key in ("learning_tables", "learning_truth"):
        ks = sorted(int(r) for r in SPEC.get(key) or {})
        if ks != sorted(int(r) for r in learning_streams()):
            stop(f"S2 finish: spec_S2.json {key} keys {ks} are not the learning streams {learning_streams()}")
    if [int(x["r"]) for x in SPEC["realisations"]] != TEST_R:
        stop(f"S2 finish: spec_S2.json realisations {[x['r'] for x in SPEC['realisations']]} are not {TEST_R}")
    paths = [SPEC["labels"], SPEC["slice_works"], *SPEC["learning_tables"].values(), *SPEC["learning_truth"].values()]
    for x in SPEC["realisations"]:
        paths += [x["planted"], x["table"], *x["cells"].values(), *(f["path"] for f in x["frames"].values())]
    nat = SPEC["natural"]
    paths += [nat["table"], *nat["cells"].values(), *(f["path"] for f in nat["frames"].values()),
              *nat["titles"].values()]
    gone = [p for p in paths if not Path(p).exists()]
    if gone:
        stop(f"S2 finish: {len(gone)} paths named in spec_S2.json are missing, e.g. {gone[:3]}")
    FILES = []
    for t in [Path(x["table"]) for x in SPEC["realisations"]] + [Path(nat["table"])]:
        FILES += table_files(t)
    gone = [str(p) for p in FILES if not p.exists()]
    if gone:
        stop(f"S2 finish: table files missing: {gone}")
    HERE = host_key(host_fingerprint())
    READ2 = {"note": "the reading part (run_learner) ran in a second runtime after the first was lost",
             "first_runtime_host": HOST_KEY, "second_runtime_host": HERE}
    print(f"S2 finish seed {K_SEED}: every refusal passed | tables host {HOST_KEY} | this runtime {HERE} | "
          f"{len(FILES)} table files | spec read as stored", flush=True)

    # ---- heartbeat: one line every 2 minutes under seed_<k>/ (not records/); never raises into the run
    HB = W(SK / "heartbeat_S2_finish.txt")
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
                with open(HB, "a", encoding="utf-8") as fh:
                    fh.write(f"{time.strftime('%Y-%m-%d %H:%M:%S', time.gmtime())} UTC | min {(time.time() - T0) / 60:.1f}"
                             f" | VmRSS GB {m.get('VmRSS')} | MemAvailable GB {m.get('MemAvailable')}\n")
                    fh.flush()
                    os.fsync(fh.fileno())
            except Exception:
                pass
            hb_stop.wait(120)

    hb = threading.Thread(target=_beat, name="s2_finish_heartbeat", daemon=True)
    hb.start()
    try:
        # ---- cell 62's own last lines (verbatim, but host= takes HOST_KEY and the manifest gets reading_part)
        RECS = run_learner(SPEC)
        OUT_FILES = sorted(p for p in (SK / "records").rglob("*") if p.is_file())
        for p in OUT_FILES:
            if p.suffix in (".csv",) or p.name == "summary.json":
                show_file(p)
        write_manifest(SK / f"manifest_S_{K_SEED}.json", FILES + OUT_FILES + [SK / "spec_S2.json", SK / "gates_S2.json"],
                       step="S2", seed=K_SEED, host=HOST_KEY, gates={k: v["status"] for k, v in GATES.items()},
                       cross_host=CROSS["status"], n_records=len(RECS), reading_part=READ2)
        print(f"S2 seed {K_SEED} hours", round(elapsed_h(T0), 2), "| records", len(RECS))
    finally:
        hb_stop.set()
        hb.join(timeout=10)
    watchdog.cancel()
    release(f"S2 seed {K_SEED} finished")


try:
    _s2_finish(1, "2c4b21ef")
finally:
    del _s2_finish

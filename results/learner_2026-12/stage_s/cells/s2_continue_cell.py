# S2 CONTINUE (2026-12-27, the head's order after the S2 seed 2 rerun's runtime was lost after gates_S2.json at
# 10:24 local; no inj2 table and no error file on Drive). The model cells of S2 seed k are finished on Drive
# by the lost runtime (host HOST_KEY): the seed-0 base cell, the seed-k base cells and the `full` and `no_curvature`
# cells of inj0, inj1, inj2, with gates_S2.json (six PASS) and cross_host_<key>.json (PASS). This cell does what cell 62
# still had to do, with cell 62's own lines and no TGN set, no model cell and no new base cell: the four feature tables
# (all rebuilt from the HOST_KEY runs, so none is left over from another host), spec_S2.json, run_learner, the manifest.
# Refuses first on any missing or disagreeing piece; keeps a heartbeat file from the start. Run after setup cells 1-5,
# 24, 42 in a fresh CPU High-RAM 2026.07 runtime. If this runtime is lost after spec_S2.json, s2_finish_cell.py with
# the same (K_SEED, HOST_KEY) takes over. The whole body sits in one function, called once and deleted in `finally`.
def _s2_continue(K_SEED, HOST_KEY):
    import threading

    from citecurv.curvature.overlap import reference_overlap
    from citecurv.eval import ablation as A
    from citecurv.eval.inject_run import host_key, load_planted
    from citecurv.eval.learner import decide as LD
    from citecurv.eval.learner.report import run_learner

    N_DRAWS = 1000
    LCFG = learner_cfg()
    learner_scope("S2", family="S", k=K_SEED)
    MAX_HOURS = 6
    T0 = time.time()
    watchdog = start_watchdog(MAX_HOURS)
    release_on_error("S2")
    SK = seed_root(K_SEED)
    TEST_R = [int(r) for r in LCFG["realisations"]["first_test"]]
    STEP = {"label": "refusals"}

    # ---- heartbeat: one line every 2 minutes under seed_<k>/ (not records/), from before load_inputs; never raises
    HB = W(SK / "heartbeat_S2_continue.txt")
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
                with open(HB, "a", encoding="utf-8") as fh:
                    fh.write(f"{time.strftime('%Y-%m-%d %H:%M:%S', time.gmtime())} UTC | min {(time.time() - T0) / 60:.1f}"
                             f" | step {STEP['label']} | VmRSS GB {m.get('VmRSS')} | MemAvailable GB "
                             f"{m.get('MemAvailable')} | local disk free GB {disk}\n")
                    fh.flush()
                    os.fsync(fh.fileno())
            except Exception:
                pass
            hb_stop.wait(120)

    hb = threading.Thread(target=_beat, name="s2_continue_heartbeat", daemon=True)
    hb.start()
    try:
        # ---- refusals: nothing is built unless every piece is there and agrees
        for p in (LEARN / "manifest_K3.json", LEARN / f"freeze_seed_{K_SEED}.json", SK / "gates_S2.json",
                  SK / f"cross_host_{HOST_KEY}.json"):
            if not p.exists():
                stop(f"S2 continue: {p} is missing")
        for p in (SK / "spec_S2.json", SK / f"manifest_S_{K_SEED}.json"):
            if p.exists():
                stop(f"S2 continue: {p} already exists; use the finish cell, or S2 seed {K_SEED} has ended")
        GATES = json.loads((SK / "gates_S2.json").read_text(encoding="utf-8"))
        want = {f"inj{r}_calibration_{c}" for r in TEST_R for c in ("full", "no_curvature")}
        if set(GATES) != want or any(v.get("status") != "PASS" for v in GATES.values()):
            stop(f"S2 continue: gates_S2.json is not the six expected gates all PASS: "
                 f"{ {k: v.get('status') for k, v in GATES.items()} }")
        for k, v in GATES.items():
            track, c = k.split("_calibration_")
            val = v.get("value") or {}
            base_want = str(base_root(K_SEED) / f"host_{HOST_KEY}" / "runs" / f"{c}_0")
            inj_want = str(SK / track / "runs" / f"{c}_0")
            if val.get("base") != base_want or val.get("inj") != inj_want or val.get("differs"):
                stop(f"S2 continue: gate {k} names base {val.get('base')!r} and inj {val.get('inj')!r} "
                     f"(differs {val.get('differs')!r}), expected base {base_want!r} and inj {inj_want!r}")
        CROSS = json.loads((SK / f"cross_host_{HOST_KEY}.json").read_text(encoding="utf-8"))
        if CROSS.get("status") != "PASS" or CROSS.get("host") != HOST_KEY:
            stop(f"S2 continue: cross_host_{HOST_KEY}.json status {CROSS.get('status')!r}, host "
                 f"{CROSS.get('host')!r}; expected PASS and {HOST_KEY!r}")
        try:
            LD.check_freeze(LEARN, REPO_DIR)
            LD.check_seed_freeze(LEARN, K_SEED)
        except ValueError as e:
            stop(f"S2 continue: the freeze or the seed-{K_SEED} freeze refused: {e}")
        BASE0 = LEARN_BASE / f"host_{HOST_KEY}"
        BASEK = base_root(K_SEED) / f"host_{HOST_KEY}"
        runs = [BASE0 / "runs" / "full_0", BASEK / "runs" / "full_0", BASEK / "runs" / "no_curvature_0"]
        runs += [SK / f"inj{r}" / "runs" / f"{c}_0" for r in TEST_R for c in ("full", "no_curvature")]
        for d in runs:
            m = A._finished(d)
            if m is None:
                stop(f"S2 continue: {d} is not a finished run")
            stored = (m.get("tags") or {}).get("host")
            if stored is None or host_key(stored) != HOST_KEY:
                stop(f"S2 continue: {d} carries host {None if stored is None else host_key(stored)!r} in its "
                     f"metrics.json tags, not {HOST_KEY!r}")
        budget_check("S2")
        HERE = host_key(host_fingerprint())
        print(f"S2 continue seed {K_SEED}: every refusal passed | model cells host {HOST_KEY} | this runtime {HERE} | "
              f"{len(runs)} finished runs | six gates PASS | cross-host PASS", flush=True)

        # ---- cell 62's own lines, without the TGN sets, the model cells and the gates
        STREAMS = learning_streams()
        B, C = learner_periods(LCFG)
        for r in TEST_R:
            verify_manifest(EVAL / "s45" / "manifest_D3.0.json", prefix=f"eval/s45/inj{r}/")
        STEP["label"] = "inputs"
        load_inputs()
        FILES, REALS = [], []
        for r in TEST_R:
            track = f"inj{r}"
            STEP["label"] = f"table {track}"
            d = EVAL / "s45" / track
            planted = load_planted(d, INPUTS["events"])
            inj_cp = reference_overlap(_canonical_events(planted.events), context=INPUTS["context"])
            tpath = SK / "tables" / f"{track}.parquet"
            TBL = stream_table(planted.events, SK / track / "runs" / "full_0", inj_cp,
                               cosine=pd.read_parquet(d / "cosine.parquet"))
            _same_as_stored(TBL, tpath)
            FILES += table_files(save_learner_table(TBL, tpath))
            TBL = None
            fr = json.loads((d / "scores" / "frames.json").read_text(encoding="utf-8"))
            frames = {m: {k: v for k, v in fr[m].items() if k in ("path", "family", "neutral") and v is not None}
                      for m in LD.COMPARISON_A if m in fr}  # the methods that read no TGN output, from their stored scores
            frames["text_cosine"] = {"path": str(EVAL / "c0_idea1" / track / "scores" / "text_cosine.parquet"),
                                     "family": "control", "sign": 1}
            cells = {c: str(SK / track / "runs" / f"{c}_0") for c in ("full", "no_curvature")}
            cells["no_temporal"] = str(EVAL / "c0_idea1" / track / "runs" / "no_temporal_0")  # reads no TGN output
            REALS.append({"r": r, "planted": str(d), "table": str(tpath), "cells": cells, "frames": frames})
            planted = inj_cp = None
            gc.collect()
        STEP["label"] = "natural"
        NAT_TABLE = SK / "tables" / "natural.parquet"
        TBL = stream_table(INPUTS["events"], BASEK / "runs" / "full_0", coupling())
        _same_as_stored(TBL, NAT_TABLE)
        FILES += table_files(save_learner_table(TBL, NAT_TABLE))
        TBL = None
        free_inputs()
        STEP["label"] = "spec"
        SLICE_P = LEARN / "slice_works.parquet"
        FR44 = s44_frames()
        C6 = json.loads((EVAL / "report_inputs_orcdir" / "spec.json").read_text(encoding="utf-8"))
        SPEC = {"phase": "final", "stage": "S", "out_dir": str(LEARN), "repo_root": REPO_DIR, "commit": COMMIT,
                "tgn_seed": K_SEED, "labels": str(DRIVE / "event_labels.parquet"), "slice_works": str(SLICE_P),
                "learning_tables": {r: str(SK / f"inj{r}" / "table_val.parquet") for r in STREAMS},
                "learning_truth": {r: str(LEARN / f"inj{r}" / "truth.parquet") for r in STREAMS},
                "realisations": REALS,
                "natural": {"table": str(NAT_TABLE),
                            "cells": {c: str(BASEK / "runs" / f"{c}_0") for c in ("full", "no_curvature")},
                            "frames": {"xgboost": {"path": FR44["xgboost"]["path"], "family": "baseline",
                                                   "neutral": FR44["xgboost"].get("neutral")},
                                       "dst_age": {"path": C6["controls"]["dst_age"], "family": "control", "neutral": None}},
                            "batches": C6["batches"], "cutoff_c": C,
                            "titles": {"works": str(DRIVE / "works.parquet"), "cited_joint": str(DRIVE / "cited_joint.parquet")}},
                "component_tol": CROSS["tolerance"], "n_draws": N_DRAWS, "seed": 0}
        put_json(SK / "spec_S2.json", SPEC)
        STEP["label"] = "reading"
        READ2 = {"note": "the model cells, gates and cross-host check ran on host " + HOST_KEY + ", in a runtime lost "
                         "after gates_S2.json (no inj2 table and no error file on Drive); the four tables, "
                         "spec_S2.json and run_learner ran in this runtime with cell 62's own lines (no TGN set, "
                         "no model cell, no new base cell)",
                 "first_runtime_host": HOST_KEY, "second_runtime_host": HERE}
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


def _same_as_stored(table, path):
    """Before a table is overwritten: whether the new frame equals the stored parquet (after the same parquet round
    trip), printed as equal or not and the number of differing columns; no value is printed."""
    import os as _os

    path = Path(path)
    if not path.exists():
        print(f"table {path.name}: no stored table", flush=True)
        return
    tmp = W(LOCAL / f"s2_continue_{path.name}")
    tmp.parent.mkdir(parents=True, exist_ok=True)
    table.to_parquet(tmp, index=False)
    new = pd.read_parquet(tmp)
    _os.remove(tmp)
    old = pd.read_parquet(path)
    cols = sorted(set(new.columns) | set(old.columns))
    n_diff = sum(1 for c in cols if c not in new.columns or c not in old.columns
                 or not new[c].reset_index(drop=True).equals(old[c].reset_index(drop=True)))
    same = n_diff == 0 and len(new) == len(old) and list(new.columns) == list(old.columns)
    print(f"table {path.name}: {'equal' if same else 'NOT equal'} to the stored parquet | rows new {len(new)} stored "
          f"{len(old)} | differing columns {n_diff}", flush=True)
    new = old = None


try:
    _s2_continue(2, "0b9ba271")
finally:
    del _s2_continue, _same_as_stored

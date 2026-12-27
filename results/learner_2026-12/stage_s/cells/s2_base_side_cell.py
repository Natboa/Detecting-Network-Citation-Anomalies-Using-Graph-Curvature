# S2 SIDE CELL (stage S repair, brief-stage-s.md addendum 25/12 05:55; waits for Maor's yes and the head's
# "GO S2 seed 1"). Runs in the S2 session after setup cells 1 to 5, 24, 42 and BEFORE cell 62, on that runtime.
# It makes only the base cells cell 62 asks for on this host: seed 0 `full` under eval/learner/base/host_<key>/,
# seed k `full` and `no_curvature` under eval/learner/seed_<k>/base/host_<key>/. Every line that touches a run is
# one of S2f's own lines (cell 60), copied verbatim between the two marker comments below. No fit, no test stream
# (inj0, inj1, inj2), no score printed, no cross-host check (cell 62 makes its own). The whole body sits in one
# function, called once and then deleted; its names are local, so no name of the notebook is overwritten.
# Ends with free_inputs() and gc.collect(), so cell 62's load_inputs() starts from the memory it expects.
# K_SEED: the one value to set, in the call line at the bottom (1 for seed 1, 2 for seed 2).
def _s2_base_side_cell(K_SEED):
    from citecurv.eval import ablation as A
    from citecurv.eval.inject_run import host_key, run_base_cells
    from citecurv.eval.learner import decide as LD

    if int(K_SEED) not in (1, 2):
        raise ValueError(f"the S2 side cell runs for TGN seed 1 or 2, not {K_SEED}")
    learner_scope("S2", family="S", k=K_SEED)
    MAX_HOURS = 2
    T0 = time.time()
    watchdog = start_watchdog(MAX_HOURS, why="S2 side cell time limit")
    release_on_error("S2")
    if not (LEARN / "manifest_K3.json").exists():
        stop("S2 side cell: the first result (eval/learner/manifest_K3.json) does not exist yet")
    if not (LEARN / f"freeze_seed_{K_SEED}.json").exists():
        stop(f"S2 side cell: freeze_seed_{K_SEED}.json does not exist; S2f comes first")
    if not (seed_root(K_SEED) / "manifest_S2f.json").exists():
        stop(f"S2 side cell: seed_{K_SEED}/manifest_S2f.json does not exist; S2f comes first")
    try:
        LD.check_freeze(LEARN, REPO_DIR)
        LD.check_seed_freeze(LEARN, K_SEED)
    except ValueError as e:
        stop(f"S2 side cell: the freeze or the seed-{K_SEED} freeze refused: {e}")
    budget_check("S2")
    load_inputs()
    # --- S2f lines (cell 60), verbatim ---
    HOST = host_fingerprint()
    SMOKE_PEAK = None
    BASE0 = LEARN_BASE / f"host_{host_key(HOST)}"
    if A._finished(BASE0 / "runs" / "full_0") is None:
        vmrss_check(SMOKE_PEAK, "seed-0 base cell full")
        run_base_cells(INPUTS["data"], tgn_inputs(0), W(LEARN_BASE), context=INPUTS["context"], coupling=coupling(),
                       cfg=INPUTS["cfg"], tags=tags_for(0, {"step": "S2f"}), cells=("full",))
        SMOKE_PEAK = max(MEM.peaks.values())
    BASEK = base_root(K_SEED) / f"host_{host_key(HOST)}"
    ORIG_K = tgn_inputs(K_SEED)
    MISSING = [c for c in ("full", "no_curvature") if A._finished(BASEK / "runs" / f"{c}_0") is None]
    for c in MISSING:
        vmrss_check(SMOKE_PEAK, f"seed-{K_SEED} base cell {c}")
        run_base_cells(INPUTS["data"], ORIG_K, W(base_root(K_SEED)), context=INPUTS["context"], coupling=coupling(),
                       cfg=INPUTS["cfg"], tags=tags_for(K_SEED, {"step": "S2f"}), cells=(c,))
        SMOKE_PEAK = SMOKE_PEAK or max(MEM.peaks.values())
    INPUTS.pop("coupling", None)
    gc.collect()
    # --- end of S2f lines ---
    ORIG_K = None
    for d in (BASE0 / "runs" / "full_0", BASEK / "runs" / "full_0", BASEK / "runs" / "no_curvature_0"):
        if A._finished(d) is None:
            stop(f"S2 side cell: {d} is still missing after the base cells ran")
        print("base cell present:", d, flush=True)
    print(f"S2 side cell seed {K_SEED}: host {host_key(HOST)} | seed-{K_SEED} cells made here {MISSING} | hours "
          f"{round(elapsed_h(T0), 2)}", flush=True)
    free_inputs()
    gc.collect()
    watchdog.cancel()
    print("S2 SIDE CELL END: run cell 62 (S2) next, unedited apart from K_SEED", flush=True)


try:
    _s2_base_side_cell(1)  # SET: K_SEED, the same value as cell 62's K_SEED
finally:
    del _s2_base_side_cell

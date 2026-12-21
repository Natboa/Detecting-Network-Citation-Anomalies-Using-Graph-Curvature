# M0. Stage T reach check (addendum docs/superpowers/plans/2026-12-21-stage-t-addendum.md section 4.4; Maor's word
#     relayed by holder 13: "כן, להריץ M0 כשמוכן"). CPU High-RAM 2026.07, a scratch cell after cells 1 to 4 at the
#     Task T1 commit. Read-only: reads events, works, labels (exclusion only), embeddings.npz, the node ids and the
#     members files of earlier streams; writes NOTHING to Drive; prints its JSON between === FILE marks; releases.
import glob as _glob
import hashlib
import traceback

import numpy as np
import pandas as pd

from citecurv.eval import inject_text as IT

MAX_HOURS = 3
M0_T0 = time.time()
M0_WATCHDOG = start_watchdog(MAX_HOURS, "M0 time limit")
LADDER = [("all", 1000), ("all", 10000), (1000, 1000), (1000, 10000), (200, 1000), (200, 10000), (50, 1000),
          (50, 10000)]
try:
    ev = pd.read_parquet(DRIVE / "events.parquet", columns=["event_id", "src_id", "dst_id", "t"])
    works = pd.read_parquet(DRIVE / "works.parquet")
    labels = pd.read_parquet(DRIVE / "event_labels.parquet")
    with np.load(DRIVE / "embeddings.npz", allow_pickle=False) as a:
        TABLE = IT.vector_table(a["ids"].astype(str), a["vectors"])
    with np.load(DRIVE / "tgn" / "data" / "ml_full_idmap.npz", allow_pickle=False) as z:
        NODE_IDS = z["work_id"].astype(str)
    POS_EV = ev[ev["event_id"].isin(labels.loc[labels["label"].astype(int) == 1, "event_id"])]
    EXCLUDE = set(POS_EV["src_id"].astype(str)) | set(POS_EV["dst_id"].astype(str))  # labels: exclusion only
    del labels, POS_EV
    MEMBER_FILES = [str(EVAL / "s45" / f"inj{r}" / "members.parquet") for r in (0, 1, 2)]
    MEMBER_FILES += sorted(_glob.glob(str(EVAL / "learner" / "inj*" / "members.parquet")))  # learning streams, if any
    for p in MEMBER_FILES:
        EXCLUDE |= set(pd.read_parquet(p)["work_id"].astype(str))
    print("M0 inputs:", len(ev), "events,", len(works), "works,", len(TABLE.ids), "vectors,", len(NODE_IDS), "nodes,",
          len(EXCLUDE), "excluded,", len(MEMBER_FILES), "members files; RSS", round(MemLog.rss_gb(), 2), "GB",
          flush=True)
    REF = IT.reference_cosine(ev, set(works["work_id"].astype(str)), TABLE, k_cold=3)
    print("M0 reference rows:", len(REF), "| minutes so far", round((time.time() - M0_T0) / 60, 1), flush=True)
    M0_OUT = IT.reach_table(ev, works, node_ids=NODE_IDS, exclude_ids=EXCLUDE, table=TABLE, ref=REF, cutoff=CUTOFF,
                            ladder=LADDER, n_cartels=200, seed=0)
    M0_OUT.update(commit=COMMIT, cutoff=int(CUTOFF), n_events=int(len(ev)), n_works=int(len(works)),
                  n_vectors=int(len(TABLE.ids)), n_nodes=int(len(NODE_IDS)), n_excluded=int(len(EXCLUDE)),
                  members_files=[p.replace(str(DRIVE), "<drive>") for p in MEMBER_FILES], n_reference_rows=int(len(REF)),
                  cell_minutes=round((time.time() - M0_T0) / 60, 2))
    M0_TEXT = json.dumps(M0_OUT, indent=1)
    print(f"=== FILE m0_reach.json sha256 {hashlib.sha256(M0_TEXT.encode()).hexdigest()} lines "
          f"{M0_TEXT.count(chr(10)) + 1}")
    print(M0_TEXT)
    print("=== END m0_reach.json", flush=True)
    print("M0 verdicts:", [(s["neighbourhood"], s["n_candidates"], s["reaches"]) for s in M0_OUT["settings"]], flush=True)
except Exception:
    traceback.print_exc()
    print("M0 FAILED", flush=True)
finally:
    M0_WATCHDOG.cancel()
    release("M0 finished")

"""Offline check of the record reuse rule that the X3 finish cell relies on, with the REAL report._Store of the installed
citecurv (the repository's venv, read only): on a made-up records folder, a second pass with untouched inputs reuses
every record; a table rewritten with the same bytes keeps the reuse; a table with other bytes, or other settings, makes
the records again. Also: whether pandas writes the same frame to parquet with the same bytes twice (laptop only).
Usage: <repo>/.venv/Scripts/python.exe -I test_store_reuse.py <repo root>"""
import hashlib
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(sys.argv[1])
from citecurv.eval.learner.report import _Store  # noqa: E402

results = []
tmp = Path(tempfile.mkdtemp(prefix="store_reuse_"))
BASE = {"freeze_sha256": "3383d116", "post_hoc": False, "stage": "U", "tgn_seed": 0, "n_draws": 1000, "seed": 0,
        "slice_works_sha256": "abc"}
rng = np.random.default_rng(0)
TABLES = {r: pd.DataFrame({"event_id": np.arange(1000), "f": rng.random(1000)}) for r in (3, 4, 5)}
for r, t in TABLES.items():
    t.to_parquet(tmp / f"inj{r}.parquet", index=False)
    (tmp / f"full_{r}.parquet").write_bytes(b"scores" + bytes([r]))
for f in ("lolo_blatant", "lolo_moderate", "lolo_subtle", "all"):
    (tmp / f"booster_{f}.json").write_text(f)
ROWS = ["learner_full", "learner_cheap", "learner_tier2", "learner_no_curv", "learner_no_curv_core", "learner_no_tgn",
        "learner_no_tgn_core", "learner_rings_only", "learner_real_only"]
FOLDS = ["lolo_blatant", "lolo_moderate", "lolo_subtle"]
made = {"n": 0}


def make():
    made["n"] += 1
    return {"groups": {}, "value": made["n"]}


def one_pass(base=BASE):
    made["n"] = 0
    st = _Store(tmp / "records", REPO, base)
    n = 0
    for r in (3, 4, 5):  # injection records, as run_learner names them, with their inputs
        for row in ROWS:
            ins = [tmp / f"full_{r}.parquet", tmp / f"inj{r}.parquet"] + [tmp / f"booster_{f}.json" for f in FOLDS]
            st.get(f"{row}_inj{r}", "ring", {"row": row}, ins, make)
            n += 1
    for g in ("age_matched/blatant", "age_matched/moderate", "age_matched/subtle"):  # interval records
        for tag, rs in (("main", (3, 4, 5)), ("pooled", (0, 1, 2, 3, 4, 5))):
            ins = []
            for r in rs:
                if r >= 3:
                    ins += [tmp / f"inj{r}.parquet", tmp / f"full_{r}.parquet"]
            st.get(f"delta_{tag}_learner_full__xgboost__{g}", "ring",
                   {"comparison": ["learner_full", "xgboost"], "group": g, "realisations": list(rs)}, ins, make)
            n += 1
    return n, made["n"]


n, m1 = one_pass()
results.append(("first pass makes every record", m1 == n, f"{m1} of {n}"))
n, m2 = one_pass()
results.append(("second pass, inputs untouched: every record reused", m2 == 0, f"made {m2} of {n}"))
before = hashlib.sha256((tmp / "inj4.parquet").read_bytes()).hexdigest()
TABLES[4].to_parquet(tmp / "inj4.parquet", index=False)
after = hashlib.sha256((tmp / "inj4.parquet").read_bytes()).hexdigest()
results.append(("pandas writes the same frame to the same parquet bytes (this laptop's pandas and pyarrow)",
                before == after, f"{before[:12]} / {after[:12]}"))
n, m3 = one_pass()
results.append(("table rewritten with the same bytes: every record reused", m3 == 0 if before == after else True,
                f"made {m3}"))
TABLES[4].assign(f=TABLES[4]["f"] + 1e-9).to_parquet(tmp / "inj4.parquet", index=False)
n, m4 = one_pass()
results.append(("table inj4 with other bytes: its 9 injection records and the 6 interval records that read it are made "
                "again, the rest reused", m4 == 9 + 6, f"made {m4} of {n}"))
n, m5 = one_pass({**BASE, "n_draws": 999})
results.append(("other settings (n_draws): every record made again", m5 == n, f"made {m5} of {n}"))
shutil.rmtree(tmp, ignore_errors=True)
for name, ok, info in results:
    print(("PASS " if ok else "FAIL ") + name + (f" | {info}" if info else ""))
print("TOTAL", sum(ok for _, ok, _ in results), "of", len(results))

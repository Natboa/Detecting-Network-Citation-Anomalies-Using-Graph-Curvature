"""Idea 1 preparation, checks C0-a and C0-b (research-improvements.md, section C0; Maor's choice of 2026-12-14).

C0-a. The planted rings scored by two methods the S4.5 tables do not hold, on the same rows, views and three
realisations as results/s44_s45_2026-11/injection_main.csv:
- `no_temporal`: the pipeline cell without the TGN (static SPECTER2 embeddings, s_temp off; pipeline.py, D11), run
  on each injected stream by 50_eval's C0 cell; its scored and cold test rows must equal `full`'s (checked here);
- `text_cosine`: the static SPECTER2 cosine of the two endpoints alone (D3 CPU's cosine.parquet), score = minus the
  cosine, so a low cosine is suspicious. The direction is fixed before the run (sign +1 on that frame, family
  "control": NaN ranks last); the sign the retraction validation rows would have chosen is stored beside it
  (`validation_direction`) and shown in the table, never used.
If the text cosine alone reaches the full model on the age-matched rings, the TGN is not what finds them.

C0-b. Paired cartel-clustered intervals (report_s45.cartel_delta, the clusters and views of injection_delta.csv,
1000 draws) of full against tier1_venue_gini and tier1_rank_avg, plus full against no_temporal and text_cosine, on
the groups the spec names (age-matched).

Every record goes to its own folder (spec["out"], Drive eval/c0_idea1/, never eval/s45/), named as report_s45 names
them. A record is reused on a later call only while the files it read and the settings it was made with (draws,
seed, groups, slice file, sign) are unchanged. Leak argument as in report_s45: these readings use finished scores,
the planted truth and labels for evaluation only; nothing feeds back into a score.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from citecurv.eval.ablation import _injection_tables, write_run
from citecurv.eval.report_s45 import (_changed_inputs, _check_planted, _Realisation, _safe, cartel_delta,
                                      delta_record, injection_record, validation_sign)
from citecurv.pipeline import gate

VALIDATION_COLUMN = "validation direction (not used)"


def text_cosine_frame(cosine: pd.DataFrame) -> pd.DataFrame:
    """(event_id, score) with score = minus the SPECTER2 cosine (low cosine = suspicious); NaN stays NaN."""
    ids = cosine["event_id"].to_numpy(dtype=np.int64)
    if pd.Index(ids).has_duplicates:
        raise ValueError("cosine frame has duplicate event_id values")
    return pd.DataFrame({"event_id": ids, "score": -cosine["cosine"].to_numpy(dtype=float)})


def _test_rows(run_dir):
    """(scored test rows, cold-start test rows) of a run folder, as event ids."""
    s = pd.read_parquet(Path(run_dir) / "scores.parquet", columns=["event_id", "split", "cold_start"])
    ids = s["event_id"].to_numpy(dtype=np.int64)
    test = s["split"].to_numpy() == "test"
    cold = s["cold_start"].to_numpy(dtype=bool)
    return ids[test & ~cold], ids[test & cold]


def same_scored_rows(run_a, run_b) -> dict:
    """Gate: two runs score the same test rows (split test, not cold start) and hold the same cold-start test rows,
    so a reading of one (its scored line and its cold line) sits on the rows of the other's table."""
    (sa, ca), (sb, cb) = _test_rows(run_a), _test_rows(run_b)
    v = {"n_a": int(sa.size), "n_b": int(sb.size), "only_in_a": int(np.setdiff1d(sa, sb).size),
         "only_in_b": int(np.setdiff1d(sb, sa).size), "cold_only_in_a": int(np.setdiff1d(ca, cb).size),
         "cold_only_in_b": int(np.setdiff1d(cb, ca).size), "a": str(run_a), "b": str(run_b)}
    ok = not (v["only_in_a"] or v["only_in_b"] or v["cold_only_in_a"] or v["cold_only_in_b"])
    return gate(ok, v, "the two runs score the same test rows and hold the same cold-start test rows")


def same_overlap(a: pd.DataFrame, b: pd.DataFrame) -> dict:
    """Gate: two coupling frames hold the same event ids and the same overlap (NaN equal to NaN)."""
    x = a[["event_id", "overlap"]].sort_values("event_id", kind="stable").reset_index(drop=True)
    y = b[["event_id", "overlap"]].sort_values("event_id", kind="stable").reset_index(drop=True)
    same_ids = len(x) == len(y) and bool((x["event_id"].to_numpy() == y["event_id"].to_numpy()).all())
    n_diff = None
    if same_ids:
        u, v = x["overlap"].to_numpy(dtype=float), y["overlap"].to_numpy(dtype=float)
        n_diff = int((~((u == v) | (np.isnan(u) & np.isnan(v)))).sum())
    return gate(same_ids and n_diff == 0, {"rows_a": int(len(x)), "rows_b": int(len(y)), "same_ids": same_ids,
                                           "n_overlap_differs": n_diff},
                "the coupling of the injected stream equals the one D3 CPU stored (same ids, same overlap)")


def run_c0(spec: dict) -> list[dict]:
    """C0-a records and C0-b intervals (module docstring). Spec keys: out, labels (event_id, label), slice_works
    (optional parquet with work_id: adds the primary view), n_draws (1000), seed (0), delta_groups (planted groups
    of the intervals; None: all), realisations: [{r, planted (folder with truth.parquet, cartels.parquet and,
    when present, meta.json), cells ({name: run folder}, `full` required), frames ({name: {path, family, neutral,
    sign, snapshot}})}], record_cells (cells to record), record_frames (frames to record), deltas ([[a, b], ...],
    each a cell or a frame). Raises when a named cell's scored or cold test rows differ from full's. Returns the
    records in their stored (JSON) form; each carries `params`, the settings it was made with."""
    out = Path(spec["out"])
    runs_out = out / "runs"
    labels = pd.read_parquet(spec["labels"])
    slice_path = str(spec["slice_works"]) if spec.get("slice_works") else None
    slice_ids = (set(pd.read_parquet(slice_path, columns=["work_id"])["work_id"].astype(str)) if slice_path
                 else None)
    n_draws, seed = int(spec.get("n_draws", 1000)), int(spec.get("seed", 0))
    groups = None if spec.get("delta_groups") is None else [str(g) for g in spec["delta_groups"]]
    record_cells, record_frames = list(spec.get("record_cells") or []), list(spec.get("record_frames") or [])
    deltas = [tuple(d) for d in spec.get("deltas") or []]

    reals = []
    for rz in spec["realisations"]:
        pdir = Path(rz["planted"])
        _check_planted(pdir)
        cells = {m: Path(d) for m, d in rz["cells"].items()}
        if "full" not in cells:
            raise ValueError(f"realisation {rz['r']}: no full cell")
        reals.append(_Realisation({**rz, "frames": rz.get("frames") or {}}, pd.read_parquet(pdir / "truth.parquet"),
                                  pd.read_parquet(pdir / "cartels.parquet"), cells, None))

    named = set(record_cells) | {m for d in deltas for m in d}
    for x in reals:
        for m in sorted((named & set(x.cells)) - {"full"}):
            g = same_scored_rows(x.cells[m], x.full_dir)
            if g["status"] != "PASS":
                raise ValueError(f"realisation {x.r}: {m} has other scored rows or cold test rows than full "
                                 f"({g['value']})")

    def stored(name, params, make):
        """The record `name`: the stored one while its settings and input files are unchanged, else made and
        written now. Returned in its stored (JSON) form either way."""
        p = runs_out / _safe(name) / "metrics.json"
        if p.exists():
            rec = json.loads(p.read_text(encoding="utf-8"))
            if rec.get("params") != params:
                print(f"{name}: made again, its settings changed ({rec.get('params')} -> {params})", flush=True)
            else:
                changed = _changed_inputs(rec)
                if not changed:
                    return rec
                print(f"{name}: made again, {len(changed)} input files changed (e.g. {changed[0]})", flush=True)
        rec = make()
        rec["params"] = params
        write_run(runs_out / _safe(name), rec)
        print(f"{name}: written", flush=True)
        return json.loads(p.read_text(encoding="utf-8"))

    records = []
    for x in reals:
        for m in record_cells:
            records.append(stored(
                f"{m}_inj{x.r}", {"slice_works": slice_path, "sign": None},
                lambda m=m, x=x: injection_record(m, "model", None, x.truth, labels, x.cells[m], injection_seed=x.r,
                                                  snapshot="stream", slice_ids=slice_ids)))
        for m in record_frames:
            fsp = x.frames[m]

            def make(m=m, x=x, fsp=fsp):
                rec = injection_record(m, fsp["family"], x.frame(m), x.truth, labels, x.full_dir, injection_seed=x.r,
                                       snapshot=fsp.get("snapshot", "stream (causal)"), slice_ids=slice_ids,
                                       neutral=fsp.get("neutral"), inputs=[fsp["path"]], sign=fsp.get("sign"))
                if fsp.get("sign") is not None and fsp["family"] in ("control", "tier1"):
                    rec["validation_direction"] = validation_sign(x.full_run(), x.frame(m), labels)
                return rec

            records.append(stored(f"{m}_inj{x.r}", {"slice_works": slice_path, "sign": fsp.get("sign")}, make))

    rs = [x.r for x in reals]
    by_r = {x.r: x for x in reals}
    for a, b in deltas:

        def make(a=a, b=b):
            pairs, inputs = {}, []
            for r in rs:
                (fa, pa), (fb, pb) = by_r[r].side(a, labels), by_r[r].side(b, labels)
                pairs[r] = (fa, fb)
                inputs += [pa, pb]
            res = cartel_delta(pairs, {r: by_r[r].truth for r in rs}, {r: by_r[r].cartels for r in rs}, labels,
                               events_by_r={r: by_r[r].full_run()[["event_id", "src_id", "dst_id"]] for r in rs},
                               slice_ids=slice_ids, n_draws=n_draws, seed=seed, groups=groups)
            return delta_record((a, b), "scored", res, realisations=rs, inputs=inputs)

        signs = {m: (by_r[rs[0]].frames.get(m) or {}).get("sign") for m in (a, b)}
        records.append(stored(f"report_injection_delta_{a}__{b}__scored",
                              {"slice_works": slice_path, "n_draws": n_draws, "seed": seed, "delta_groups": groups,
                               "signs": signs}, make))
    return records


def c0_tables(records) -> dict:
    """injection_main and injection_delta (the layout of results/s44_s45_2026-11/) of the C0 records; injection_main
    also shows, for a method ranked by a fixed sign, the sign the validation rows would have chosen."""
    reports = [r for r in records if r.get("kind") == "report"]
    rest = [r for r in records if r.get("kind") != "report"]
    t = _injection_tables(records, rest, reports)
    chosen = {}
    for r in rest:
        if r.get("kind") == "injection" and r.get("validation_direction") is not None:
            chosen.setdefault(r["method"], set()).add(str(r["validation_direction"]))
    main = t["injection_main"].copy()
    main[VALIDATION_COLUMN] = [", ".join(sorted(chosen.get(m, ()))) for m in main["method"]]
    return {"injection_main": main, "injection_delta": t["injection_delta"]}


def _same(a, b, tol) -> bool:
    """Two table cells agree: both missing, equal numbers (to tol), or equal text. The tables print a missing value
    as "n/a" or leave it empty, and read_csv reads both back as NaN, so all three count as missing."""
    na, nb = (bool(pd.isna(x)) or str(x).strip() in ("n/a", "") for x in (a, b))
    if na or nb:
        return na and nb
    try:
        return abs(float(a) - float(b)) <= tol
    except (TypeError, ValueError):
        return str(a) == str(b)


def anchor_check(old_main: pd.DataFrame, old_delta: pd.DataFrame, tables: dict, *, groups, method="full",
                 comparison="full - dst_age", tol=1e-9) -> dict:
    """Gate: where D4's tables (results/s44_s45_2026-11) and the C0 tables hold the same thing, they agree, so the
    C0 run's rows, views, draws and seed are D4's. Compared: every row of `method` in D4's injection_main (planted
    group, view, row part: n_pos, AUROC, AP, P@100, recall@n as printed), and every scored row of `comparison` in
    D4's injection_delta for `groups` (delta, lo, hi to tol, n_clusters, n_pos). A row D4 has and C0 lacks fails;
    so does an empty comparison."""
    differs = []

    def compare(old, new, key, cols, name):
        new = new.set_index(key)
        for _, row in old.iterrows():
            k = tuple(row[c] for c in key)
            if k not in new.index:
                differs.append(f"{name} {k}: missing in the C0 table")
                continue
            for c in cols:
                if not _same(row[c], new.loc[k, c], tol):
                    differs.append(f"{name} {k} {c}: D4 {row[c]!r}, C0 {new.loc[k, c]!r}")

    new_main, new_delta = tables["injection_main"], tables["injection_delta"]
    om = old_main[old_main["method"] == method]
    compare(om, new_main[new_main["method"] == method], ["cartel group", "view", "rows"],
            ["n_pos", "AUROC", "AP", "P@100", "recall@n"], method)
    od = old_delta[(old_delta["comparison"] == comparison) & (old_delta["scope"] == "scored")
                   & old_delta["cartel group"].isin([str(g) for g in groups])]
    compare(od, new_delta[(new_delta["comparison"] == comparison) & (new_delta["scope"] == "scored")],
            ["cartel group", "view", "metric"], ["delta", "lo", "hi", "n_clusters", "n_pos"], comparison)
    ok = not differs and len(om) > 0 and len(od) > 0
    return gate(ok, {"main_rows": int(len(om)), "delta_rows": int(len(od)), "n_differs": len(differs),
                     "differs": differs[:20]},
                f"the C0 run reproduces D4's rows of {method} and of {comparison} (same rows, views, draws, seed)")


def side_by_side(old_main: pd.DataFrame, new_main: pd.DataFrame, *, methods, groups, metric="AUROC",
                 view="primary", rows="scored", old_source="results/s44_s45_2026-11", new_source="C0 run") -> pd.DataFrame:
    """One row per method (the order of `methods`), one column per planted group: `metric` (mean ± sd over the
    realisations) of the given view and row part, from the S4.5 table when the method is there, else from the C0
    table; `source` names which."""
    out = []
    for m in methods:
        for frame, src in ((old_main, old_source), (new_main, new_source)):
            sub = frame[(frame["method"] == m) & (frame["view"] == view) & (frame["rows"] == rows)]
            if len(sub):
                vals = sub.set_index("cartel group")[metric]
                out.append({"method": m, "source": src, **{g: vals.get(g, "") for g in groups}})
                break
    return pd.DataFrame(out, columns=["method", "source", *groups])


def write_c0_tables(tables: dict, out_dir) -> list[Path]:
    """<name>_c0.csv for injection_main and injection_delta (helper columns dropped)."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths = []
    for name in ("injection_main", "injection_delta"):
        df = tables[name]
        p = out / f"{name}_c0.csv"
        df[[c for c in df.columns if not str(c).startswith("_")]].to_csv(p, index=False, lineterminator="\n")
        paths.append(p)
    return paths

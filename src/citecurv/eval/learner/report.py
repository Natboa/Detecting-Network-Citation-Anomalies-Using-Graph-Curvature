"""The combined learner's run phases, records, diagnostics and tables (plan 2026-12-15 idea 1, sections 7.1 to 7.5
and 12b, Task 6). NOT pinned: a fix here falls under the amendment rule (section 7.4 step 6a).

run_learner(spec) runs one phase:

- "rehearsal" (K3a, K3r), "freeze" (K3f), "fit_seed" (S2f): they only call decide.fit_inputs and the matching
  decide function (decide is pinned). The freeze refuses an installed tree that is not clean (git status).
- "final" (K3b for stage "first", S2 for stage "S", X3 for stages "T" and "U"): never fits; every booster comes
  through decide.load_booster. Step 1 runs in every stage: check_freeze, each test-stream table's code record against
  the active freeze file, the NaN-share gate against the learning tables, and in stage "first" the anchor check
  (the stored `full` rows against results/s44_s45_2026-11, as C0 did). Then mark_opened, the score frames, the
  records and the readings of sections 7.3 and 12b.

Spec keys of the final phase (paths are Drive paths; every one is read only): out_dir (the learner root), repo_root,
commit, stage ("first", "S", "T", "U"), tgn_seed (0; k for stage "S"), labels (the natural stream's event labels with
via_src and via_dst), slice_works (parquet with work_id: the primary view), learning_tables {r: path} and
learning_truth {r: path} (the val-only learning tables, for the NaN gate and the diagnostics), realisations [{r,
planted (folder with truth.parquet and cartels.parquet), table (the stream's feature table with its code record),
cells {name: run folder; `full` required}, frames {name: {path, family, neutral, sign}}}], pooled_realisations (stage
"U": the first test's realisations in the same form), natural {table, cells, frames, batches (paper_batch.json),
cutoff_c, titles {works, cited_joint}: Drive's works.parquet and cited_joint.parquet, read for the retraction-notice
rule of records_real} (stages "first" and "S"), capped [{track, r (injection only), dir}] (stage "first", optional),
anchor {main, delta, groups} (stage "first", optional), n_draws (1000), seed (0), allow_dirty_tree (dry run only).

The retraction-notice rule (records_real, Maor's word of 2026-12-23) applies to every real-case reading: the main,
unseen and without-flagged views, both interval sets of comparison D, the cluster counts and the floor, the masked
view and stage S's real points; the summary says how many rows and positives left each one. It touches no ring
reading and no fit. Two readings keep the notices, and the summary says so: the control and tier-1 directions
(report_s45.validation_sign, chosen on the validation rows that are not cold), and the real capped row, which stands
on the same stored subset rows as the stored methods beside it (its notice count is worked out here, outside the
capped record, from the rule as installed).

Records go to records/ under the stage's root (out_dir for "first", seed_<k>/, t/, u/), and under posthoc_<n>/ when
the active freeze is a flagged post hoc one. A record is reused on a rerun only when its settings (including the
sha256 of the active freeze file), its input files' sha256 and its code_sha (the sha256 of the files RECORD_CODE
lists for its kind) are unchanged (the rule of c0_checks.run_c0, widened by rulings R27 and R35).
"""

from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

from citecurv.eval.learner import decide
from citecurv.eval.learner import train
from citecurv.eval.learner.features import CODE_FILES, FEATURE_SETS, FEATURES, file_sha256

RECORD_CODE = {  # report.py builds the sides of every record, so a fix there remakes every kind (review C2)
    "ring": ("src/citecurv/eval/learner/records_ring.py", "src/citecurv/eval/report_s45.py",
             "src/citecurv/eval/metrics.py", "src/citecurv/eval/inject_run.py", "src/citecurv/eval/learner/report.py"),
    "real": ("src/citecurv/eval/learner/records_real.py", "src/citecurv/eval/report_s43.py",
             "src/citecurv/eval/report_s45.py", "src/citecurv/eval/metrics.py", "src/citecurv/eval/learner/report.py"),
    "capped": ("src/citecurv/eval/learner/records_capped.py", "src/citecurv/eval/baselines/run_s44.py",
               "src/citecurv/eval/report_s45.py", "src/citecurv/eval/metrics.py",
               "src/citecurv/eval/learner/report.py"),
    "matched": ("src/citecurv/eval/learner/records_ring.py", "src/citecurv/eval/report_s45.py",
                "src/citecurv/eval/learner/report.py"),
}
MATCHED_LABEL = "matched on text similarity and balanced in cited age"
MATCHED_SET_NOTE = "text_cosine and dst_age read 0.5 by construction: set by the matching, not a result"
MATCHED_AGE_NOTE = ("a method that leans on cited age may be under-rated by about 0.01 (a placebo with an age term "
                    "read -0.005 to -0.007 on the first test's rows)")
MATCHED_COVER_NOTE = "a result describes the covered planted rows only"
SECOND_TEST_LABEL = "second ring test, without the text giveaway"
TRAINED_ON_RINGS = "trained on rings (learner row)"
NOT_TRAINED_ON_RINGS = "not trained on rings"
LEARNER_REAL_ONLY = "learner row fitted on real cases only (not trained on rings)"
STORED_SOURCE = "stored (results/s44_s45_2026-11)"
SIGN_LIMIT = ("limit: on the real case the direction of the control and tier-1 rows was chosen on validation rows "
              "with the retraction notices in")
CAPPED_KEPT = "capped real rows: {n} notices kept in (same rows as the stored methods beside it)"
TABLES_DIR = "report_tables"  # eval/learner/tables/ holds the feature tables
SHARE_ROWS = {"curvature": ("learner_no_curv", "learner_no_curv_core"), "tgn": ("learner_no_tgn",
                                                                              "learner_no_tgn_core")}


# ----------------------------------------------------------------------------- small parts


def record_code_sha(kind: str, repo_root) -> str:
    """sha256 over the files on the path of one kind of record (RECORD_CODE)."""
    root = Path(repo_root)
    digests = {rel: file_sha256(root / rel) for rel in RECORD_CODE[kind]}
    return hashlib.sha256(json.dumps(digests, sort_keys=True).encode()).hexdigest()


def tree_clean(repo_root) -> tuple[bool, str]:
    """(clean, detail): `git status --porcelain` of the installed tree is empty."""
    try:
        res = subprocess.run(["git", "-C", str(repo_root), "status", "--porcelain"], capture_output=True, text=True,
                             timeout=60)
    except (OSError, subprocess.SubprocessError) as e:
        return False, f"git status failed: {e}"
    if res.returncode != 0:
        return False, res.stderr.strip() or "not a git tree"
    return res.stdout.strip() == "", res.stdout.strip()[:500]


def _ks(a, b):
    from citecurv.eval.inject_run import _ks as ks

    return ks(a, b)


def _auroc(score, y):
    from citecurv.eval.metrics import ranking_metrics

    if y.sum() == 0 or y.sum() == len(y):
        return np.nan
    return float(ranking_metrics(score, y)["auroc"])


def period_drift(table_a: pd.DataFrame, table_b: pd.DataFrame, features=FEATURES) -> pd.DataFrame:
    """Per feature, natural rows of two periods (section 7.5): the KS distance, and the AUROC of the feature itself
    used as a classifier told to separate the two periods (orientation-free, max(a, 1 - a)), on the rows where it is
    finite. numpy only."""
    rows = []
    for f in features:
        a = table_a[f].to_numpy(dtype=float)
        b = table_b[f].to_numpy(dtype=float)
        fa, fb = a[np.isfinite(a)], b[np.isfinite(b)]
        s = np.r_[fa, fb]
        y = np.r_[np.zeros(len(fa)), np.ones(len(fb))]
        auc = _auroc(s, y)
        rows.append({"feature": f, "ks": _ks(fa, fb), "auroc_separate": None if np.isnan(auc) else max(auc, 1 - auc),
                     "nan_share_a": float(np.isnan(a).mean()) if len(a) else None,
                     "nan_share_b": float(np.isnan(b).mean()) if len(b) else None, "n_a": len(a), "n_b": len(b)})
    return pd.DataFrame(rows)


def _planted_rows(tables, truth, level, split):
    out = []
    for r, t in tables.items():
        tr = truth[r]
        ids = tr.loc[tr["group"].astype(str) == f"age_matched/{level}", "event_id"]
        keep = t["event_id"].isin(ids) & ~t["cold_start"].to_numpy(dtype=bool) & (t["split"] == split)
        out.append(t[keep])
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame(columns=FEATURES)


def planted_feature_shift(learn_tables, learn_truth, test_tables, test_truth,
                          features=("burst_z", "s_temp")) -> pd.DataFrame:
    """Per level and feature, the KS distance between the scored planted rows of the learning streams and those of
    the test streams (learning windows 48 / 96 / 191 days against about 69 / 138 / 276; ruling R15)."""
    from citecurv.eval.learner.train import LEVELS

    rows = []
    for level in LEVELS:
        a = _planted_rows(learn_tables, learn_truth, level, "val")
        b = _planted_rows(test_tables, test_truth, level, "test")
        for f in features:
            x, y = a[f].to_numpy(dtype=float), b[f].to_numpy(dtype=float)
            rows.append({"level": level, "feature": f, "ks": _ks(x[np.isfinite(x)], y[np.isfinite(y)]),
                         "n_learning": int(len(x)), "n_test": int(len(y))})
    return pd.DataFrame(rows)


def _scored(t, split):
    return t[(t["split"].to_numpy() == split) & ~t["cold_start"].to_numpy(dtype=bool)]


def nan_share_gate(learning_tables: dict, test_tables: dict, *, points: float) -> dict:
    """Gate of section 7.5: the NaN share of every feature agrees between the learning tables (scored validation
    rows) and the test tables (scored test rows) within `points` percentage points."""
    from citecurv.pipeline import gate

    a = pd.concat([_scored(t, "val") for t in learning_tables.values()], ignore_index=True)
    b = pd.concat([_scored(t, "test") for t in test_tables.values()], ignore_index=True)
    shares, bad = {}, []
    for f in FEATURES:
        sa = float(np.isnan(a[f].to_numpy(dtype=float)).mean()) if len(a) else np.nan
        sb = float(np.isnan(b[f].to_numpy(dtype=float)).mean()) if len(b) else np.nan
        shares[f] = {"learning": sa, "test": sb}
        if not abs(sa - sb) * 100.0 <= float(points):
            bad.append(f)
    return gate(not bad, {"differs": bad, "shares": shares},
                f"the NaN share of every feature agrees between learning and test tables within {points} points")


def check_table_code(table_path, pinned: dict) -> None:
    """Raise ValueError when a feature table's code record differs from the active freeze file's pinned hashes."""
    rp = decide.code_record_path(table_path)
    if not Path(rp).exists():
        raise ValueError(f"{table_path}: no code record beside the table")
    rec = json.loads(Path(rp).read_text(encoding="utf-8"))
    bad = [f for f in CODE_FILES if rec.get(f) != pinned.get(f)]
    if bad:
        raise ValueError(f"{table_path}: built by other code than the active freeze file pins ({bad})")


class _Store:
    """Records under one folder, reused under the rule of the module docstring."""

    def __init__(self, root: Path, repo_root, base_settings: dict):
        self.root, self.repo, self.base = Path(root), Path(repo_root), dict(base_settings)
        self.root.mkdir(parents=True, exist_ok=True)

    def get(self, name, kind, settings, inputs, make):
        from citecurv.eval.report_s45 import _changed_inputs, _inputs, _safe

        p = self.root / f"{_safe(name)}.json"
        settings = {**self.base, **settings}
        code = record_code_sha(kind, self.repo)
        if p.exists():
            rec = json.loads(p.read_text(encoding="utf-8"))
            if rec.get("settings") == settings and rec.get("code_sha") == code and not _changed_inputs(rec):
                return rec
        rec = make()
        rec["inputs"] = {**(rec.get("inputs") or {}), **_inputs([Path(x) for x in inputs])}
        rec.update(settings=settings, code_sha=code, record_kind=kind, name=name, made_at=_stamp())
        p.write_text(json.dumps(rec, indent=1, default=_json_default), encoding="utf-8")
        return json.loads(p.read_text(encoding="utf-8"))


def _stamp() -> str:
    from datetime import datetime, timezone

    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


def _sha_or_none(path):
    from citecurv.eval.report_s43 import sha256

    return sha256(path) if path else None


def claim_line(claim: str, c: dict) -> str:
    """The summary line of one claim (section 7.3): the verdict on AUROC and, beside it under its own name, the AP
    reading; when the two differ the line says so and picks neither."""
    v, a = c["verdict"]["outcome"], c["ap_reading"]["outcome"]
    line = f"{claim}: {v.upper()} (AP reading: {a.upper()})"
    if v != a:
        line += "; the two readings differ and neither is picked"
    if v == "not established" and c["verdict"].get("failed"):
        line += f"; not enough evidence against {', '.join(c['verdict']['failed'])}"
    return line


def _json_default(o):
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, (Path,)):
        return str(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


# ----------------------------------------------------------------------------- the run


def run_learner(spec: dict) -> list[dict]:
    """One phase of the combined learner (module docstring). Returns the records made or reused."""
    phase = spec["phase"]
    if phase in decide.FIT_PHASES:
        return _fitting_phase(spec)
    if phase != "final":
        raise ValueError(f"unknown phase {phase!r}")
    return _Final(spec).run()


def _fitting_phase(spec: dict) -> list[dict]:
    out, repo = Path(spec["out_dir"]), Path(spec["repo_root"])
    phase = spec["phase"]
    fit_spec = {**spec["fit"], "phase": phase, "out_dir": out, "config": repo / decide.YAML,
                "tgn_seed": int(spec.get("tgn_seed", 0))}
    inputs = decide.fit_inputs(fit_spec)
    cfg = inputs["config"]
    if phase == "rehearsal":
        reh = decide.rehearsal(inputs, cfg)
        ctl = decide.shuffled_truth_control(inputs, cfg, n_shuffles=int(spec.get("n_shuffles",
                                                                                  cfg["rehearsal"]["n_shuffles"])))
        al = decide.alarms(reh, ctl, cfg)
        rec = decide.write_rehearsal(out, repo, reh, ctl, al)
        return [{"kind": "rehearsal", **rec, "control": ctl, "alarms": al}]
    if phase == "freeze":
        clean, detail = tree_clean(repo)
        if not clean and not spec.get("allow_dirty_tree"):
            raise ValueError(f"K3f: the installed tree is not clean: {detail}")
        decide.freeze_refusals(out, repo, post_hoc=bool(spec.get("post_hoc")))  # before any fit (review C4)
        probes = json.loads((out / "probes.json").read_text(encoding="utf-8"))
        nthread = decide.nthread_from_probe(probes, cfg)
        boosters = decide.fit_all(inputs, cfg, out, nthread=nthread)
        fr = decide.write_freeze(out, repo, boosters, nthread=nthread, tables_sha=inputs["tables_sha"],
                                 post_hoc=bool(spec.get("post_hoc")))
        return [{"kind": "freeze", **fr}]
    rec = decide.fit_seed(inputs, cfg, out, repo, k=int(spec["tgn_seed"]), component_tol=spec["component_tol"])
    return [{"kind": "fit_seed", **rec}]


class _LazyFrames(dict):
    def __init__(self, final, x):
        super().__init__()
        self.final, self.x = final, x

    def __missing__(self, key):
        row, fold = key
        self[key] = v = self.final.frame(row, fold, self.x.table)
        return v


class _Final:
    def __init__(self, spec):
        self.spec = spec
        self.out, self.repo = Path(spec["out_dir"]), Path(spec["repo_root"])
        self.stage = spec.get("stage", "first")
        if self.stage not in ("first", "S", "T", "U"):
            raise ValueError(f"unknown stage {self.stage!r}")
        self.k = int(spec.get("tgn_seed", 0) or 0)
        self.cfg = decide._load_yaml(self.repo / decide.YAML)
        self.n_draws, self.seed = int(spec.get("n_draws", 1000)), int(spec.get("seed", 0))
        self.labels = pd.read_parquet(spec["labels"])
        sp = spec.get("slice_works")
        self.slice_ids = set(pd.read_parquet(sp, columns=["work_id"])["work_id"].astype(str)) if sp else None
        self.view = "primary" if self.slice_ids is not None else "all"
        self._boosters = {}
        self.records = []
        self._notice_cache = None
        self.notice_summary = {}
        self.capped_notices = None

    # ------------------------------------------------------------------ guards
    def _guards(self):
        if self.stage == "first":  # the verdict's view and the NaN-share gate are not optional (review C6)
            for key in ("slice_works", "learning_tables"):
                if not self.spec.get(key):
                    raise ValueError(f"stage first: the final spec has no {key}")
        if self.stage in ("S", "T", "U") and not (self.out / "manifest_K3.json").exists():
            raise ValueError(f"stage {self.stage}: the first result (manifest_K3.json) does not exist yet")
        if self.stage == "S":
            if self.k < 1:
                raise ValueError("stage S needs tgn_seed k > 0")
            decide.check_seed_freeze(self.out, self.k)
        elif self.k:
            raise ValueError(f"stage {self.stage} runs on TGN seed 0 only")
        if self.stage == "T":
            decide.check_stage_t(self.out, self.repo, self.cfg)
        nat = self.spec.get("natural")
        if nat and self.stage in ("first", "S"):  # the notice rule reads them after the opening: check before it
            tt = nat.get("titles") or {}
            gone = [k for k in ("works", "cited_joint") if not tt.get(k) or not Path(tt[k]).exists()]
            if gone:
                raise ValueError(f"stage {self.stage}: natural.titles lacks {gone} (the retraction-notice rule reads "
                                 "works.parquet and cited_joint.parquet)")
        chk = decide.check_freeze(self.out, self.repo)
        path, fr = decide._active_freeze(self.out)
        self.freeze_check, self.freeze = chk, fr
        for t in self._test_table_paths():
            check_table_code(t, fr["pinned"])
        if self.stage == "S":
            self._seed_tables_check()
        learn = {int(r): pd.read_parquet(p) for r, p in (self.spec.get("learning_tables") or {}).items()}
        self.learning_tables = learn
        self.test_tables = {x["r"]: pd.read_parquet(x["table"]) for x in self.spec["realisations"]}
        if learn:
            g = nan_share_gate(learn, self.test_tables, points=float(self.cfg["nan_share_gate_points"]))
            if g["status"] != "PASS":
                raise ValueError(f"NaN-share gate FAIL: {g['value']['differs']}")
            self.nan_gate = g
        root = self.out
        if chk["post_hoc"]:
            root = self.out / chk["freeze_file"].replace("freeze_", "").replace(".json", "")
        sub = {"first": "", "S": f"seed_{self.k}", "T": "t", "U": "u"}[self.stage]
        self.base_root = root
        self.root = root / sub if sub else root
        self.store = _Store(self.root / "records", self.repo,
                            {"freeze_sha256": chk["freeze_sha256"], "post_hoc": chk["post_hoc"], "stage": self.stage,
                             "tgn_seed": self.k, "n_draws": self.n_draws, "seed": self.seed,
                             "slice_works_sha256": _sha_or_none(self.spec.get("slice_works")),
                             **({"label": SECOND_TEST_LABEL} if self.stage == "T" else {})})

    def _seed_tables_check(self):
        """Ruling R28 on the test side (review L2): every seed-k test table differs from K3b's table of the same stream
        only where the TGN enters; a FAIL raises before opened.json is touched."""
        if "component_tol" not in self.spec:
            raise ValueError("stage S needs component_tol (the cross-host tolerance S2f and S2 measured)")
        for path in self._test_table_paths():
            seed0 = self.out / "tables" / Path(path).name
            if not seed0.exists():
                raise ValueError(f"stage S: K3b's table {seed0.name} is missing")
            g = decide.seed_tables_differ_only_by_tgn(pd.read_parquet(seed0), pd.read_parquet(path), tol=1e-12,
                                                      component_tol=self.spec["component_tol"])
            if g["status"] != "PASS":
                raise ValueError(f"stage S: the seed-{self.k} test table {Path(path).name} differs from K3b's beyond "
                                 f"the TGN columns: {g['value']}")

    def _test_table_paths(self):
        paths = [x["table"] for x in self.spec["realisations"]]
        paths += [x["table"] for x in self.spec.get("pooled_realisations") or []]
        nat = self.spec.get("natural")
        if nat and self.stage in ("first", "S"):
            paths.append(nat["table"])
        return paths

    # ------------------------------------------------------------------ boosters and frames
    def booster(self, row, fold, left_out=None):
        key = (row, fold, left_out)
        if key not in self._boosters:
            self._boosters[key] = decide.load_booster(self.out, row, fold, left_out=left_out, tgn_seed=self.k)
        return self._boosters[key]

    def booster_path(self, row, fold, left_out=None):
        name = f"{row}__{fold}" + (f"__without_{left_out}" if left_out is not None else "")
        if self.k:
            listing = json.loads((self.out / f"freeze_seed_{self.k}.json").read_text(encoding="utf-8"))["boosters"]
        else:
            listing = self.freeze["boosters"]
        return self.out / listing[name]["path"]

    def frame(self, row, fold, table, left_out=None):
        feats = FEATURE_SETS[decide.ROWS[row][0]]
        return train.score(self.booster(row, fold, left_out), table, feats, part="test")

    # ------------------------------------------------------------------ run
    def run(self):
        self._guards()
        self.reals = [self._realisation(x) for x in self.spec["realisations"]]
        self.pooled = [self._realisation(x) for x in self.spec.get("pooled_realisations") or []]
        if self.stage == "first" and self.spec.get("anchor"):
            self._anchor()
        decide.mark_opened(self.out, stage=self.stage if not self.k else f"S{self.k}",
                           commit=str(self.spec.get("commit")))
        if self.stage == "S":
            return self._stage_s()
        rows = list(decide.ROWS)
        self._learner_frames(self.reals + self.pooled, rows)
        self._injection_records(self.reals, rows)
        comp_a = decide.COMPARISON_T if self.stage == "T" else decide.COMPARISON_A
        deltas = self._deltas(self.reals, comp_a, plain=self.stage in ("first", "U"))
        summary = {"stage": self.stage, "claims": self._claims(deltas, comp_a), "shares": self._shares(deltas),
                   "freeze": self.freeze_check}
        if self.stage == "T":
            summary["label"] = SECOND_TEST_LABEL
        if self.stage == "U":
            pooled = self._deltas(self.reals + self.pooled, comp_a, plain=True, tag="pooled")
            first = self._first_summary()
            summary["stage_u"] = {}
            for claim in ("claim_1", "claim_2"):
                comps = decide.CLAIMS[claim]
                summary["stage_u"][claim] = decide.stage_u_reading(
                    first["claims"][claim]["auroc_intervals"], self._claim_iv(deltas, comps, "auroc"),
                    self._claim_iv(pooled, comps, "auroc"))
        if self.stage == "first":
            summary["claims"]["claim_3"] = self._real_track()
            self._capped()
            summary["notices"] = self.notice_summary
            if self.capped_notices is not None:
                summary["notices_capped_real"] = self.capped_notices
            self._contributions()
            summary["diagnostics"] = self._diagnostics()
        summary["amendments"] = self._amendments()
        summary["lines"] = self._summary_lines(summary)
        self._write_summary(summary)
        self._tables()
        if self.stage in ("first", "U"):  # after the summary is on disk: a fault here cannot lose claims 1 to 3
            summary["matched"] = self._matched_summary(comp_a)
            summary["lines"] = self._summary_lines(summary)
            self._write_summary(summary)
        return self.records

    # ------------------------------------------------------------------ parts
    def _realisation(self, x):
        from citecurv.eval.report_s45 import _check_planted, _Realisation

        pdir = Path(x["planted"])
        _check_planted(pdir)
        cells = {m: Path(d) for m, d in x["cells"].items()}
        if "full" not in cells:
            raise ValueError(f"realisation {x['r']}: no full cell")
        rz = _Realisation({**x, "frames": x.get("frames") or {}}, pd.read_parquet(pdir / "truth.parquet"),
                          pd.read_parquet(pdir / "cartels.parquet"), cells, None)
        rz.table_path = Path(x["table"])
        rz.table = self.test_tables.get(x["r"]) if x["r"] in self.test_tables else pd.read_parquet(x["table"])
        for g in rz.truth["group"].astype(str).unique():
            decide.fold_for_group(g)  # every group name must be one a fold scores
        return rz

    def _learner_frames(self, reals, rows):
        """x.learner[(row, fold)]: the learner's score frame on realisation x, made on first use."""
        for x in reals:
            x.learner = _LazyFrames(self, x)

    def _inputs_of(self, x, row, folds):
        return [x.full_dir / "scores.parquet", x.table_path] + [self.booster_path(row, f) for f in folds]

    def _injection_records(self, reals, rows):
        from citecurv.eval.learner.records_ring import learner_injection_record, seen_record

        for x in reals:
            for row in rows:
                frames = {f: x.learner[(row, f)] for f in decide.FOLDS}
                rec = self.store.get(f"{row}_inj{x.r}", "ring", {"row": row}, self._inputs_of(x, row, decide.FOLDS),
                                     lambda row=row, x=x, frames=frames: learner_injection_record(
                                         row, frames, x.truth, self.labels, run_dir=x.full_dir, injection_seed=x.r,
                                         slice_ids=self.slice_ids))
                self.records.append(rec)
                if x.truth["group"].astype(str).str.startswith("age_matched/").any():
                    self.records.append(self.store.get(
                        f"{row}_seen_inj{x.r}", "ring", {"row": row}, self._inputs_of(x, row, ["all"]),
                        lambda row=row, x=x: seen_record(row, x.learner[(row, "all")], x.truth, self.labels,
                                                         run_dir=x.full_dir, injection_seed=x.r,
                                                         slice_ids=self.slice_ids)))

    def _side_inputs(self, x, method, fold):
        if method in decide.ROWS:
            return [x.table_path, self.booster_path(method, fold)]
        if method in x.cells:
            return [x.cells[method] / "scores.parquet"]
        return [Path(x.frames[method]["path"])]

    def _side(self, x, method, fold):
        """(scores-layout frame, input files) of one side of a comparison on realisation x for a group of `fold`."""
        from citecurv.eval.report_s45 import as_scores_frame

        if method in decide.ROWS:
            f = as_scores_frame(x.full_run(), x.learner[(method, fold)], sign=1, nan_rule="none")
            return f, [x.table_path, self.booster_path(method, fold)]
        frame, path = x.side(method, self.labels)
        return frame, [path]

    def _deltas(self, reals, comp_a, *, plain, tag="main"):
        """{(a, b): {group: cartel_delta result}} for comparisons A, B, C on the age-matched groups and E on the plain
        groups (when `plain`)."""
        from citecurv.eval.report_s45 import cartel_delta, delta_record

        groups = sorted({g for x in reals for g in x.truth["group"].astype(str).unique()})
        aged = [g for g in groups if g.startswith("age_matched/")]
        plain_g = [g for g in groups if g.startswith("plain/")] if plain else []
        comps = [("learner_full", m) for m in comp_a] + [("learner_full", "learner_cheap")]
        comps += [("learner_full", r) for r in (*SHARE_ROWS["curvature"], *SHARE_ROWS["tgn"])]
        todo = [(c, g) for c in comps for g in aged] + [(("learner_full", m), g) for m in decide.COMPARISON_E
                                                        for g in plain_g]
        reals = sorted(reals, key=lambda x: x.r)
        rs = [x.r for x in reals]
        out = {}
        for (a, b), g in todo:
            fold = decide.fold_for_group(g)

            def make(a=a, b=b, g=g, fold=fold):
                pairs = {}
                for x in reals:
                    fa, _ = self._side(x, a, fold)
                    fb, _ = self._side(x, b, fold)
                    pairs[x.r] = (fa, fb)
                res = cartel_delta(pairs, {x.r: x.truth for x in reals}, {x.r: x.cartels for x in reals},
                                   self.labels, events_by_r={x.r: x.full_run()[["event_id", "src_id", "dst_id"]]
                                                             for x in reals},
                                   slice_ids=self.slice_ids, n_draws=self.n_draws, seed=self.seed, groups=[g])
                rec = delta_record((a, b), "scored", res, realisations=rs)
                rec["fold"] = fold
                return rec

            inputs = []
            for x in reals:
                inputs += self._side_inputs(x, a, fold) + self._side_inputs(x, b, fold) + [x.full_dir / "scores.parquet"]
            rec = self.store.get(f"delta_{tag}_{a}__{b}__{g}", "ring", {"comparison": [a, b], "group": g,
                                                                         "realisations": rs}, inputs, make)
            self.records.append(rec)
            out.setdefault((a, b), {})[g] = rec["groups"][g]
        return out

    def _iv(self, res_by_group, metric):
        from citecurv.eval.learner.train import LEVELS

        out = {}
        for lv in LEVELS:
            g = f"age_matched/{lv}"
            if g not in res_by_group:
                continue
            v = res_by_group[g][self.view][metric]
            out[lv] = {"point": v["delta"], "lo": v["lo"], "hi": v["hi"]}
        return out

    def _claim_iv(self, deltas, comparators, metric):
        return {m: self._iv(deltas[("learner_full", m)], metric) for m in comparators}

    def _claims(self, deltas, comp_a):
        claims = {}
        for claim, comps in (("claim_1", comp_a), ("claim_2", ("learner_cheap",))):
            iv = {m: self._claim_iv(deltas, comps, m) for m in ("auroc", "ap")}
            claims[claim] = {"verdict": decide.claim_outcome(iv["auroc"]), "ap_reading": decide.claim_outcome(iv["ap"]),
                             "auroc_intervals": iv["auroc"], "ap_intervals": iv["ap"],
                             "comparators": list(comps)}
        return claims

    def _shares(self, deltas):
        out = {}
        for block, (upper_row, lower_row) in SHARE_ROWS.items():
            up = self._iv(deltas[("learner_full", upper_row)], "auroc")
            lo = self._iv(deltas[("learner_full", lower_row)], "auroc")
            case = decide.share_reading(up, lo)
            out[block] = {"case": case, "sentence": self.cfg["share_wording"][block][case], "upper": up, "lower": lo}
        return out

    def _matched(self, reals, tag, comp_a):
        """The raw matched reading (decide.matched_reading's input) of one set of realisations: per level the gates'
        numbers (decide.matched_level), per comparison learner_full - m the interval (decide.matched_delta), on the
        sets of records_ring.matched_rows, and per level and realisation the same numbers on that realisation alone;
        one record "matched_<tag>" of kind "matched". A method's NaN scores reach the reading as as_scores_frame leaves
        them: a family with a neutral value (tier 1) has its NaN filled with that value first, so only what is still NaN
        ranks last (the stored tier-1 frames hold no NaN: injection_main.csv, n_nan 0)."""
        from citecurv.eval.learner.records_ring import matched_rows, matched_scores
        from citecurv.eval.learner.train import LEVELS

        reals = sorted(reals, key=lambda x: x.r)
        comps = list(comp_a) + ["learner_cheap", *SHARE_ROWS["curvature"], *SHARE_ROWS["tgn"]]

        def make():
            rows = {x.r: matched_rows(x.full_run(), x.truth, self.labels, x.frame("text_cosine"), x.frame("dst_age"),
                                      r=x.r, slice_ids=self.slice_ids) for x in reals}
            levels, per_r, ivs = {}, {}, {m: {} for m in comps}
            for lv in LEVELS:
                fold = decide.fold_for_group(f"age_matched/{lv}")
                streams = [{**rows[x.r]["levels"][lv], "nat_cos": rows[x.r]["nat"]["cos"],
                            "nat_age": rows[x.r]["nat"]["age"]} for x in reals]
                levels[lv] = decide.matched_level(streams)
                per_r[lv] = {str(x.r): decide.matched_level([st]) for x, st in zip(reals, streams)}
                full = [self._side(x, "learner_full", fold)[0] for x in reals]
                for m in comps:
                    args = {"sets": [], "nat_a": [], "nat_b": [], "plant_a": [], "plant_b": [], "clusters": []}
                    for x, fa in zip(reals, full):
                        fb = self._side(x, m, fold)[0]
                        nat, lvr = rows[x.r]["nat"]["ids"], rows[x.r]["levels"][lv]
                        args["sets"].append(lvr["sets"])
                        args["clusters"].append(lvr["clusters"])
                        args["nat_a"].append(matched_scores(fa, nat))
                        args["nat_b"].append(matched_scores(fb, nat))
                        args["plant_a"].append(matched_scores(fa, lvr["plant_ids"]))
                        args["plant_b"].append(matched_scores(fb, lvr["plant_ids"]))
                    ivs[m][lv] = decide.matched_delta(**args)
            claims = {"claim_1": {m: ivs[m] for m in comp_a}, "claim_2": {"learner_cheap": ivs["learner_cheap"]}}
            shares = {b: {"upper": ivs[up], "lower": ivs[low]} for b, (up, low) in SHARE_ROWS.items()}
            return {"kind": "matched", "tag": tag, "realisations": [x.r for x in reals], "levels": levels,
                    "per_realisation": per_r, "claims": claims, "shares": shares}

        inputs = []
        for x in reals:
            inputs += [x.full_dir / "scores.parquet", Path(x.frames["text_cosine"]["path"]),
                       Path(x.frames["dst_age"]["path"])]
            for lv in LEVELS:
                fold = decide.fold_for_group(f"age_matched/{lv}")
                for m in ["learner_full", *comps]:
                    inputs += self._side_inputs(x, m, fold)
        rec = self.store.get(f"matched_{tag}", "matched", {"realisations": [x.r for x in reals], "tag": tag},
                             sorted(set(inputs), key=str), make)
        self.records.append(rec)
        return {k: rec[k] for k in ("levels", "per_realisation", "claims", "shares")}

    def _matched_summary(self, comp_a):
        """Stage first: the first test's matched reading alone. Stage U: the fresh and the six pooled realisations,
        and the first test's raw reading from its summary (None when that summary has none)."""
        if self.stage == "first":
            raw = {"first": self._matched(self.reals, "first", comp_a)}
            return {"raw": raw, "readings": decide.matched_reading(raw["first"], None, None)}
        raw = {"fresh": self._matched(self.reals, "fresh", comp_a),
               "pooled": self._matched(self.reals + self.pooled, "pooled", comp_a)}
        first = ((self._first_summary().get("matched") or {}).get("raw") or {}).get("first")
        return {"raw": raw, "readings": decide.matched_reading(first, raw["fresh"], raw["pooled"])}

    def _matched_lines(self, m):
        """Summary lines of the matched reading: per reading and claim the outcome, the comparators that failed or
        contradicted, the covered share per level and the age note; the shares' frozen sentences; per level the
        counts, natural rows used, residuals and rows lost by reason; per realisation the covered share and the rows
        lost; then the label, evidence against, the consistent flags and the notes."""
        out, rd = [], m["readings"]
        tag = f"[{MATCHED_LABEL}]"

        def lost(st):
            return ", ".join(f"{r} {st['reasons'][r]}" for r in decide.MATCHED_REASONS)

        for name in ("first", "fresh", "pooled"):
            r = rd[name]
            if not r["present"]:
                continue
            raw = m["raw"].get(name) or {}
            levels = raw.get("levels") or {}
            cover = ", ".join(f"{lv} {st['coverage']:.3f} ({st['n_covered']} of {st['n_planted']})"
                              for lv, st in levels.items())
            head = f"{tag} {name}" + (" (first test; not blind for the stored methods)" if name == "first" else "")
            if r["readable"]:
                for c, o in r["claims"].items():
                    line = f"{head} {c}: {o['outcome'].upper()}"
                    if o["contradicted_by"]:
                        line += f"; contradicted by: {', '.join(o['contradicted_by'])}"
                    not_est = [x for x in o["failed"] if x not in o["contradicted_by"]]
                    if not_est:
                        line += f"; not established against: {', '.join(not_est)}"
                    out.append(f"{line}; covered share {cover}; {MATCHED_AGE_NOTE}")
                for b, case in r["shares"].items():
                    out.append(f"{head} {b} share: {self.cfg['share_wording'][b][case]}")
            else:
                out.append(f"{head}: {r['why']}; covered share {cover}")
            for lv, st in levels.items():
                mp, mm = st["mix_plus"]["mean_u"], st["mix_minus"]["mean_u"]
                out.append(f"{tag} {name} {lv}: covered share {st['coverage']:.3f} ({st['n_covered']} of "
                           f"{st['n_planted']}, {st['n_cartels']} cartels, natural rows used "
                           f"{st['natural_rows_used']}); age and text residual z_text + z_age "
                           f"{mp if mp is None else round(mp, 4)}, z_text - z_age {mm if mm is None else round(mm, 4)}"
                           f"; lost: {lost(st)}")
            for lv, by_r in (raw.get("per_realisation") or {}).items():
                for rr, st in by_r.items():
                    out.append(f"{tag} {name} {lv} inj{rr}: covered share {st['coverage']:.3f} ({st['n_covered']} "
                               f"of {st['n_planted']}); lost: {lost(st)}")
        if rd.get("label"):
            out.append(f"{tag} {rd['label']}")
        if rd["evidence_against"]:
            out.append(f"{tag} evidence against: {', '.join(rd['evidence_against'])}")
        for c, v in rd["consistent"].items():
            if v is not None:
                out.append(f"{tag} {c}: " + (v if isinstance(v, str) else (
                    "consistent" if v else f"not consistent ({rd['breaking'][c]})")))
        out += [f"{tag} note: {n}" for n in (MATCHED_SET_NOTE, MATCHED_AGE_NOTE, MATCHED_COVER_NOTE)]
        return out

    def _first_summary(self):
        p = self.base_root / "records" / "summary.json"  # the active freeze's first result (review B5)
        if not p.exists():
            raise ValueError("the first result's summary.json is missing")
        return json.loads(p.read_text(encoding="utf-8"))

    # ------------------------------------------------------------------ real track (stage first)
    def _natural(self):
        nat = self.spec["natural"]
        from citecurv.eval.report_s45 import _read_run

        run = _read_run(Path(nat["cells"]["full"]))
        table = pd.read_parquet(nat["table"])
        batches = json.loads(Path(nat["batches"]).read_text(encoding="utf-8")) if nat.get("batches") else None
        return nat, run, table, batches

    def _notice(self, run=None):
        """(event_id -> keep of the retraction-notice rule over the natural run, the two title files), worked out
        once per phase."""
        from citecurv.eval.learner.records_real import notice_keep, read_titles

        if self._notice_cache is None:
            tt = self.spec["natural"].get("titles") or {}
            if not tt.get("works") or not tt.get("cited_joint"):
                raise ValueError("the real track needs natural.titles {works, cited_joint}: the retraction-notice "
                                 "rule reads them")
            if run is None:
                run = self._natural()[1]
            keep = notice_keep(run[["event_id", "src_id", "dst_id"]], read_titles(tt["works"], tt["cited_joint"]))
            self._notice_cache = keep, [Path(tt["works"]), Path(tt["cited_joint"])]
        return self._notice_cache

    def _flagged(self, run):
        """event_id -> keep of the view without the OpenAlex-flagged works (choice 3), or None without the mask file."""
        mpath = self.out / "mask_work_ids.parquet"
        if not mpath.exists():
            return None
        flagged = set(pd.read_parquet(mpath)["work_id"].astype(str))
        return pd.Series(~(run["src_id"].astype(str).isin(flagged) | run["dst_id"].astype(str).isin(flagged))
                         .to_numpy(), index=run["event_id"].to_numpy(dtype=np.int64))

    def _notice_counts(self, run, views):
        """The rows and positives the notice rule took out of each view's scored test rows, and the notices among
        the validation rows the directions were chosen on (report_s45.validation_sign reads the ones not cold), which
        stay in."""
        from citecurv.eval.learner.records_real import notice_counts

        notice, _ = self._notice(run)
        cold = run["cold_start"].to_numpy(dtype=bool)
        scored = run[(run["split"] == "test") & ~cold]
        got = notice_counts(scored[["event_id"]], self.labels, notice, views)
        got.update(notice_counts(run.loc[(run["split"] == "val").to_numpy() & ~cold, ["event_id"]], self.labels,
                                 notice, {"validation (directions)": None}))
        return got

    def _real_sides(self, nat, run, table, rows):
        from citecurv.eval.report_s45 import FAMILY_RULES, _read_run, as_scores_frame, validation_sign

        sides, inputs = {}, {}
        self.raw_real = {}
        for row in rows:
            f = train.score(self.booster(row, "all"), table, FEATURE_SETS[decide.ROWS[row][0]], part="test")
            self.raw_real[row] = f
            sides[row] = as_scores_frame(run, f, sign=1, nan_rule="none")
            inputs[row] = [Path(nat["table"]), self.booster_path(row, "all")]
        for m, d in (nat.get("cells") or {}).items():
            sides[m] = _read_run(Path(d))
            inputs[m] = [Path(d) / "scores.parquet"]
        for m, fsp in (nat.get("frames") or {}).items():
            fr = pd.read_parquet(fsp["path"])
            sign = fsp.get("sign")
            if sign is None:
                sign = validation_sign(run, fr, self.labels) if fsp["family"] in ("control", "tier1") else 1
            sides[m] = as_scores_frame(run, fr, sign=sign, nan_rule=FAMILY_RULES[fsp["family"]],
                                       neutral=fsp.get("neutral"))
            inputs[m] = [Path(fsp["path"])]
        return sides, inputs

    def _real_track(self):
        from citecurv.eval.learner.records_real import (claim_intervals, learner_real_intervals,
                                                       positive_cluster_counts, unseen_floor, unseen_identity_mask)

        nat, run, table, batches = self._natural()
        if not batches:
            raise ValueError("the real track needs the stored real track's batch map (natural.batches)")
        rows = sorted({r for pair in decide.COMPARISON_D for r in pair if r in decide.ROWS})
        from citecurv.eval.learner.records_real import NOTICE_RULE, and_keep

        sides, inputs = self._real_sides(nat, run, table, rows)
        notice, notice_ins = self._notice(run)
        unseen = unseen_identity_mask(run[["event_id", "src_id", "dst_id", "t"]], self.labels, int(nat["cutoff_c"]))
        mask = and_keep(unseen, notice)
        self._real_rows(nat, run, sides, inputs, unseen)
        scored = run[(run["split"] == "test") & ~run["cold_start"].to_numpy(dtype=bool)]
        counts = positive_cluster_counts(scored[["event_id", "src_id", "dst_id"]], self.labels, batches, mask)
        counts_main = positive_cluster_counts(scored[["event_id", "src_id", "dst_id"]], self.labels, batches, notice)
        leads = unseen_floor(counts, self.cfg["unseen_floor"])
        views = {"main": None, "unseen": unseen}
        flagged = self._flagged(run)
        if flagged is not None:
            views["without_flagged"] = flagged
        self.notice_summary.update(self._notice_counts(run, views))
        recs = []
        for a, b in decide.COMPARISON_D:
            for view, row_mask in (("scored", notice), ("unseen", mask)):
                ins = inputs[a] + inputs[b] + [Path(nat["cells"]["full"]) / "scores.parquet"] + notice_ins
                got = self.store.get(
                    f"real_{view}_{a}__{b}", "real", {"comparison": [a, b], "view": view,
                                                     "batches_sha256": _sha_or_none(nat["batches"]),
                                                     "notices": NOTICE_RULE},
                    ins, lambda a=a, b=b, row_mask=row_mask, view=view: {
                        "kind": "report", "pair": [a, b],
                        "intervals": learner_real_intervals([(a, sides[a], b, sides[b])], self.labels,
                                                            run[["event_id", "src_id", "dst_id"]], batches,
                                                            row_mask=row_mask, n_draws=self.n_draws,
                                                            seed=self.seed, view=view)})
                self.records.append(got)
                recs += got["intervals"]
        out = {"counts_unseen": counts, "counts_main": counts_main, "unseen_leads": leads,
               "headline_view": "unseen" if leads else None}
        if leads:
            iv = {m: claim_intervals(recs, "learner_full", decide.COMPARISON_REAL, metric=m, view="unseen")
                  for m in ("auroc", "ap")}
        else:
            iv = {"auroc": None, "ap": None}
            out["note"] = ("below the floor of section 7.1: both views are description only; the main view can "
                           "reward recognising works seen in an earlier period")
        out.update(verdict=decide.claim_outcome(iv["auroc"], levels_needed=3),
                   ap_reading=decide.claim_outcome(iv["ap"], levels_needed=3), auroc_intervals=iv["auroc"],
                   ap_intervals=iv["ap"], comparators=list(decide.COMPARISON_REAL))
        self._masked_view(nat, run, sides)
        return out

    def _real_rows(self, nat, run, sides, inputs, unseen):
        """Every side's own real-case numbers on the main view, the unseen-identities view and (choice 3) the view
        without the OpenAlex-flagged works (review C3)."""
        from citecurv.eval.learner.records_real import NOTICE_RULE, and_keep, real_rows

        notice, notice_ins = self._notice(run)
        masks = {"main": notice, "unseen": and_keep(unseen, notice)}
        mpath = self.out / "mask_work_ids.parquet"
        ins = ([Path(nat["cells"]["full"]) / "scores.parquet"] + [p for m in sorted(inputs) for p in inputs[m]]
               + notice_ins)
        flagged = self._flagged(run)
        if flagged is not None:
            masks["without_flagged"] = and_keep(flagged, notice)
            ins.append(mpath)
        got = self.store.get("real_rows", "real", {"methods": sorted(sides), "views": sorted(masks),
                                                   "notices": NOTICE_RULE}, ins,
                             lambda: {"kind": "real_rows", "rows": real_rows(sides, run, self.labels, masks)})
        self.records.append(got)
        self.real_rows = got["rows"]

    def _masked_view(self, nat, run, sides):
        """Per-row real records and the masked view of choice 3 (without the OpenAlex-flagged works) through
        report_s45.real_track_records."""
        from citecurv.eval.learner.records_real import NOTICE_RULE, and_keep
        from citecurv.eval.report_s45 import real_track_records

        mpath = self.out / "mask_work_ids.parquet"
        flagged = self._flagged(run)
        if flagged is None:
            return
        notice, notice_ins = self._notice(run)
        keep = and_keep(flagged, notice)
        frames = {row: {"frame": f, "family": "baseline"} for row, f in self.raw_real.items()}
        batches = json.loads(Path(nat["batches"]).read_text(encoding="utf-8"))
        got = self.store.get("real_masked_views", "real", {"rows": sorted(frames), "notices": NOTICE_RULE},
                             [Path(nat["cells"]["full"]) / "scores.parquet", mpath, *notice_ins],
                             lambda: {"kind": "report", "records": real_track_records(
                                 [Path(nat["cells"]["full"])], frames, self.labels, {"without_flagged": keep},
                                 batches, compare=(), n_draws=self.n_draws, seed=self.seed)})
        self.records.append(got)

    # ------------------------------------------------------------------ capped, contributions, diagnostics
    def _capped(self):
        from citecurv.eval.baselines.run_s44 import load_capped
        from citecurv.eval.learner.records_capped import capped_learner_records
        from citecurv.eval.learner.records_real import notice_counts

        for c in self.spec.get("capped") or []:
            subset = load_capped(c["dir"])
            if c["track"] == "injection":
                x = next(x for x in self.reals if x.r == int(c["r"]))
                by_fold = {f: x.learner[("learner_full", f)] for f in decide.FOLDS}
                table_path = x.table_path
            else:
                nat = self.spec["natural"]
                table = pd.read_parquet(nat["table"])
                by_fold = {"all": train.score(self.booster("learner_full", "all"), table, FEATURES, part="test")}
                table_path = Path(nat["table"])
                # the capped row keeps the notices (the stored rows beside it hold them and cannot be remade); their
                # count is worked out here on every run, outside the record, so it follows the rule as installed
                ids = pd.DataFrame({"event_id": np.asarray(subset.event_ids, dtype=np.int64)})
                cls = pd.DataFrame({"event_id": ids["event_id"], "label": np.asarray(subset.event_class)})
                self.capped_notices = notice_counts(ids, cls, self._notice()[0], {"capped_real": None})["capped_real"]
            name = f"capped_{c['track']}" + (f"_inj{c['r']}" if c["track"] == "injection" else "")
            got = self.store.get(name, "capped", {"track": c["track"]},
                                 [Path(c["dir"]) / "subset.npz", table_path],
                                 lambda by_fold=by_fold, subset=subset, c=c: {
                                     "kind": "report", "records": capped_learner_records(by_fold, subset, c["track"])})
            self.records.append(got)

    def _contributions(self):
        from citecurv.eval.learner.records_ring import contribution_frame

        boosters = {f: self.booster("learner_full", f) for f in decide.FOLDS}
        for x in self.reals:
            p = self.root / "records" / f"contributions_inj{x.r}.parquet"

            def make(x=x, p=p):
                c = contribution_frame(boosters, x.table, x.truth)
                c.to_parquet(p, index=False)
                return {"kind": "contributions", "file": p.name, "n_rows": int(len(c))}

            rec = self.store.get(f"contributions_inj{x.r}", "ring", {},
                                 [x.table_path] + [self.booster_path("learner_full", f) for f in decide.FOLDS], make)
            if not p.exists():  # the record survived but its file did not: make both again
                rec = make()
            self.records.append(rec)

    def _diagnostics(self):
        from citecurv.eval.learner.records_ring import loso_range

        out = {}
        learn, learn_truth = self.learning_tables, {int(r): pd.read_parquet(p) for r, p in
                                                    (self.spec.get("learning_truth") or {}).items()}
        if learn:
            r0 = min(learn)
            t0 = self.reals[0]
            nat_l = learn[r0][~learn[r0]["event_id"].isin(learn_truth.get(r0, pd.DataFrame({"event_id": []}))
                                                         ["event_id"])]
            nat_t = _scored(t0.table[~t0.table["event_id"].isin(t0.truth["event_id"])], "test")
            drift = period_drift(_scored(nat_l, "val"), nat_t)
            drift.to_csv(self.root / "records" / "period_drift.csv", index=False)
            out["period_drift"] = "period_drift.csv"
            if learn_truth:
                shift = planted_feature_shift(learn, learn_truth, {x.r: x.table for x in self.reals},
                                              {x.r: x.truth for x in self.reals})
                shift.to_csv(self.root / "records" / "planted_feature_shift.csv", index=False)
                out["planted_feature_shift"] = "planted_feature_shift.csv"
            out["nan_gate"] = self.nan_gate["value"]["shares"]
        b = self.booster("learner_full", "all")
        out["gain_importance"] = {k: float(v) for k, v in b.get_score(importance_type="gain").items()}
        streams = sorted(int(n.rsplit("_", 1)[1]) for n in self.freeze["boosters"] if "__without_" in n
                         and n.startswith("learner_full__all__"))
        if streams:
            by_left = {}
            for left in streams:
                by_left[left] = {x.r: {f: self.frame("learner_full", f, x.table, left_out=left) for f in decide.FOLDS}
                                 for x in self.reals}
            rng = loso_range(by_left, {x.r: {"truth": x.truth, "run_dir": x.full_dir} for x in self.reals},
                             self.labels, slice_ids=self.slice_ids)
            out["loso_range"] = {g: list(v) for g, v in rng.items()}
        out["cited_age_nan"] = {x.r: int(np.isnan(_scored(x.table, "test")["cited_age_days"].to_numpy()).sum())
                                for x in self.reals}
        return out

    # ------------------------------------------------------------------ anchor (stage first)
    def _anchor(self):
        from citecurv.eval.c0_checks import anchor_check, c0_tables
        from citecurv.eval.report_s45 import cartel_delta, delta_record, injection_record

        a = self.spec["anchor"]
        groups = [str(g) for g in a["groups"]]
        recs = []
        for x in self.reals:
            recs.append(self.store.get(f"anchor_full_inj{x.r}", "ring", {}, [x.full_dir / "scores.parquet"],
                                       lambda x=x: injection_record("full", "model", None, x.truth, self.labels,
                                                                    x.full_dir, injection_seed=x.r,
                                                                    snapshot="stream", slice_ids=self.slice_ids)))

        def make():
            pairs = {x.r: (x.side("full", self.labels)[0], x.side("dst_age", self.labels)[0]) for x in self.reals}
            res = cartel_delta(pairs, {x.r: x.truth for x in self.reals}, {x.r: x.cartels for x in self.reals},
                               self.labels, events_by_r={x.r: x.full_run()[["event_id", "src_id", "dst_id"]]
                                                         for x in self.reals},
                               slice_ids=self.slice_ids, n_draws=self.n_draws, seed=self.seed, groups=groups)
            return delta_record(("full", "dst_age"), "scored", res, realisations=[x.r for x in self.reals])

        ins = [x.full_dir / "scores.parquet" for x in self.reals]
        recs.append(self.store.get("anchor_delta_full__dst_age", "ring", {"groups": groups}, ins, make))
        g = anchor_check(pd.read_csv(a["main"]), pd.read_csv(a["delta"]), c0_tables(recs), groups=groups)
        (self.root / "records").mkdir(parents=True, exist_ok=True)
        (self.root / "records" / "anchor.json").write_text(json.dumps(g, indent=1, default=_json_default),
                                                          encoding="utf-8")
        if g["status"] != "PASS":
            raise ValueError(f"anchor check FAIL: {g['value']['differs'][:5]}")
        self.anchor = g

    # ------------------------------------------------------------------ stage S
    def _stage_s(self):
        from citecurv.eval.learner.records_ring import learner_injection_record
        from citecurv.eval.report_s45 import injection_record

        first = self._first_summary()
        rows_needed = ("learner_full", "learner_cheap", *SHARE_ROWS["curvature"], *SHARE_ROWS["tgn"])
        self._learner_frames(self.reals, rows_needed)
        comps = [m for m in decide.COMPARISON_A if m != "full_learned"]

        def group_metric(rec, g, m):
            v = (rec["groups"].get(g, {}).get("views", {}).get(self.view) or {}).get("test") or {}
            return v.get(m)

        recs = {}
        for x in self.reals:
            for row in rows_needed:
                frames = {f: x.learner[(row, f)] for f in decide.FOLDS}
                recs[(row, x.r)] = learner_injection_record(row, frames, x.truth, self.labels, run_dir=x.full_dir,
                                                            injection_seed=x.r, slice_ids=self.slice_ids)
            for m in comps:
                if m in x.cells:
                    recs[(m, x.r)] = injection_record(m, "model", None, x.truth, self.labels, x.cells[m],
                                                      injection_seed=x.r, snapshot="stream", slice_ids=self.slice_ids)
                elif m in x.frames:
                    fsp = x.frames[m]
                    recs[(m, x.r)] = injection_record(m, fsp["family"], x.frame(m), x.truth, self.labels, x.full_dir,
                                                      injection_seed=x.r, snapshot="stream",
                                                      slice_ids=self.slice_ids, neutral=fsp.get("neutral"),
                                                      sign=fsp.get("sign"))
        groups = sorted({g for x in self.reals for g in x.truth["group"].astype(str).unique()
                         if g.startswith("age_matched/")})
        points, by_claim = [], {"claim_1": {}, "claim_2": {}}
        others = [*comps, "learner_cheap", *SHARE_ROWS["curvature"], *SHARE_ROWS["tgn"]]
        for b in others:
            for g in groups:
                vals = {}
                for side in ("learner_full", b):
                    for m in ("auroc", "ap"):
                        v = [group_metric(recs[(side, x.r)], g, m) for x in self.reals if (side, x.r) in recs]
                        v = [z for z in v if z is not None]
                        vals[(side, m)] = float(np.mean(v)) if v else np.nan
                row = {"comparison": f"learner_full - {b}", "group": g, "seed": self.k,
                       "auroc_a": vals[("learner_full", "auroc")], "auroc_b": vals[(b, "auroc")],
                       "ap_a": vals[("learner_full", "ap")], "ap_b": vals[(b, "ap")]}
                row["d_auroc"], row["d_ap"] = row["auroc_a"] - row["auroc_b"], row["ap_a"] - row["ap_b"]
                points.append(row)
                level = g.split("/", 1)[1]
                if b in decide.COMPARISON_A:
                    by_claim["claim_1"].setdefault(b, {})[level] = row["d_auroc"]
                if b == "learner_cheap":
                    by_claim["claim_2"].setdefault(b, {})[level] = row["d_auroc"]
        real_rows, claim3_points = self._seed_real_points()
        points += real_rows
        pd.DataFrame(points).to_csv(self.root / "records" / "seed_points.csv", index=False)
        stability = {}

        def finite_points(claim, pts, comparators):
            # every comparator of the claim that exists on seed k needs a finite point (review C1): a NaN point never
            # lies below a bound, so it would read "stable"
            missing = [m for m in comparators if m != "full_learned"
                       and not all(np.isfinite(float(v)) for v in (pts.get(m) or {"-": np.nan}).values())]
            if missing:
                raise ValueError(f"stage S {claim}: no finite seed-{self.k} point for {missing}")

        for claim in ("claim_1", "claim_2"):
            f_iv = first["claims"][claim]["auroc_intervals"]  # every seed-0 comparator: seed 0's own outcome
            finite_points(claim, by_claim[claim], list(f_iv))
            stability[claim] = decide.seed_stability(f_iv, {self.k: by_claim[claim]})
        c3 = first["claims"].get("claim_3") or {}
        if c3.get("auroc_intervals"):
            f_iv = c3["auroc_intervals"]
            pts3 = {m: {"unseen": v} for m, v in (claim3_points or {}).items()}
            finite_points("claim_3", pts3, list(f_iv))
            stability["claim_3"] = decide.seed_stability(f_iv, {self.k: pts3}, levels_needed=3)
        summary = {"stage": "S", "tgn_seed": self.k, "stability": stability, "n_points": len(points),
                   "freeze": self.freeze_check, "note": "points only: no interval is computed on a further seed; a point is the difference of the two "
                           "sides' AUROC means over the realisations, read against seed 0's lower bound from "
                           "cartel_delta's paired, cartel-clustered delta (two estimators of one difference)"}
        summary["lines"] = [f"{c}: {s['stability']} (seed {self.k})" for c, s in stability.items()]
        if self.notice_summary:
            summary["notices"] = self.notice_summary
            summary["lines"] += self._notice_lines(self.notice_summary)
        self._write_summary(summary)
        self.records.append(summary)
        return self.records

    def _seed_real_points(self):
        """Real-case points on the unseen-identities view (no interval): learner_full, learner_cheap and the claim 3
        comparators that exist on seed k."""
        from citecurv.eval.learner.records_real import and_keep, unseen_identity_mask
        from citecurv.eval.metrics import ranking_metrics

        if not self.spec.get("natural"):
            return [], {}
        nat, run, table, _ = self._natural()
        sides, _ = self._real_sides(nat, run, table, ["learner_full", "learner_cheap"])
        notice, _ = self._notice(run)
        unseen = unseen_identity_mask(run[["event_id", "src_id", "dst_id", "t"]], self.labels, int(nat["cutoff_c"]))
        mask = and_keep(unseen, notice)
        self.notice_summary.update(self._notice_counts(run, {"unseen": unseen}))
        y_of = self.labels.set_index("event_id")["label"]
        vals = {}
        for name, f in sides.items():
            s = f[(f["split"] == "test") & ~f["cold_start"].to_numpy(dtype=bool)]
            s = s[np.isfinite(s["total"].to_numpy(dtype=float))]
            s = s[mask.reindex(s["event_id"]).fillna(False).to_numpy(dtype=bool)]
            y = y_of.reindex(s["event_id"]).fillna(0).to_numpy()
            vals[name] = ranking_metrics(s["total"].to_numpy(dtype=float), y) if 0 < y.sum() < len(y) else None
        rows, c3 = [], {}
        for b in [m for m in sides if m not in ("learner_full", "full_learned")]:  # full_learned: no seed-k run
            a_m, b_m = vals["learner_full"], vals[b]
            if a_m is None or b_m is None:
                continue
            rows.append({"comparison": f"learner_full - {b}", "group": "real/unseen", "seed": self.k,
                         "auroc_a": a_m["auroc"], "auroc_b": b_m["auroc"], "ap_a": a_m["ap"], "ap_b": b_m["ap"],
                         "d_auroc": a_m["auroc"] - b_m["auroc"], "d_ap": a_m["ap"] - b_m["ap"]})
            if b in decide.COMPARISON_REAL:
                c3[b] = a_m["auroc"] - b_m["auroc"]
        return rows, c3

    # ------------------------------------------------------------------ summary
    def _summary_lines(self, summary):
        lines = [claim_line(claim, c) for claim, c in summary["claims"].items()]
        for block, s in (summary.get("shares") or {}).items():
            lines.append(f"{block} share: {s['sentence']}")
        for a in summary.get("amendments") or []:
            lines.append(f"amendment {a.get('date')} ({a.get('commit')}): {a.get('what')}; why: {a.get('why')}; "
                         f"word: {a.get('word')}")
        fc = summary.get("freeze") or {}
        was, now = fc.get("versions") or {}, fc.get("versions_now") or {}
        diff = [f"{k} {was.get(k)} -> {now.get(k)}" for k in sorted(set(was) | set(now)) if was.get(k) != now.get(k)]
        if diff:
            lines.append("WARNING: package versions differ from the freeze: " + ", ".join(diff))
        if self.stage == "T":
            lines = [f"[{SECOND_TEST_LABEL}] {ln}" for ln in lines]
        if self.stage == "U":
            for claim, r in summary["stage_u"].items():
                line = (f"{claim}: fresh realisations {r['fresh']['outcome'].upper()}, six pooled "
                        f"{r['pooled']['outcome'].upper()}, first test {r['first']['outcome'].upper()}")
                if r["consistent"] is not None:
                    line += "; consistent" if r["consistent"] else f"; not consistent ({r['breaking']})"
                lines.append(line)
        if summary.get("notices"):
            lines += self._notice_lines(summary["notices"])
        if summary.get("notices_capped_real") is not None:
            lines.append(CAPPED_KEPT.format(n=summary["notices_capped_real"]["rows"]))
        if summary.get("matched"):
            lines += self._matched_lines(summary["matched"])
        return lines

    @staticmethod
    def _notice_lines(n):
        """The rows and positives the retraction-notice rule took out of each real-case view (and the notices the
        validation rows keep), and the limit of the directions."""
        parts = [f"{v} {c['rows']} rows ({c['positives']} positives)" for v, c in n.items()]
        return ["retraction notices left out of the real-case readings (citing work a notice about the cited work): "
                + "; ".join(parts), SIGN_LIMIT]

    def _amendments(self):
        """The dated entries of freeze_amendments.json (plan 7.4 step 6a: the report lists them)."""
        p = self.out / "freeze_amendments.json"
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else []

    def _tables(self):
        """The tables step (plan Task 6 step 9, review C3): injection_main, injection_delta and capped of this run's
        records, each row marked whether its method was trained on rings; in stage "first" the stored tables of
        `spec["stored_tables"]` are joined, labelled "not trained on rings"; the real-case rows and intervals."""
        from citecurv.eval.ablation import _injection_tables, write_tables

        flat = []
        for r in self.records:
            flat += r["records"] if isinstance(r.get("records"), list) else [r]
        reports = [r for r in flat if r.get("kind") == "report"]
        t = _injection_tables(flat, [r for r in flat if r.get("kind") != "report"], reports)

        def training(m):
            row = str(m)[:-len("_seen")] if str(m).endswith("_seen") else str(m)
            if row not in decide.ROWS:
                return NOT_TRAINED_ON_RINGS
            return TRAINED_ON_RINGS if "ring" in decide.ROWS[row][1] else LEARNER_REAL_ONLY

        tbls = {}
        stored = Path(self.spec["stored_tables"]) if self.stage == "first" and self.spec.get("stored_tables") else None
        for name in ("injection_main", "capped"):
            df = t[name]
            if not df.empty:
                df = df.assign(training=[training(m) for m in df["method"]], source="this run")
            if stored is not None and (stored / f"{name}.csv").exists():
                old = pd.read_csv(stored / f"{name}.csv")
                old = old[~old["method"].astype(str).str.startswith("learner_")]
                df = pd.concat([df, old.assign(training=NOT_TRAINED_ON_RINGS, source=STORED_SOURCE)],
                               ignore_index=True)
            if not df.empty:
                tbls[name] = df
        d = t["injection_delta"]
        if not d.empty:
            tbls["injection_delta"] = d.assign(**{"right side": [training(str(c).split(" - ", 1)[1])
                                                                 for c in d["comparison"]]})
        if getattr(self, "real_rows", None):
            rr = pd.DataFrame(self.real_rows)
            tbls["real_rows"] = rr.assign(training=[training(m) for m in rr["method"]])
        ivs = [iv for r in self.records if isinstance(r.get("intervals"), list) for iv in r["intervals"]]
        if ivs:
            tbls["real_intervals"] = pd.DataFrame(
                [{k: v for k, v in iv.items() if not isinstance(v, (dict, list))} for iv in ivs])
        write_tables(tbls, self.root / TABLES_DIR, title=f"Combined learner, stage {self.stage}",
                     banner=SECOND_TEST_LABEL if self.stage == "T" else None)

    def _write_summary(self, summary):
        p = self.root / "records" / "summary.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(summary, indent=1, default=_json_default), encoding="utf-8")
        self.summary = summary

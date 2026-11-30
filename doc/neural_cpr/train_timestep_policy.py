#!/usr/bin/env python3
"""Train the neural time-step policy (NeuralTimeStepPolicy).

After a converged timestep flow proposes the next step size (time-step
controller, at most --solver-max-growth times the step just taken).  The policy
estimates, for candidate sizes up to that proposal, the probability that the
next attempt will be chopped, and takes the largest candidate below a
threshold.  It only ever shortens the proposal.

Inputs ("slots"), all known after a converged step; flow computes the same
values in NeuralTimeStepPolicy::StepInputs / slots():
    0 dt_change    log10(candidate step / step just taken)
    1 prev_iters   Newton iterations of the step just taken / 20
    2 prev_lin     linear iterations per Newton iteration of that step / 20
    3 cnv0         log10 of the largest CNV / strict tolerance over the
                   reservoir equations at Newton iteration 0 of that step
    4 cnv_last     the same at its last (converged) Newton iteration
    5 mb0          log10 of the largest mass balance / strict tolerance at
                   Newton iteration 0 of that step
    6 mb_last      the same at its last Newton iteration
    7 contraction  (cnv_last - cnv0) / Newton iterations: mean log10 CNV
                   contraction per Newton iteration of that step
The ratios are the ones flow hands the linear solver before each solve
(setNewtonConvergence in NonlinearSystemBlackOilReservoir::solveJacobianSystem):
value / strict tolerance, ToleranceCnv and ToleranceMb, or ToleranceCnvEnergy
and ToleranceEnergyBalance for the energy equation; offline they come from the
DBG convergence table of the converged attempt (columns MB(.) and CNV(.), (E) =
energy) and the tolerances in the run's PRT.  Each ratio is clamped to
[1e-4, 1e6] before the log10.  These values are global sums/maxima: identical
at any MPI rank count.

The convergence ratios depend on the Newton settings: with
--newton-min-iterations=1 (flow's default on the master build) a step can
converge after one Newton iteration with CNV still up to ToleranceCnvRelaxed,
which is what cnv_last picks up; with 2 (the 2026-11-12 release-build SPE11A
sweeps) no step converges that way.  Train on runs with the Newton settings
flow will run with (--newton-min-iterations drops the others; the script
prints the values found).  Runs with --enable-tuning and a TUNING keyword that
changes the tolerances are not supported (the PRT holds the start values).

--features picks slots by name, in that order.  Flow chooses the layout by the
model's input count: 3 = dt_change,prev_iters,prev_lin (the 2026-11-24 model,
the default here), 5 = dt_change,prev_iters,prev_lin,cnv0,cnv_last (chosen
2026-11-27 on SPE11C held out and black-oil decks, see
tmp/timestep_cnv_20261127); any other layout needs
OPM_TIMESTEP_FEATURES=<slot indices> in flow (the script prints the string).
--dedupe drops repeated runs (flow is deterministic, so r1/r2 repeats and
identical configurations give identical DBGs).  --ensemble K trains K seeds
(seed, seed+1, ...) and writes their mean logit as one MLP with K x hidden
units (exact; flow reads it like any other model).  File lists can be given as
@listfile (one path per line).

dt_change is the size of the attempt that actually followed, i.e. after the
substep timer applied the maximum time step and the report step's remaining
time.  Flow evaluates a 5-input model at that size for every candidate
(OPM_TIMESTEP_EVAL=attempt, its default for models with other than 3 inputs)
and leaves the proposal alone after the last substep of a report step, where
that size is decided later; 3-input models are evaluated at the candidate
itself, as on 2026-11-24 (OPM_TIMESTEP_EVAL=proposal).

Label: the attempt that follows a converged attempt was chopped.  Data: the
attempts of flow .DBG logs (one "Starting time step" block each).  The step
after a chop is not used: flow always cuts by the restart factor there, so the
logs say nothing about other cuts.  Use only runs without the time-step or
abort policy: both change which steps are tried and which get chopped.

The model is a small MLP (inputs -> hidden -> 1, ReLU) predicting the logit of
the chop probability, with the input standardisation folded into the first
layer, written in the binary format read by Opm::ML::NNModel.

Run flow with
    OPM_TIMESTEP_MODEL=timestep.model OPM_TIMESTEP_THRESHOLD=0.2 flow ...
"""
import argparse
import hashlib
import math
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from abort_feasibility import TinyMLP  # noqa: E402
from train_abort_policy import export  # noqa: E402

class Ensemble:
    """Mean logit of several TinyMLPs, as one MLP: the hidden layers side by
    side (input standardisation folded in) and the output weights divided by
    their number.  Exact; export() writes it like a TinyMLP."""
    def __init__(self, models):
        P0 = np.hstack([m.P[0] / m.sd[:, None] for m in models])
        b0 = np.hstack([m.P[1] - (m.mu / m.sd) @ m.P[0] for m in models])
        w = np.hstack([m.P[2] for m in models]) / len(models)
        b = np.array([np.mean([m.P[3][0] for m in models])])
        self.P = [P0, b0, w, b]
        self.mu, self.sd = np.zeros(P0.shape[0]), np.ones(P0.shape[0])

    def prob(self, X):
        h = np.maximum(X @ self.P[0] + self.P[1], 0)
        return 1 / (1 + np.exp(-(h @ self.P[2] + self.P[3][0])))


SLOTS = ["dt_change", "prev_iters", "prev_lin", "cnv0", "cnv_last", "mb0", "mb_last", "contraction"]
FEATURES = SLOTS[:3]                      # the 3-input layout (old default)
# Layout flow uses for a model of a given input count (NeuralTimeStepPolicy).
DEFAULT_LAYOUTS = {3: [0, 1, 2], 5: [0, 1, 2, 3, 4]}
RATIO_MIN, RATIO_MAX = 1e-4, 1e6          # clamp of the convergence ratios (flow: same)

START = re.compile(r"Starting time step \d+, stepsize ([0-9.eE+-]+) days")
DONE = re.compile(r"Newton its=\s*(\d+), linearizations=\s*\d+ \([^)]*\), linear its=\s*(\d+)")
TOL = re.compile(r'^(ToleranceCnv|ToleranceMb|ToleranceCnvEnergy|ToleranceEnergyBalance)="([^"]+)"')
TOLERANCES = ("ToleranceCnv", "ToleranceMb", "ToleranceCnvEnergy", "ToleranceEnergyBalance")


def attempts(path):
    """Attempts of one run, in order: dict(dt, ok, newton, linear, cols, rows);
    newton and linear only for converged attempts.  cols: the MB(.)/CNV(.)
    column names of the convergence table, rows: its rows as (Newton
    iteration, values).  Attempts that neither converged nor were chopped are
    dropped."""
    out, cur, cols = [], None, None
    for line in open(path, errors="replace"):
        m = START.search(line)
        if m:
            cur = {"dt": float(m[1]), "ok": None, "cols": cols, "rows": []}
            out.append(cur)
            continue
        if line.startswith("Iter"):
            cols = [c for c in line.split()[1:] if c.startswith(("MB(", "CNV("))]
            if cur is not None and cur["ok"] is None:
                cur["cols"] = cols
            continue
        if cur is None or cur["ok"] is not None:
            continue
        if line[:1] == " " and cols:
            tok = line.split()
            if len(tok) >= len(cols) + 3 and tok[0].isdigit() and tok[-1].isalpha() and tok[-2].isalpha():
                try:
                    cur["rows"].append((int(tok[0]), [float(t) for t in tok[1:1 + len(cols)]]))
                    continue
                except ValueError:
                    pass
        m = DONE.search(line)
        if m:
            cur.update(ok=True, newton=int(m[1]), linear=int(m[2]))
        elif "Timestep chopped" in line:
            cur["ok"] = False
    return [a for a in out if a["ok"] is not None]


def tolerances(dbg):
    """Strict tolerances of a run: from its PRT (same stem), else from the
    parameter list at the top of the DBG."""
    for p in (Path(dbg).with_suffix(".PRT"), Path(dbg)):
        if not p.exists():
            continue
        tol = {}
        with open(p, errors="replace") as fh:
            for line in fh:
                m = TOL.match(line)
                if m:
                    tol[m[1]] = float(m[2])
                    if len(tol) == len(TOLERANCES):
                        return tol
    raise ValueError(f"{dbg}: strict tolerances {TOLERANCES} not found in the PRT or DBG")


def newton_min_iterations(dbg):
    """NewtonMinIterations of a run (PRT parameter list), or None."""
    p = Path(dbg).with_suffix(".PRT")
    if p.exists():
        with open(p, errors="replace") as fh:
            for line in fh:
                if line.startswith('NewtonMinIterations="'):
                    return int(line.split('"')[1])
    return None


def ratios(cols, vals, tol):
    """Largest CNV and mass-balance value over the equations, each / strict tolerance."""
    cnv = mb = 0.0
    for c, v in zip(cols, vals):
        energy = c.endswith("(E)")
        if c.startswith("CNV("):
            cnv = max(cnv, v / tol["ToleranceCnvEnergy" if energy else "ToleranceCnv"])
        else:
            mb = max(mb, v / tol["ToleranceEnergyBalance" if energy else "ToleranceMb"])
    return cnv, mb


def log_ratio(r):
    return math.log10(min(max(r, RATIO_MIN), RATIO_MAX))


def step_slots(a, tol):
    """Slots 1.. of a converged attempt (slot 0 depends on the candidate)."""
    newton, linear = a["newton"], a["linear"]
    if a["rows"] and a["cols"]:
        cnv0, mb0 = ratios(a["cols"], a["rows"][0][1], tol)
        cnvl, mbl = ratios(a["cols"], a["rows"][-1][1], tol)
        c0, cl = log_ratio(cnv0), log_ratio(cnvl)
        conv = [c0, cl, log_ratio(mb0), log_ratio(mbl), (cl - c0) / max(newton, 1)]
    else:
        conv = [float("nan")] * 5
    return [newton / 20.0, linear / max(newton, 1) / 20.0] + conv


def features(dt_change, newton, linear):
    """The 3-input layout (kept for scripts written against the old version)."""
    return [dt_change, newton / 20.0, linear / max(newton, 1) / 20.0]


def signature(att):
    """Identifies runs that are repeats of each other (flow is deterministic)."""
    h = hashlib.sha1()
    for a in att:
        h.update(f"{a['dt']:.6g}{a['ok']}{a.get('newton')}{a.get('linear')};".encode())
    return h.hexdigest()


def dataset(paths, slots=(0, 1, 2), dedupe=False, info=None, used=None):
    """X (columns = slots), y.  dedupe drops runs whose attempt sequence repeats
    an earlier run's.  info, if a list, receives one dict per row (run, dt
    ratio, label, the run's attempt index); used, if a list, the runs used."""
    X, y, seen = [], [], set()
    need_tol = any(s >= 3 for s in slots)
    for p in paths:
        att = attempts(p)
        if dedupe:
            sig = signature(att)
            if sig in seen:
                continue
            seen.add(sig)
        n_before = len(y)
        tol = tolerances(p) if need_tol else None
        for k, (prev, a) in enumerate(zip(att, att[1:])):
            if not (prev["ok"] and prev["newton"] > 0):
                continue
            if need_tol:
                vals = [math.log10(a["dt"] / prev["dt"])] + step_slots(prev, tol)
            else:
                vals = features(math.log10(a["dt"] / prev["dt"]), prev["newton"], prev["linear"])
            row = [vals[s] for s in slots]
            if any(math.isnan(v) for v in row):
                continue
            X.append(row)
            y.append(float(not a["ok"]))
            if info is not None:
                info.append({"run": str(p), "k": k, "ratio": a["dt"] / prev["dt"], "chopped": not a["ok"]})
        if used is not None and len(y) > n_before:
            used.append(str(p))
    return np.array(X, float).reshape(-1, len(slots)), np.array(y, float)


def auc(p, y):
    order = np.argsort(p, kind="mergesort")
    ranks = np.empty(len(p))
    ranks[order] = np.arange(1, len(p) + 1)
    # average ranks over ties
    sp = p[order]
    i = 0
    while i < len(sp):
        j = i
        while j + 1 < len(sp) and sp[j + 1] == sp[i]:
            j += 1
        if j > i:
            ranks[order[i:j + 1]] = (i + j + 2) / 2.0
        i = j + 1
    n1 = y.sum()
    n0 = len(y) - n1
    return (ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0) if n1 and n0 else float("nan")


def parse_slots(spec):
    names = [s.strip() for s in spec.split(",") if s.strip()]
    bad = [n for n in names if n not in SLOTS]
    if bad:
        raise SystemExit(f"unknown feature(s) {bad}; choose from {SLOTS}")
    if names[:1] != ["dt_change"]:
        raise SystemExit("the first feature must be dt_change (flow varies it over the candidates)")
    return [SLOTS.index(n) for n in names]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                 fromfile_prefix_chars="@")
    ap.add_argument("--train", nargs="+", required=True, help="DBG files to train on")
    ap.add_argument("--test", nargs="*", default=[], help="DBG files to evaluate on")
    ap.add_argument("--out", required=True)
    ap.add_argument("--hidden", type=int, default=16)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--features", default=",".join(FEATURES),
                    help=f"comma-separated inputs from {SLOTS}, first dt_change "
                         f"(default: the 3-input layout)")
    ap.add_argument("--dedupe", action="store_true",
                    help="drop runs whose attempt sequence repeats an earlier run's (training and test)")
    ap.add_argument("--thresholds", type=float, nargs="+", default=[0.1, 0.2, 0.3])
    ap.add_argument("--ensemble", type=int, default=1,
                    help="train this many seeds (seed, seed+1, ...) and write their mean logit as one MLP")
    ap.add_argument("--newton-min-iterations", type=int, default=None,
                    help="use only training runs whose PRT has this NewtonMinIterations")
    args = ap.parse_args()

    slots = parse_slots(args.features)
    train = args.train
    nmin = {}
    for p in train:
        nmin.setdefault(newton_min_iterations(p), []).append(p)
    print("NewtonMinIterations of the training runs (files): "
          + ", ".join(f"{k}: {len(v)}" for k, v in sorted(nmin.items(), key=lambda kv: str(kv[0]))))
    if args.newton_min_iterations is not None:
        train = [p for p in train if newton_min_iterations(p) == args.newton_min_iterations]
        print(f"--newton-min-iterations {args.newton_min_iterations}: {len(train)} of {len(args.train)} files kept")
    used = []
    X, y = dataset(train, slots, args.dedupe, used=used)
    print(f"inputs: {','.join(SLOTS[s] for s in slots)}")
    print(f"{len(y)} attempts after a converged step in {len(used)} runs"
          + (f" ({len(train) - len(used)} of {len(train)} files are repeats or have no usable attempt)"
             if len(used) < len(train) else "")
          + f", {y.mean():.1%} chopped")
    if args.ensemble > 1:
        model = Ensemble([TinyMLP().fit(X, y, hidden=args.hidden, epochs=args.epochs, seed=args.seed + k)
                          for k in range(args.ensemble)])
        print(f"ensemble of {args.ensemble} seeds ({args.seed}..{args.seed + args.ensemble - 1}), "
              f"{args.ensemble * args.hidden} hidden units")
    else:
        model = TinyMLP().fit(X, y, hidden=args.hidden, epochs=args.epochs, seed=args.seed)
    print(f"train AUC {auc(model.prob(X), y):.3f}")
    seen = set()
    for p in args.test:
        if args.dedupe:
            sig = signature(attempts(p))
            if sig in seen:
                print(f"test {p}: repeat of an earlier test run, skipped")
                continue
            seen.add(sig)
        Xt, yt = dataset([p], slots)
        pt = model.prob(Xt)
        line = f"test {p}: {len(yt)} attempts, {int(yt.sum())} chopped, AUC {auc(pt, yt):.3f}"
        for thr in args.thresholds:
            flag = pt > thr
            line += f" | p>{thr}: {flag[yt == 1].mean():.0%} of chops, {flag[yt == 0].mean():.1%} of good"
        print(line)
    print("P(chop) after a converged step with the median inputs:")
    med = np.median(X, axis=0)
    for f in (0.5, 0.75, 1.0, 1.25, 1.5, 2.0):
        x = med.copy()
        x[0] = math.log10(f)
        print(f"  step x {f:4}: {model.prob(x[None])[0]:.3f}")
    export(model, args.out)
    layout = ",".join(str(s) for s in slots)
    if DEFAULT_LAYOUTS.get(len(slots)) == slots:
        print(f"wrote {args.out} ({len(slots)} inputs: flow's default layout for that count)")
    else:
        print(f"wrote {args.out}; run flow with OPM_TIMESTEP_FEATURES={layout}")


if __name__ == "__main__":
    main()

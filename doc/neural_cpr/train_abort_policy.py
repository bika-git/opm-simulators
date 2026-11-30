#!/usr/bin/env python3
"""Train and export the neural early-abort policy (NeuralAbortPolicy).

Training data: flow .DBG logs (timestep attempts and whether they were
chopped) of sweep runs, joined with their sweep CSVs (OPM_CPR_SWEEP_LOG) for
the features the linear solver itself can see — see abort_feasibility.py
(--features solver) and ISTLSolver::abortFeatures(), which must stay in step.

The network is a small MLP (14 -> hidden -> 1, ReLU) predicting the logit of
"this attempt will be chopped".  Input standardisation is folded into the first
layer, so flow feeds raw features.  The model is written in the binary format
read by Opm::ML::NNModel.

Continual learning
------------------
When training on new decks incrementally, use --anchor to load the previous
model's anchor weights and Fisher diagonal, and --replay-buffer to mix in
exemplars from old training data.  The EWC penalty prevents catastrophic
forgetting; the replay buffer keeps the old decision boundary alive.

Run flow with
    OPM_CPR_ABORT_MODEL=abort.model OPM_CPR_ABORT_THRESHOLD=0.95 flow ...

Residual source and input layout
--------------------------------
By default the five residual features come from the right-hand-side 2-norm
(CSV column nl_residual_norm), which sums overlap rows and so depends on the
number of ranks.  --residual cnv computes the same five features from flow's
CNV ratio instead (largest CNV over its strict tolerance; CSV column
cnv_ratio, see add_convergence_columns.py for old CSVs), which is global.
--layout i,j,... trains on a subset of the 14 features (indices into FEATURES,
in model input order), e.g. 0,1,2,3,4,5,6,7,8,10,11,12,13 without the absolute
residual level.  Every model gets a text file <out>.meta next to it, which flow
reads at load time:
    residual l2|cnv
    layout i0 i1 ...
A model without .meta is read as "residual l2" with all 14 features in order,
as before.  The anchor and replay files of continual learning (--save-anchor,
--save-replay) record the residual source and layout too (keys abort_residual,
abort_layout; the continual.py loaders ignore them), and --anchor /
--replay-buffer refuse a file made for other inputs.  A file without the keys
was written before they existed and holds the default inputs (l2, all 14).
"""
import argparse
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from abort_feasibility import (CPR_FEATURES, RES_COLUMNS, RES_FEATURES,  # noqa: E402
                               SOLVER_KNOWN, TinyMLP, dataset, evaluate,
                               flow_may_abort)
from train_cpr_policy import export_binary_fallback  # noqa: E402
from continual import (compute_fisher_diagonal, ewc_penalty_grads,  # noqa: E402
                       save_anchor, load_anchor, merge_fisher,
                       save_replay_buffer, load_replay_buffer,
                       select_exemplars)

FEATURES = SOLVER_KNOWN + CPR_FEATURES + RES_FEATURES   # order used by flow


def fit_continual(X, y, hidden=16, epochs=60, lr=3e-3, batch=256, seed=0,
                  ewc_anchor=None, ewc_fisher=None, ewc_lambda=1.0):
    """TinyMLP training with EWC support.

    Reproduces TinyMLP.fit() but adds the EWC gradient penalty when an
    anchor and Fisher diagonal are provided.
    """
    rng = np.random.default_rng(seed)
    mu, sd = X.mean(0), X.std(0) + 1e-9
    Z = (X - mu) / sd
    d = Z.shape[1]
    P = [rng.standard_normal((d, hidden)) * math.sqrt(2 / d), np.zeros(hidden),
         rng.standard_normal(hidden) * math.sqrt(1 / hidden), np.zeros(1)]
    m = [np.zeros_like(p) for p in P]
    v = [np.zeros_like(p) for p in P]
    t = 0
    pnames = ["W0", "b0", "W1", "b1"]  # match continual.py key convention
    for _ in range(epochs):
        perm = rng.permutation(len(y))
        for s in range(0, len(y), batch):
            b = perm[s:s + batch]
            h = np.maximum(Z[b] @ P[0] + P[1], 0)
            p = 1 / (1 + np.exp(-(h @ P[2] + P[3][0])))
            g = (p - y[b]) / len(b)
            dh = np.outer(g, P[2]) * (h > 0)
            grads = [Z[b].T @ dh, dh.sum(0), h.T @ g, np.array([g.sum()])]
            # EWC penalty
            if ewc_anchor is not None and ewc_lambda > 0:
                params_d = {pnames[k]: P[k] for k in range(4)}
                ewc_g = ewc_penalty_grads(params_d, ewc_anchor, ewc_fisher,
                                          ewc_lambda)
                for k in range(4):
                    grads[k] = grads[k] + ewc_g[pnames[k]]
            t += 1
            for k in range(4):
                m[k] = 0.9 * m[k] + 0.1 * grads[k]
                v[k] = 0.999 * v[k] + 0.001 * grads[k] ** 2
                P[k] -= lr * (m[k] / (1 - 0.9 ** t)) / (np.sqrt(v[k] / (1 - 0.999 ** t)) + 1e-8)
    model = TinyMLP()
    model.mu, model.sd, model.P = mu, sd, P
    return model


def export(model, path):
    """Fold (x - mu) / sd into the first layer and write the binary model."""
    P0 = model.P[0] / model.sd[:, None]           # (features, hidden)
    b0 = model.P[1] - (model.mu / model.sd) @ model.P[0]
    net = SimpleNamespace(activation="relu",
                          weights=[P0.T.astype(np.float32), model.P[2][None, :].astype(np.float32)],
                          biases=[b0.astype(np.float32), model.P[3].astype(np.float32)])
    export_binary_fallback(net, path)


def parse_layout(text):
    """--layout i,j,...: indices into FEATURES, in model input order."""
    if not text:
        return list(range(len(FEATURES)))
    layout = [int(t) for t in text.split(",") if t.strip()]
    if not layout or any(i < 0 or i >= len(FEATURES) for i in layout) or len(set(layout)) != len(layout):
        sys.exit(f"--layout {text}: need distinct indices in 0..{len(FEATURES) - 1}")
    return layout


def write_meta(model_path, residual, layout):
    """<model>.meta, read by NeuralAbortPolicy at load time: the residual source
    and the input layout.  Written for every model, so that a stale file from an
    earlier model of the same name cannot be picked up."""
    with open(str(model_path) + ".meta", "w") as fh:
        fh.write("# neural abort policy metadata (train_abort_policy.py)\n")
        fh.write("# inputs: " + " ".join(FEATURES[i] for i in layout) + "\n")
        fh.write(f"residual {residual}\n")
        fh.write("layout " + " ".join(str(i) for i in layout) + "\n")


def tag_npz(path, residual, layout):
    """Record the residual source and input layout in an anchor or replay file
    written by continual.py (np.savez appends .npz to a name without it), so
    that it cannot later be mixed into a model with other inputs."""
    real = str(path) if str(path).endswith(".npz") else str(path) + ".npz"
    with np.load(real, allow_pickle=True) as d:
        data = {k: d[k] for k in d.files}
    data["abort_residual"] = np.array(residual)
    data["abort_layout"] = np.array(layout, dtype=np.int64)
    np.savez(real, **data)


def check_npz(path, residual, layout, what):
    """Exit unless the anchor or replay file at path was made for the same
    residual source and layout.  A file without the keys of tag_npz() predates
    them and holds the only inputs there were then: l2, all 14 features."""
    with np.load(path, allow_pickle=True) as d:
        known = "abort_residual" in d.files and "abort_layout" in d.files
        res = str(d["abort_residual"]) if known else "l2"
        lay = [int(i) for i in d["abort_layout"]] if known else list(range(len(FEATURES)))
    if res != residual or lay != list(layout):
        sys.exit(f"{what} {path}: made for residual {res}, layout {' '.join(map(str, lay))}"
                 + ("" if known else " (no record in the file: written before records existed)")
                 + f", but this model has residual {residual}, layout "
                 + " ".join(map(str, layout)) + "; use one made with the same --residual and --layout")
    print(f"  {what} {path}: residual {res}, layout {' '.join(map(str, lay))}"
          + ("" if known else " (no record in the file: written before records existed)"))


def _model_params(model):
    """Extract named parameters from a TinyMLP for Fisher/anchor use."""
    return {"W0": model.P[0], "b0": model.P[1],
            "W1": model.P[2], "b1": model.P[3]}


def _model_grad_fn(model):
    """Return a per-sample gradient function for Fisher estimation."""
    Z_cache = None

    def grad_fn(x_row, y_val):
        nonlocal Z_cache
        z = (x_row - model.mu) / model.sd
        h = np.maximum(z @ model.P[0] + model.P[1], 0)
        p = 1 / (1 + np.exp(-(h @ model.P[2] + model.P[3][0])))
        g = p - y_val
        dh = (g * model.P[2]) * (h > 0)
        return {"W0": np.outer(z, dh), "b0": dh,
                "W1": h * g,           "b1": np.array([g])}
    return grad_fn


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train", nargs="+", required=True, help="DBG files (sweep runs) to train on")
    ap.add_argument("--test", nargs="*", default=[], help="DBG files to evaluate on")
    ap.add_argument("--out", required=True, help="Output model file")
    ap.add_argument("--hidden", type=int, default=16)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--residual", choices=sorted(RES_COLUMNS), default="l2",
                    help="source of the five residual features: l2 = right-hand-side "
                         "2-norm (default, as before; rank-dependent), cnv = flow's CNV "
                         "ratio (CSV column cnv_ratio)")
    ap.add_argument("--layout", default=None,
                    help="comma-separated indices into the 14 features, in model input "
                         "order (default: all 14)")
    ap.add_argument("--csv-dir", action="append", default=None,
                    help="directory with augmented sweep CSVs (add_convergence_columns.py "
                         "output: <dir>/<sweep name>/<csv name>), searched before the "
                         "CSV next to each run; repeatable")
    ap.add_argument("--flow-guards", action="store_true",
                    help="also print the test accounting with flow's guards (no abort at "
                         "Newton iteration 0 or after three chops in a row)")

    # ── Continual learning ──
    cl = ap.add_argument_group("continual learning")
    cl.add_argument("--anchor", default=None,
                    help="Anchor .npz from previous training (enables EWC)")
    cl.add_argument("--ewc-lambda", type=float, default=1.0,
                    help="EWC penalty strength (default 1.0)")
    cl.add_argument("--replay-buffer", default=None,
                    help="Replay buffer .npz — old samples mixed into training")
    cl.add_argument("--replay-frac", type=float, default=0.5,
                    help="Replay samples as fraction of new data (default 0.5)")
    cl.add_argument("--save-anchor", default=None,
                    help="Save anchor + Fisher to .npz after training")
    cl.add_argument("--save-replay", default=None,
                    help="Save replay buffer to .npz after training")
    cl.add_argument("--replay-budget", type=int, default=500,
                    help="Exemplar budget per source for replay (default 500)")
    cl.add_argument("--fisher-decay", type=float, default=0.9,
                    help="EMA decay for merging Fisher diagonals (default 0.9)")
    args = ap.parse_args()

    layout = parse_layout(args.layout)
    train_runs = dataset(args.train, "solver", args.residual, args.csv_dir)
    X = np.vstack([r["X"] for r in train_runs])
    y = np.concatenate([r["y"] for r in train_runs])
    assert X.shape[1] == len(FEATURES), (X.shape, len(FEATURES))
    X = X[:, layout]
    print(f"train: {len(train_runs)} runs, {len(y)} decision points, "
          f"{100 * y.mean():.1f}% in attempts that get chopped")
    print(f"  residual features from {RES_COLUMNS[args.residual]} ({args.residual}); "
          f"{len(layout)} inputs: {' '.join(FEATURES[i] for i in layout)}")

    # ── Replay: mix old exemplars into training data ──
    if args.replay_buffer:
        check_npz(args.replay_buffer, args.residual, layout, "replay buffer")
        replay_f, replay_l, _ = load_replay_buffer(args.replay_buffer)
        n_replay = min(int(len(y) * args.replay_frac), len(replay_f))
        rng_r = np.random.default_rng(args.seed)
        r_idx = rng_r.choice(len(replay_f), n_replay, replace=False)
        X_replay = np.array([replay_f[i] for i in r_idx], dtype=np.float64)
        y_replay = np.array([replay_l[i] for i in r_idx], dtype=np.float64)
        X = np.vstack([X, X_replay])
        y = np.concatenate([y, y_replay])
        print(f"  Replay: mixed in {n_replay} samples from {args.replay_buffer}")

    # ── EWC anchor ──
    ewc_anchor, ewc_fisher = None, None
    if args.anchor:
        check_npz(args.anchor, args.residual, layout, "anchor")
        ewc_anchor, ewc_fisher, anchor_decks = load_anchor(args.anchor)
        print(f"  EWC anchor: {args.anchor} (λ={args.ewc_lambda}"
              + (f", decks={anchor_decks}" if anchor_decks else "")
              + ")")

    # ── Train ──
    if ewc_anchor is not None:
        model = fit_continual(X, y, hidden=args.hidden, epochs=args.epochs,
                              seed=args.seed, ewc_anchor=ewc_anchor,
                              ewc_fisher=ewc_fisher,
                              ewc_lambda=args.ewc_lambda)
    else:
        model = TinyMLP().fit(X, y, hidden=args.hidden, epochs=args.epochs,
                              seed=args.seed)
    export(model, args.out)
    write_meta(args.out, args.residual, layout)
    print(f"Metadata → {args.out}.meta (residual {args.residual}, layout "
          f"{' '.join(str(i) for i in layout)})")

    # Check that the exported (folded) network reproduces the trained one.
    W0, b0 = model.P[0] / model.sd[:, None], model.P[1] - (model.mu / model.sd) @ model.P[0]
    folded = 1 / (1 + np.exp(-(np.maximum(X[:1000] @ W0 + b0, 0) @ model.P[2] + model.P[3][0])))
    print(f"folded export max |diff| on 1000 points: "
          f"{np.abs(folded - model.prob(X[:1000])).max():.2e}")

    # ── Save anchor + Fisher ──
    if args.save_anchor:
        grad_fn = _model_grad_fn(model)
        feats = [X[i] for i in range(len(X))]
        labs = y.tolist()
        new_fisher = compute_fisher_diagonal(
            _model_params(model), grad_fn, feats, labs, seed=args.seed)
        if ewc_fisher is not None:
            merged = merge_fisher(ewc_fisher, new_fisher, decay=args.fisher_decay)
        else:
            merged = new_fisher
        sources = [str(Path(p).stem) for p in args.train]
        save_anchor(_model_params(model), merged, args.save_anchor,
                    decks=sources)
        tag_npz(args.save_anchor, args.residual, layout)
        print(f"  Anchor + Fisher → {args.save_anchor} (residual {args.residual}, layout "
              f"{' '.join(str(i) for i in layout)})")

    # ── Save replay buffer ──
    if args.save_replay:
        feats = [X[i].astype(np.float32) for i in range(len(X))]
        labs = y.tolist()
        # No deck stratification for abort (stratify uniformly)
        sel_f, sel_l, _ = select_exemplars(
            feats, labs, budget_per_deck=args.replay_budget, seed=args.seed)
        save_replay_buffer(sel_f, sel_l, args.save_replay)
        tag_npz(args.save_replay, args.residual, layout)
        print(f"  Replay buffer → {args.save_replay} ({len(sel_f)} exemplars; residual "
              f"{args.residual}, layout {' '.join(str(i) for i in layout)})")

    for run in dataset(args.test, "solver", args.residual, args.csv_dir) if args.test else []:
        total = sum(len(a["mb"]) for a in run["att"])
        if len(run["y"]) == 0:
            print(f"\n=== {run['path']}: no decision points")
            continue
        p = model.prob(run["X"][:, layout])
        print(f"\n=== {run['path']}")
        guards = [("", np.ones(len(p), bool))]
        if args.flow_guards:
            guards.append((" [flow guards]", flow_may_abort(run)))
        for th in (0.9, 0.95, 0.98):
            for tag, allowed in guards:
                s, c15, tp, fp = evaluate(run, (p > th) & allowed, 1.5)
                _, c3, _, _ = evaluate(run, (p > th) & allowed, 3.0)
                print(f"  threshold {th}{tag}: aborts {tp} doomed, {fp} good; net saving "
                      f"{100 * (s - c15) / total:+.1f}% (redo x1.5), "
                      f"{100 * (s - c3) / total:+.1f}% (redo x3) of linearisations")


if __name__ == "__main__":
    main()

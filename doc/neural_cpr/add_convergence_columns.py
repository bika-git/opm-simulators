#!/usr/bin/env python3
"""Add the Newton convergence columns of the current sweep log to sweep CSVs
written by builds that did not log them.

Flow's DBG file prints the convergence table at every Newton iteration (one
row per iteration, CNV and mass balance per equation), and a sweep CSV has one
row per linear solve, i.e. per Newton iteration that solves.  Within each
timestep attempt the two line up row by row; the script checks that (Newton
iteration index and step size of every row) and refuses a run that does not
line up.  It adds, as flow computes them (ISTLSolver::extractFeatures):

  cnv_ratio        max over equations of CNV / strict tolerance
  mb_ratio         max over equations of mass balance / strict tolerance
  cnv0_ratio       cnv_ratio at Newton iteration 0 of the attempt
  cnv_contraction  cnv_ratio / cnv_ratio of the previous solve (1 at iteration 0)
  num_cells_owned  active cells (PRT "Total number of active cells")

Strict tolerances from the run's PRT: ToleranceCnv and ToleranceMb, and for
the energy equation (E) ToleranceCnvEnergy and ToleranceEnergyBalance.
nl_residual_norm_owned cannot be recovered and is left out.

  add_convergence_columns.py --out DIR SWEEP_DIR/DECK_pdX_ctY.csv ...

expects the run of each CSV in SWEEP_DIR/DECK/pdX_ctY/DECK.{DBG,PRT} (the
layout of the AMG sweep driver) and writes DIR/<name of SWEEP_DIR>/<csv name>.
"""
import argparse
import csv
import os
import re
import sys

START = re.compile(r"Starting time step \d+, stepsize ([0-9.eE+-]+) days")
TOL = re.compile(r'^(ToleranceCnv|ToleranceMb|ToleranceCnvEnergy|ToleranceEnergyBalance)="([^"]+)"')
CELLS = re.compile(r"Total number of active cells: (\d+)")
TAG = re.compile(r"^(.*)_(pd[0-9.]+_ct\d+)\.csv$")
NEW = ["cnv_ratio", "mb_ratio", "cnv0_ratio", "cnv_contraction", "num_cells_owned"]


def attempts(dbg):
    """Timestep attempts in order: dict(dt, rows=[(iteration, columns, values)])."""
    out, cur, cols = [], None, None
    for line in open(dbg, errors="replace"):
        if line.startswith("Iter"):
            cols = [c for c in line.split()[1:] if c.startswith(("MB(", "CNV("))]
            continue
        m = START.search(line)
        if m:
            cur = {"dt": float(m[1]), "rows": []}
            out.append(cur)
            continue
        if cur is None or not cols or line[:1] != " ":
            continue
        tok = line.split()
        if len(tok) == len(cols) + 3 and tok[0].isdigit() and tok[-1].isalpha() and tok[-2].isalpha():
            try:
                vals = [float(t) for t in tok[1:-2]]
            except ValueError:
                continue
            cur["rows"].append((int(tok[0]), cols, vals))
    return out


def prt_info(prt):
    tol, cells = {}, None
    for line in open(prt, errors="replace"):
        m = TOL.match(line)
        if m:
            tol[m[1]] = float(m[2])
        m = CELLS.search(line)
        if m and cells is None:
            cells = int(m[1])
        if len(tol) == 4 and cells is not None:
            break
    missing = {"ToleranceCnv", "ToleranceMb", "ToleranceCnvEnergy", "ToleranceEnergyBalance"} - set(tol)
    if missing or cells is None:
        raise ValueError(f"{prt}: missing {sorted(missing) or 'active cell count'}")
    return tol, cells


def ratios(cols, vals, tol):
    cnv = mb = 0.0
    for c, v in zip(cols, vals):
        energy = c.endswith("(E)")
        if c.startswith("CNV("):
            cnv = max(cnv, v / (tol["ToleranceCnvEnergy"] if energy else tol["ToleranceCnv"]))
        else:
            mb = max(mb, v / (tol["ToleranceEnergyBalance"] if energy else tol["ToleranceMb"]))
    return cnv, mb


def augment(csv_path, dbg, prt):
    """Rows of csv_path with the new columns; raises if the run does not line up."""
    with open(csv_path, newline="") as fh:
        reader = csv.DictReader(fh)
        fields = list(reader.fieldnames)
        rows = list(reader)
    att = attempts(dbg)
    tol, cells = prt_info(prt)
    a = 0
    i = 0
    n = len(rows)
    while i < n:
        if int(float(rows[i]["nl_iteration"])) != 0:
            raise ValueError(f"row {i}: an attempt does not start at Newton iteration 0")
        j = i + 1
        while j < n and int(float(rows[j]["nl_iteration"])) != 0:
            j += 1
        k = j - i
        dt = float(rows[i]["dt_days"])
        # attempts with no solve (converged at once) have no CSV rows; skip them
        while a < len(att) and not (abs(att[a]["dt"] - dt) <= 2e-3 * max(dt, 1e-12) and len(att[a]["rows"]) >= k):
            if att[a]["rows"] and len(att[a]["rows"]) > 1:
                raise ValueError(f"row {i}: DBG attempt {a} (dt {att[a]['dt']}) has solves but no CSV rows")
            a += 1
        if a == len(att):
            raise ValueError(f"row {i}: no DBG attempt left for dt {dt}")
        rws = att[a]["rows"]
        if len(rws) not in (k, k + 1):
            raise ValueError(f"row {i}: attempt has {len(rws)} table rows for {k} solves")
        cnv0, _ = ratios(rws[0][1], rws[0][2], tol)
        prev = None
        for q in range(k):
            it, cols, vals = rws[q]
            if it != q or int(float(rows[i + q]["nl_iteration"])) != q:
                raise ValueError(f"row {i + q}: Newton iteration {it} in the DBG, "
                                 f"{rows[i + q]['nl_iteration']} in the CSV")
            cnv, mb = ratios(cols, vals, tol)
            contraction = 1.0 if q == 0 else (cnv / prev if prev > 0 else 1.0)
            rows[i + q].update(cnv_ratio=f"{cnv:.6g}", mb_ratio=f"{mb:.6g}", cnv0_ratio=f"{cnv0:.6g}",
                               cnv_contraction=f"{contraction:.6g}", num_cells_owned=str(cells))
            prev = cnv
        a += 1
        i = j
    rest = [x for x in att[a:] if len(x["rows"]) > 1]
    if rest:
        raise ValueError(f"{len(rest)} DBG attempts with solves after the last CSV row")
    return fields + [c for c in NEW if c not in fields], rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("csvs", nargs="+")
    args = ap.parse_args()
    bad = 0
    for c in args.csvs:
        sweep = os.path.dirname(os.path.abspath(c))
        m = TAG.match(os.path.basename(c))
        if not m:
            print(f"skip {c}: name is not <deck>_pd<d>_ct<t>.csv")
            continue
        deck, tag = m[1], m[2]
        run = os.path.join(sweep, deck, tag)
        dbg = os.path.join(run, deck.upper() + ".DBG")
        if not os.path.exists(dbg):
            dbg = os.path.join(run, deck + ".DBG")
        prt = dbg[:-4] + ".PRT"
        try:
            fields, rows = augment(c, dbg, prt)
        except (ValueError, OSError) as e:
            print(f"FAILED {c}: {e}")
            bad += 1
            continue
        od = os.path.join(args.out, os.path.basename(sweep))
        os.makedirs(od, exist_ok=True)
        with open(os.path.join(od, os.path.basename(c)), "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=fields)
            w.writeheader()
            w.writerows(rows)
        print(f"ok {os.path.basename(sweep)}/{os.path.basename(c)}: {len(rows)} rows")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()

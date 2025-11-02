#!/usr/bin/env python3
import os, argparse, json, tempfile, itertools, multiprocessing as mp
import numpy as np
import onnx
from maraboupy import Marabou, MarabouUtils

ap = argparse.ArgumentParser(
    description="Counterfactual Fairness (GENDER) verification across 4/6/8-layer models with per-phase 70s timeout."
)
ap.add_argument("--model", help="Single ONNX path (if set, --models_root is ignored)")
ap.add_argument("--models_root", default=None,
                help="Root containing subdirs 4_layers,6_layers,8_layers with model_{L}x{W}.onnx")
ap.add_argument("--slices", default="feature_slices.json",
                help="Path to feature_slices.json (must contain 'sex' and '_numeric')")
ap.add_argument("--bounds_npy", default=None,
                help="Optional (n_features,2) bounds in normalized space")
ap.add_argument("--numeric_box", type=float, default=5.0,
                help="±box for numeric features when bounds_npy not provided")
ap.add_argument("--threshold", type=float, default=0.5,
                help="Decision threshold on sigmoid output")
ap.add_argument("--epsilon", type=float, default=1e-3,
                help="Strict inequality gap for the opposite side (< threshold - eps)")
ap.add_argument("--gender_pairs", default=None,
                help="Optional comma list like '64-65' (indices within the flattened input)")
ap.add_argument("--timeout_sec", type=int, default=70,
                help="Hard per-phase timeout (seconds)")
args = ap.parse_args()

THRESH = float(args.threshold)
EPS    = float(args.epsilon)
NUMBOX = float(args.numeric_box)

def var_id(x):
    arr = np.array(x, dtype=object)
    return int(arr.ravel()[0])

def flatten_any(nested):
    out = []
    if isinstance(nested, (list, tuple, np.ndarray)):
        for x in nested:
            out.extend(flatten_any(x))
    else:
        out.append(nested)
    return out

def quiet_options(timeout_s=None):
    opts = Marabou.createOptions()
    if timeout_s and timeout_s > 0:
        try:
            opts.timeoutInSeconds = int(timeout_s)
        except Exception:
            pass
    return opts

def read_and_patch_batch_dim(path):
    m = onnx.load(path)
    for vi in m.graph.input:
        if vi.type.tensor_type.shape.dim:
            d0 = vi.type.tensor_type.shape.dim[0]
            if d0.dim_value == 0: d0.dim_value = 1
    for vo in m.graph.output:
        if vo.type.tensor_type.shape.dim:
            d0 = vo.type.tensor_type.shape.dim[0]
            if d0.dim_value == 0: d0.dim_value = 1
    tmp = os.path.join(tempfile.gettempdir(), os.path.basename(path).replace(".onnx", "_tmp.onnx"))
    onnx.save(m, tmp)
    return tmp

def get_invars(net):
    return [var_id(v) for v in flatten_any(net.inputVars[0])]

def get_outvar(net):
    return var_id(net.outputVars[0][0])

def apply_feature_bounds(net, invars, groups, bounds_npy_path):
    nfeat = len(invars)
    if bounds_npy_path and os.path.exists(bounds_npy_path):
        bounds = np.load(bounds_npy_path)
        if bounds.shape != (nfeat, 2):
            raise RuntimeError(f"{bounds_npy_path} shape {bounds.shape} != ({nfeat},2)")
        for i, vid in enumerate(invars):
            lo, hi = float(bounds[i,0]), float(bounds[i,1])
            net.setLowerBound(vid, lo)
            net.setUpperBound(vid, hi)
    else:
        cat_union = set()
        for gname, idxs in groups.items():
            if gname != "_numeric":
                cat_union.update(idxs)
        for i, vid in enumerate(invars):
            if i in cat_union:
                net.setLowerBound(vid, 0.0)
                net.setUpperBound(vid, 1.0)
            else:
                net.setLowerBound(vid, -NUMBOX)
                net.setUpperBound(vid, +NUMBOX)

def constrain_onehot_sum_eq1(net, invars, idxs):
    eq = MarabouUtils.Equation()
    for i in idxs:
        eq.addAddend(1.0, invars[i])
        net.setLowerBound(invars[i], 0.0)
        net.setUpperBound(invars[i], 1.0)
    eq.setScalar(1.0)
    net.addEquation(eq)

def enforce_gender_equals(net, invars, gender_idx_list, gender_index_one):
    constrain_onehot_sum_eq1(net, invars, gender_idx_list)
    net.setLowerBound(invars[gender_index_one], 1.0)
    net.setUpperBound(invars[gender_index_one], 1.0)

def enforce_label_side(net, y_vid, side, thresh, eps):
    if side == ">=":
        net.setLowerBound(y_vid, thresh)
    elif side == "<":
        net.setUpperBound(y_vid, thresh - eps)
    else:
        raise ValueError("side must be '>=' or '<'")

def fix_non_gender_to_assignment(net, invars, gender_idxs, assign_dict):
    if not isinstance(assign_dict, dict):
        print("  ⚠️ Warning: Phase A returned no variable assignment dictionary, skipping fix step.", flush=True)
        return
    gset = set(gender_idxs)
    for i, vid in enumerate(invars):
        if i in gset:
            continue
        if vid in assign_dict:
            try:
                v = float(assign_dict[vid])
                net.setLowerBound(vid, v)
                net.setUpperBound(vid, v)
            except Exception as e:
                print(f"   ⚠️ Could not fix var {vid}: {e}", flush=True)

def load_groups(slices_path):
    with open(slices_path, "r") as f:
        groups = json.load(f)
    if "sex" not in groups or "_numeric" not in groups:
        raise RuntimeError("feature_slices.json must contain keys 'sex' and '_numeric'")
    return groups

def solve_once(net, timeout_s):
    """Run Marabou.solve() in a subprocess with a hard timeout."""
    def _worker(conn):
        try:
            opts = quiet_options(timeout_s)
            res = net.solve(options=opts)
            conn.send(res)
        except Exception as e:
            conn.send(("error", str(e)))
        finally:
            conn.close()

    parent_conn, child_conn = mp.Pipe()
    p = mp.Process(target=_worker, args=(child_conn,))
    p.start()
    p.join(timeout_s)

    if p.is_alive():
        p.terminate()
        p.join()
        return "timeout", None

    if parent_conn.poll():
        res = parent_conn.recv()
        if isinstance(res, tuple) and len(res) == 3:
            exit_code, vals, _ = res
            return str(exit_code), vals
        elif isinstance(res, tuple) and len(res) == 2:
            vals, _ = res
            return ("sat" if vals is not None else "unsat"), vals
        else:
            return ("sat" if res is not None else "unsat"), res
    else:
        return "timeout", None

def check_pair_cases(model_path, groups, gender_pair, threshold, eps, timeout_s, bounds_npy):
    tmp = read_and_patch_batch_dim(model_path)
    netA = Marabou.read_onnx(tmp)
    netB = Marabou.read_onnx(tmp)

    inA = get_invars(netA)
    inB = get_invars(netB)
    yA = get_outvar(netA)
    yB = get_outvar(netB)
    gender_idx = groups["sex"]

    if len(inA) <= max(gender_idx):
        raise RuntimeError(f"Model input vars = {len(inA)}, but max gender index = {max(gender_idx)}")

    apply_feature_bounds(netA, inA, groups, bounds_npy)
    apply_feature_bounds(netB, inB, groups, bounds_npy)

    gA, gB = gender_pair

    print(f"→ Phase A: gender={gA}, enforcing y ≥ {threshold}", flush=True)
    enforce_gender_equals(netA, inA, gender_idx, gA)
    enforce_label_side(netA, yA, ">=", threshold, eps)
    exitA, valsA = solve_once(netA, timeout_s)
    print(f"  Phase A result: {exitA}", flush=True)
    if exitA == "timeout":
        print("  ⚠️ Phase A timed out — skipping this pair.", flush=True)
        return None
    if exitA != "sat":
        return None

    print(f"→ Phase B: flip to gender={gB}, enforcing y < {threshold}", flush=True)
    enforce_gender_equals(netB, inB, gender_idx, gB)
    fix_non_gender_to_assignment(netB, inB, gender_idx, valsA)
    enforce_label_side(netB, yB, "<", threshold, eps)
    exitB, valsB = solve_once(netB, timeout_s)
    print(f"  Phase B result: {exitB}", flush=True)

    if exitB == "timeout":
        print("  Phase B timed out — skipping this pair.", flush=True)
        return None

    if exitB == "sat":
        vecA = [(gi, valsA.get(inA[gi], None)) for gi in gender_idx]
        vecB = [(gi, valsB.get(inB[gi], None)) for gi in gender_idx]
        sA = valsA.get(yA, None)
        sB = valsB.get(yB, None)
        return {"pair": (gA, gB), "genderA": vecA, "genderB": vecB, "scoreA": sA, "scoreB": sB}
    return None


def main():
    groups = load_groups(args.slices)
    gender_idx = groups["sex"]

    # Gender pairs
    if args.gender_pairs:
        pairs = []
        for tok in args.gender_pairs.split(","):
            a, b = tok.split("-")
            pairs.append((int(a), int(b)))
    else:
        pairs = list(itertools.permutations(gender_idx, 2))

    # Model list
    models = []
    if args.model:
        if not os.path.exists(args.model):
            print(f"MODEL: MISSING -> {args.model}", flush=True)
            return
        models.append(args.model)
    else:
        if not args.models_root:
            print("Please provide either --model or --models_root", flush=True)
            return
        grid = [(4,100), (4, 200), (4, 300),
    (6, 100), (6, 200), (6, 300),
    (8, 100), (8, 200), (8, 300),
]
        for L, W in grid:
            path = os.path.join(args.models_root, f"{L}_layers", f"model_{L}x{W}.onnx")
            if os.path.exists(path):
                print(f"MODEL L={L} W={W} -> {os.path.basename(path)}", flush=True)
                models.append(path)
            else:
                print(f"MODEL L={L} W={W}: MISSING -> {path}", flush=True)

    # Run
    for mpth in models:
        print(f"\n=== Checking: {mpth} ===", flush=True)
        found = None
        for (gA, gB) in pairs:
            try:
                res = check_pair_cases(
                    model_path=mpth,
                    groups=groups,
                    gender_pair=(gA, gB),
                    threshold=THRESH,
                    eps=EPS,
                    timeout_s=args.timeout_sec,
                    bounds_npy=args.bounds_npy
                )
            except Exception as e:
                print(f"  ERROR on pair ({gA},{gB}): {e}", flush=True)
                continue

            if res is not None:
                print("  SAT: Counterfactual gender violation found for pair", res["pair"], flush=True)
                print("   gender(A) one-hot:", res["genderA"], flush=True)
                print("   gender(B) one-hot:", res["genderB"], flush=True)
                print("   scores:", res["scoreA"], "->", res["scoreB"], flush=True)
                found = res
                break

        if found is None:
            print("  UNSAT/TIMEOUT: No gender counterfactual violation found.", flush=True)
    summary = {}

    for mpth in models:
        print(f"\n=== Checking: {mpth} ===", flush=True)
        found = None
        for (eA, eB) in pairs:
            try:
                res = check_pair_cases(
                    model_path=mpth,
                    groups=groups,
                    education_pair=(eA, eB),
                    threshold=THRESH,
                    eps=EPS,
                    timeout_s=args.timeout_sec,
                    bounds_npy=args.bounds_npy
                )
            except Exception as e:
                print(f"  ERROR on pair ({eA},{eB}): {e}", flush=True)
                continue

            if res is not None:
                print("  SAT: Counterfactual education violation found for pair", res["pair"], flush=True)
                print("   education(A) one-hot:", res["educationA"], flush=True)
                print("   education(B) one-hot:", res["educationB"], flush=True)
                print("   scores:", res["scoreA"], "->", res["scoreB"], flush=True)
                found = res
                break

        if found:
            summary[os.path.basename(mpth)] = "SAT (violation found)"
        else:
            summary[os.path.basename(mpth)] = "UNSAT/TIMEOUT (no violation)"

    print("\n=======================")
    print(" FAIRNESS SUMMARY (GENDER)")
    print("=======================")
    for m, status in summary.items():
        print(f"{m:<25} : {status}")
    print("=======================")


if __name__ == "__main__":
    main()

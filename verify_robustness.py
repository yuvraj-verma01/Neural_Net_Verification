#!/usr/bin/env python3
"""
Verify L_infinity robustness around a given mu while keeping categoricals one-hot valid.

Definition (here):
  Robust at mu with radius eps  <=>  There is NO input x within the L_inf ball on numeric
  features (and with ALL categorical groups pinned to the same one-hot as mu) such that
  the model's output crosses the decision threshold.

Implementation:
  1) Determine the model's label at mu (by fixing all inputs to mu and checking feasibility
     of y >= threshold; if SAT => label 1, else 0).
  2) Build a verification net with:
       - Numeric features bounded to [mu_i - eps, mu_i + eps].
       - All categorical groups forced to the same one-hot index as in mu.
       - A "counterexample" constraint: if label(mu)=1, enforce y < threshold - eps_gap;
         if label(mu)=0, enforce y >= threshold.
     UNSAT => robust; SAT => counterexample exists.
"""

import os, argparse, json, tempfile, multiprocessing as mp
from typing import Dict, List, Tuple, Optional

import numpy as np
import onnx
from maraboupy import Marabou, MarabouUtils

# ----------------------------
# CLI
# ----------------------------
ap = argparse.ArgumentParser(
    description="L_inf robustness around μ with categoricals pinned one-hot."
)
ap.add_argument("--model", help="Single ONNX path (if set, --models_root is ignored)")
ap.add_argument("--models_root", default=None,
                help="Root with subdirs 4_layers,6_layers,8_layers and files model_{L}x{W}.onnx")
ap.add_argument("--grid", default="4x200,4x300,6x100,6x200,6x300,8x100,8x200,8x300",
                help="Comma list of LxW (only used when --models_root is provided)")
ap.add_argument("--slices", default="feature_slices.json",
                help="JSON with categorical groups and '_numeric' indices")
ap.add_argument("--mu_npy", default=None,
                help="Path to a single μ vector (n_features,) in normalized space")
ap.add_argument("--mu0_npy", default=None,
                help="Optional μ for class 0 (n_features,)")
ap.add_argument("--mu1_npy", default=None,
                help="Optional μ for class 1 (n_features,)")
ap.add_argument("--eps_mode", choices=["abs","frac"], default="abs",
                help="eps interpretation: abs => absolute radius; frac => per-feature fraction of |mu_i|")
ap.add_argument("--eps", type=float, default=0.05,
                help="If abs: radius; if frac: fraction of |mu_i|, e.g., 0.01 for 1%")
ap.add_argument("--threshold", type=float, default=0.5,
                help="Decision threshold")
ap.add_argument("--eps_gap", type=float, default=1e-3,
                help="Strictness gap when asking for the opposite side (use y < thresh - eps_gap)")
ap.add_argument("--timeout_sec", type=int, default=70,
                help="Hard timeout (seconds) per solve")
args = ap.parse_args()

THRESH   = float(args.threshold)
EPS_GAP  = float(args.eps_gap)
TIMEOUTS = int(args.timeout_sec)

# ----------------------------
# Helpers
# ----------------------------
def var_id(x) -> int:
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

def read_and_patch_batch_dim(path: str) -> str:
    """Patch dynamic batch (0) -> 1 in a temp ONNX copy. Return temp path."""
    m = onnx.load(path)
    for vi in m.graph.input:
        if vi.type.tensor_type.shape.dim:
            d0 = vi.type.tensor_type.shape.dim[0]
            if d0.dim_value == 0:
                d0.dim_value = 1
    for vo in m.graph.output:
        if vo.type.tensor_type.shape.dim:
            d0 = vo.type.tensor_type.shape.dim[0]
            if d0.dim_value == 0:
                d0.dim_value = 1
    tmp = os.path.join(tempfile.gettempdir(), os.path.basename(path).replace(".onnx", "_tmp.onnx"))
    onnx.save(m, tmp)
    return tmp

def get_invars(net) -> List[int]:
    return [var_id(v) for v in flatten_any(net.inputVars[0])]

def get_outvar(net) -> int:
    return var_id(net.outputVars[0][0])

def quiet_options(timeout_s: Optional[int] = None):
    opts = Marabou.createOptions()
    # Only set timeout if the build supports it; ignore otherwise.
    try:
        if timeout_s and timeout_s > 0:
            opts.timeoutInSeconds = int(timeout_s)
    except Exception:
        pass
    return opts

def solve_once_hard_timeout(net, timeout_s: int):
    """
    Run net.solve() in a subprocess with a hard wall time.
    Normalize the variety of Marabou return types.
    """
    def _worker(conn):
        try:
            opts = quiet_options(timeout_s)  # also pass soft timeout if supported
            res = net.solve(options=opts)
            conn.send(("ok", res))
        except Exception as e:
            conn.send(("err", str(e)))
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

    if not parent_conn.poll():
        return "timeout", None

    kind, payload = parent_conn.recv()
    if kind == "err":
        return "error", payload

    res = payload
    # Normalize variants:
    if isinstance(res, tuple) and len(res) == 3:
        exit_code, vals, _ = res
        return str(exit_code), vals
    elif isinstance(res, tuple) and len(res) == 2:
        vals, _ = res
        return ("sat" if vals is not None else "unsat"), vals
    else:
        return ("sat" if res is not None else "unsat"), res

def load_groups(slices_path: str) -> Dict[str, List[int]]:
    with open(slices_path, "r") as f:
        groups = json.load(f)
    if "_numeric" not in groups:
        raise RuntimeError("feature_slices.json must contain key '_numeric'")
    return groups

def eps_per_feature(mu: np.ndarray, eps: float, mode: str) -> np.ndarray:
    if mode == "abs":
        return np.full_like(mu, float(eps))
    # mode == "frac"
    return np.abs(mu) * float(eps)

# ----------------------------
# Constraints builders
# ----------------------------
def set_numeric_linf_bounds(net, invars: List[int], numeric_idx: List[int],
                            mu_vec: np.ndarray, eps_vec: np.ndarray):
    """Tighten bounds for numeric features to [mu_i - eps_i, mu_i + eps_i]."""
    for i in numeric_idx:
        vi = invars[i]
        lo = float(mu_vec[i] - eps_vec[i])
        hi = float(mu_vec[i] + eps_vec[i])
        net.setLowerBound(vi, lo)
        net.setUpperBound(vi, hi)

def enforce_onehot_sum1(net, invars: List[int], idxs: List[int]):
    """Sum of a group equals 1 and each in [0,1]."""
    eq = MarabouUtils.Equation()
    for j in idxs:
        vj = invars[j]
        eq.addAddend(1.0, vj)
        net.setLowerBound(vj, 0.0)
        net.setUpperBound(vj, 1.0)
    eq.setScalar(1.0)
    net.addEquation(eq)

def pin_categorical_to_mu(net, invars: List[int], group_indices: List[int], mu_vec: np.ndarray):
    """Pick argmax over the group in mu, pin it to 1 and others to 0 (and enforce sum==1)."""
    if not group_indices:
        return
    on_idx = max(group_indices, key=lambda j: float(mu_vec[j]))
    enforce_onehot_sum1(net, invars, group_indices)
    for j in group_indices:
        vj = invars[j]
        if j == on_idx:
            net.setLowerBound(vj, 1.0)
            net.setUpperBound(vj, 1.0)
        else:
            net.setLowerBound(vj, 0.0)
            net.setUpperBound(vj, 0.0)

def fix_all_inputs_to_mu(net, invars: List[int], mu_vec: np.ndarray):
    """Hard-fix every input i to mu[i]."""
    for i, vi in enumerate(invars):
        v = float(mu_vec[i])
        net.setLowerBound(vi, v)
        net.setUpperBound(vi, v)

# ----------------------------
# Label at mu
# ----------------------------
def get_label_at_mu(model_path: str, groups: Dict[str, List[int]],
                    mu_vec: np.ndarray, threshold: float, timeout_s: int) -> Tuple[Optional[int], str]:
    """
    Determine label(mu) by checking feasibility of y >= threshold with inputs fixed to mu.
    If SAT => label=1; else try y < threshold - eps_gap; if SAT => label=0; else 'unknown'.
    """
    tmp = read_and_patch_batch_dim(model_path)
    # Try "y >= threshold"
    net1 = Marabou.read_onnx(tmp)
    invars = get_invars(net1)
    y = get_outvar(net1)
    fix_all_inputs_to_mu(net1, invars, mu_vec)
    net1.setLowerBound(y, threshold)
    s1, _ = solve_once_hard_timeout(net1, timeout_s)
    if s1 == "sat":
        return 1, "sat(y>=thr)"
    if s1 == "timeout":
        return None, "timeout(y>=thr)"

    # Try "y < threshold - gap"
    net0 = Marabou.read_onnx(tmp)
    invars0 = get_invars(net0)
    y0 = get_outvar(net0)
    fix_all_inputs_to_mu(net0, invars0, mu_vec)
    net0.setUpperBound(y0, threshold - EPS_GAP)
    s0, _ = solve_once_hard_timeout(net0, timeout_s)
    if s0 == "sat":
        return 0, "sat(y<thr-gap)"
    if s0 == "timeout":
        return None, "timeout(y<thr-gap)"
    return None, "unsat-both"  # neither side could be proved within time

# ----------------------------
# Robustness at mu
# ----------------------------
def check_robust_at_mu(model_path: str, groups: Dict[str, List[int]],
                       mu_vec: np.ndarray, threshold: float, eps_vec: np.ndarray,
                       timeout_s: int) -> Tuple[str, str]:
    """
    Return (status, note):
      status in {"ROBUST","NOT_ROBUST","UNKNOWN"}
    """
    # 1) Get label at mu
    lab, note = get_label_at_mu(model_path, groups, mu_vec, threshold, timeout_s)
    if lab is None:
        return "UNKNOWN", f"label(mu) indeterminate [{note}]"

    # 2) Build counterexample search with L_inf on numeric and categoricals pinned as in mu
    tmp = read_and_patch_batch_dim(model_path)
    net = Marabou.read_onnx(tmp)
    invars = get_invars(net)
    y = get_outvar(net)

    numeric_idx = groups["_numeric"]
    set_numeric_linf_bounds(net, invars, numeric_idx, mu_vec, eps_vec)

    # Pin categoricals to mu's one-hot selection
    for gname, idxs in groups.items():
        if gname == "_numeric":
            continue
        pin_categorical_to_mu(net, invars, idxs, mu_vec)

    # Counterexample objective: flip side of threshold
    if lab == 1:
        net.setUpperBound(y, threshold - EPS_GAP)  # try to drop below
    else:
        net.setLowerBound(y, threshold)            # try to rise above

    s, _ = solve_once_hard_timeout(net, timeout_s)
    if s == "unsat":
        return "ROBUST", f"no flip within L_inf ball (lab={lab})"
    if s == "sat":
        return "NOT_ROBUST", f"counterexample found (lab={lab})"
    return "UNKNOWN", "timeout/error during counterexample search"

# ----------------------------
# μ loading
# ----------------------------
def load_mu_vectors() -> List[Tuple[str, np.ndarray]]:
    """
    Returns list of (tag, mu_vec) to test.
    Priority:
      - If --mu_npy provided: single μ.
      - Else if both --mu0_npy and --mu1_npy provided: two μ’s for class 0 and 1.
      - Else: error.
    """
    out = []
    if args.mu_npy:
        if not os.path.exists(args.mu_npy):
            raise FileNotFoundError(f"--mu_npy not found: {args.mu_npy}")
        mu = np.load(args.mu_npy).astype(float).ravel()
        out.append(("mu", mu))
        return out
    if args.mu0_npy and args.mu1_npy:
        if not os.path.exists(args.mu0_npy):
            raise FileNotFoundError(f"--mu0_npy not found: {args.mu0_npy}")
        if not os.path.exists(args.mu1_npy):
            raise FileNotFoundError(f"--mu1_npy not found: {args.mu1_npy}")
        mu0 = np.load(args.mu0_npy).astype(float).ravel()
        mu1 = np.load(args.mu1_npy).astype(float).ravel()
        out.append(("mu_class0", mu0))
        out.append(("mu_class1", mu1))
        return out
    raise ValueError("Provide either --mu_npy or both --mu0_npy and --mu1_npy")

# ----------------------------
# Model list
# ----------------------------
def build_model_list() -> List[str]:
    if args.model:
        if not os.path.exists(args.model):
            raise FileNotFoundError(f"MODEL MISSING: {args.model}")
        return [args.model]
    if not args.models_root:
        raise ValueError("Provide either --model or --models_root")

    models = []
    toks = [t.strip() for t in args.grid.split(",") if t.strip()]
    for tok in toks:
        if "x" not in tok:
            continue
        Ls, Ws = tok.split("x")
        L, W = int(Ls), int(Ws)
        path = os.path.join(args.models_root, f"{L}_layers", f"model_{L}x{W}.onnx")
        if os.path.exists(path):
            print(f"MODEL L={L} W={W} -> {os.path.basename(path)}", flush=True)
            models.append(path)
        else:
            print(f"MODEL L={L} W={W}: MISSING -> {path}", flush=True)
    return models

# ----------------------------
# Main
# ----------------------------
def main():
    groups = load_groups(args.slices)
    mu_list = load_mu_vectors()
    models = build_model_list()

    summary_rows = []  # (model_name, mu_tag, status, note)

    for mpth in models:
        print(f"\n=== Checking model: {mpth} ===", flush=True)
        for (mu_tag, mu_vec) in mu_list:
            print(f"→ μ = {mu_tag}", flush=True)

            # sanity: feature length match
            # We don't know n_features without reading net; do a quick read:
            tmp = read_and_patch_batch_dim(mpth)
            net_tmp = Marabou.read_onnx(tmp)
            nfeat = len(get_invars(net_tmp))
            if len(mu_vec) != nfeat:
                print(f"  ERROR: mu length {len(mu_vec)} != model inputs {nfeat}", flush=True)
                summary_rows.append((os.path.basename(mpth), mu_tag, "UNKNOWN", "mu length mismatch"))
                continue

            # per-feature eps
            eps_vec = eps_per_feature(mu_vec, args.eps, args.eps_mode)

            status, note = check_robust_at_mu(
                model_path=mpth,
                groups=groups,
                mu_vec=mu_vec,
                threshold=THRESH,
                eps_vec=eps_vec,
                timeout_s=TIMEOUTS
            )
            print(f"  Result: {status}  ({note})", flush=True)
            summary_rows.append((os.path.basename(mpth), mu_tag, status, note))

    # -------- Summary --------
    print("\n========== SUMMARY ==========")
    # Neat, fixed-width print
    colw = (28, 12, 13, 40)
    header = ("Model", "μ tag", "Status", "Note")
    print(f"{header[0]:<{colw[0]}} {header[1]:<{colw[1]}} {header[2]:<{colw[2]}} {header[3]}")
    print("-" * (sum(colw) + 3))
    for row in summary_rows:
        m, t, s, n = row
        print(f"{m:<{colw[0]}} {t:<{colw[1]}} {s:<{colw[2]}} {n}")
    print("=============================\n")

if __name__ == "__main__":
    main()

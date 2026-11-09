"""읽기 전용 진단 E7: 재표본 단위별 ΔW SD (일 단위 = v2_stats 방식 / 7일 블록 / 월 블록). 저장 예측만. 집계만 출력.
결과 요약을 scratchpad의 e7_result.json에 저장 (E8에서 다시 계산하지 않으려고)."""
import sys, os, json
sys.stdout.reconfigure(encoding="utf-8")
SRC = r"C:\Users\Administrator\Desktop\OBIC 경진대회\src"
OUTJ = os.path.join(os.path.dirname(os.path.abspath(__file__)), "e7_result.json")
sys.path.insert(0, SRC)
os.chdir(os.path.dirname(SRC))
import numpy as np, pandas as pd
import pipeline as P
from cv3_fx import dg_params
from cv3_seedsets import N_BOOT, BOOT_SEED
from rejudge_tiers import v2_stats
import cv3_p8 as C8, cv3_p13 as C13, cv3_p14 as C14, cv3_p15 as C15, cv3_p16 as C16, cv3_p17 as C17

M = 1e6
N = 2000
SETS_ = ["S1", "S2"]
FOLDS_ = ["fold2", "fold3"]
sites = pd.read_csv(f"{P.RAW}/sites.csv")
cap = sites.set_index("site_id").capacity_kw
mirror = pd.read_csv(f"{P.PROC}/composition_mirror.csv").set_index("site_id").group
smp = P.load_smp_train()
smp_df = smp.rename("smp").reset_index()
par = dg_params(sites, cap)
log = pd.read_csv(os.path.join(os.path.dirname(SRC), "outputs", "experiment_log.csv"))
LW = pd.to_numeric(log.groupby("experiment").val_W.last(), errors="coerce")

MODELS = {"P8": (C8.bundle_w_p8, "cv3p8:P8"), "P13": (C13.bundle_w_p13, "cv3p13:P13"), "P14": (C14.bundle_w_p14, "cv3p14:P14"),
          "P15": (C15.bundle_w_p15, "cv3p15:P15"), "P16": (C16.bundle_w_p16, "cv3p16:P16"), "P17": (C17.bundle_w_p17, "cv3p17:P17")}
COMPS = [("P13", "P8"), ("P15", "P13"), ("P14", "P13"), ("P16", "P13"), ("P17", "P13")]

# ---- 일 단위 W (원)와 fold W, 로그 대조
D, W = {}, {}
for m, (fn, ln) in MODELS.items():
    for s in SETS_:
        for f in FOLDS_:
            r = fn(s, f, par, mirror, cap, smp, smp_df)
            W[(m, s, f)], D[(m, s, f)] = r[2]["W"], r[3]
            lw = LW.get(f"{ln}:{s}:{f}", np.nan)
            if not abs(W[(m, s, f)] - lw) < 1.0:
                sys.exit(f"[중단] {m} {s} {f} W {W[(m, s, f)]:.1f} ≠ 로그 {lw}")
            if abs(D[(m, s, f)].sum() - W[(m, s, f)]) >= 1.0:
                sys.exit(f"[중단] 일 W 합 ≠ W {m} {s} {f}")
print("[읽기 전용 E7] 저장 예측 24칸(6모델 × S1·S2 × fold2·3) W = 로그와 1원 이내 확인")
for f in FOLDS_:
    idx0 = D[("P13", "S1", f)].index
    assert all(D[k].index.equals(idx0) for k in D if k[2] == f)

# ---- v2_stats 재현 확인 (N_BOOT 그대로, 가드 하한이 내 재현과 같은지)
def v2_replica_lo(c, b, nboot):
    rng = np.random.default_rng(BOOT_SEED)
    lo = {}
    for f in FOLDS_:
        x = np.mean([(D[(c, s, f)] - D[(b, s, f)]).to_numpy() for s in SETS_], axis=0)
        fr = x[rng.integers(0, len(x), size=(nboot, len(x)))].sum(axis=1)
        lo[f] = float(np.percentile(fr, 5)) / M
    return lo

for c, b in COMPS:
    Wv = {(k, s, f): W[(c if k == "cand" else b, s, f)] for k in ("cand", "base") for s in SETS_ for f in FOLDS_}
    Dv = {(k, s, f): D[(c if k == "cand" else b, s, f)] for k in ("cand", "base") for s in SETS_ for f in FOLDS_}
    st = v2_stats(Wv, Dv, folds=FOLDS_)
    rep = v2_replica_lo(c, b, N_BOOT)
    if not all(abs(st["guard_lo"][f] - rep[f]) < 1e-9 for f in FOLDS_):
        sys.exit(f"[중단] v2_stats 재현 실패 {c}-{b}: {st['guard_lo']} vs {rep}")
print(f"v2_stats 재현 확인: 5개 비교 모두 fold 가드 하한이 rejudge_tiers.v2_stats(N_BOOT={N_BOOT})와 같음 → (a)는 같은 방식을 {N}회로")

# ---- 블록 정의와 뽑기 (방식마다 rng(42) 하나, fold2 → fold3 차례, 비교·세트 공통)
def blocks(f, kind):
    days = pd.to_datetime(pd.Index(D[("P13", "S1", f)].index))
    n = len(days)
    if kind == "a":
        return [np.array([i]) for i in range(n)]
    if kind == "b":
        return [np.arange(i, min(i + 7, n)) for i in range(0, n, 7)]
    lab = days.strftime("%Y-%m")
    return [np.where(lab == u)[0] for u in sorted(set(lab))]

BL = {k: {f: blocks(f, k) for f in FOLDS_} for k in "abc"}
PICK = {}
for k in "abc":
    rng = np.random.default_rng(BOOT_SEED)
    PICK[k] = {f: rng.integers(0, len(BL[k][f]), size=(N, len(BL[k][f]))) for f in FOLDS_}

def rep_sum(x, k, f):
    bs = np.array([x[ix].sum() for ix in BL[k][f]])
    return bs[PICK[k][f]].sum(axis=1)

print("블록 수: " + ", ".join(f"{f} (a) {len(BL['a'][f])}일 (b) {len(BL['b'][f])}개(마지막은 {len(BL['b'][f][-1])}일) (c) {len(BL['c'][f])}개월" for f in FOLDS_))
res = {}
rows = []
for c, b in COMPS:
    name = f"{c}−{b}"
    cell = {}
    two = {k: {} for k in "abc"}
    for f in FOLDS_:
        xs = {s: (D[(c, s, f)] - D[(b, s, f)]).to_numpy() for s in SETS_}
        for s in SETS_:
            cell[(s, f)] = {"dW": float(xs[s].sum()) / M, **{k: float(rep_sum(xs[s], k, f).std(ddof=1)) / M for k in "abc"}}
        xm = (xs["S1"] + xs["S2"]) / 2
        for k in "abc":
            two[k][f] = rep_sum(xm, k, f)
    A = float(np.mean([cell[(s, f)]["dW"] for s in SETS_ for f in FOLDS_]))
    sdA = {k: float(((two[k]["fold2"] + two[k]["fold3"]) / 2).std(ddof=1)) / M for k in "abc"}
    sd2 = {k: {f: float(two[k][f].std(ddof=1)) / M for f in FOLDS_} for k in "abc"}
    res[name] = {"cells": {f"{s}:{f}": v for (s, f), v in cell.items()}, "A": A, "sdA": sdA, "sd_two": sd2}
    for (s, f), v in cell.items():
        rows.append({"비교": name, "칸": f"{s}·{f}", "ΔW": f"{v['dW']:+.3f}", "SD (a) 일": f"{v['a']:.3f}", "SD (b) 7일": f"{v['b']:.3f}",
                     "SD (c) 월": f"{v['c']:.3f}", "(c)÷(a)": f"{v['c'] / v['a']:.2f}", "(b)÷(a)": f"{v['b'] / v['a']:.2f}"})
pd.set_option("display.width", 250)
print("\n=== 칸별 ΔW SD (백만 원, 2000회, 시드 42) ===")
print(pd.DataFrame(rows).to_string(index=False))
print("\n=== 두 세트 평균 fold ΔW의 SD (v2_stats가 뽑는 대상) ===")
for name, v in res.items():
    print(f"  {name}: " + " | ".join(f"{f} (a) {v['sd_two']['a'][f]:.3f} (b) {v['sd_two']['b'][f]:.3f} (c) {v['sd_two']['c'][f]:.3f}" for f in FOLDS_))
print("\n=== A(4칸 평균)와 SD_A (fold2·3 독립 뽑기, S1·S2 공통 뽑기) ===")
for name, v in res.items():
    print(f"  {name}: A {v['A']:+.3f}M | SD_A (a) {v['sdA']['a']:.3f} (b) {v['sdA']['b']:.3f} (c) {v['sdA']['c']:.3f} | "
          f"(c)÷(a) {v['sdA']['c'] / v['sdA']['a']:.2f} | A÷SD_A (a) {v['A'] / v['sdA']['a']:+.2f} (b) {v['A'] / v['sdA']['b']:+.2f} (c) {v['A'] / v['sdA']['c']:+.2f}")
with open(OUTJ, "w", encoding="utf-8") as fh:
    json.dump(res, fh, ensure_ascii=False, indent=1)
print(f"\n저장: {OUTJ}")

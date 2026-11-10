"""읽기 전용 진단 Q. 저장 예측(cv3_p13 학생m·CatBoostm 시드별)·학습 구간 생성량·로그만 읽음. 학습·다운로드·파일 저장 없음. 집계만 출력.
Q1 0으로 예측한 행의 실적(해 지는 시간대 채우기 오라클), Q2 시드 잡음.
해석(결과 전 고정): Q1c ΔW fold2·fold3 평균 <= -0.15M 이고 두 fold 모두 음수면 '실험 후보', 아니면 '닫음'.
                   Q2b 6개-3개 차이 fold2·fold3 평균 <= -0.15M 이면 '시드 늘리기 후보', 아니면 '닫음'.
"""
import sys, os
sys.stdout.reconfigure(encoding="utf-8")
SRC = r"C:\Users\Administrator\Desktop\OBIC 경진대회\src"
sys.path.insert(0, SRC)
os.chdir(os.path.dirname(SRC))
import numpy as np, pandas as pd
import pipeline as P
import features as FT
from scoring import k_of, PENALTY_RATE
from cv3_fx import dg_params
from cv3_dg import years
from cv3_p2 import dg_apply
from cv3_seedsets import SETS, load_saved
import cv3_p13 as N13
import cv3_p8 as C8

M = 1e6
sites = pd.read_csv(f"{P.RAW}/sites.csv")
cap = sites.set_index("site_id").capacity_kw
latlon = sites.set_index("site_id")[["lat", "lon"]]
mirror = pd.read_csv(f"{P.PROC}/composition_mirror.csv").set_index("site_id").group
smp = P.load_smp_train()
par = dg_params(sites, cap)
log = pd.read_csv("outputs/experiment_log.csv", encoding="utf-8-sig")
LW = pd.to_numeric(log.set_index("experiment").val_W, errors="coerce")
SEEDS = SETS["S1"] + SETS["S2"]          # 6개 (모델 공통 시드 번호)
FOLDS = ["fold2", "fold3"]
TAGS = {"학생m": N13.STM_TAG, "CatBoostm": N13.CBM_TAG}


def elev_at(ts, site_ids, shift_h=0):
    t = pd.DatetimeIndex(ts) - pd.Timedelta(hours=shift_h)
    ll = latlon.reindex(site_ids)
    return FT.solar(t, ll.lat.to_numpy(), ll.lon.to_numpy())[0].astype("float64")


def wmedian(v, w):
    o = np.argsort(v, kind="stable"); v, w = v[o], w[o]
    c = np.cumsum(w)
    return float(v[np.searchsorted(c, c[-1] / 2.0)])


# -------------------------------------------------- 칸별 준비
data = {}
for f in FOLDS:
    st = C8.fold_of(f)[1]
    arr = {}
    keys = None
    for mn, tag in TAGS.items():
        cols = []
        for s in ("S1", "S2"):
            N13.set_meta_ok(tag, s, f)
            x = load_saved(tag, s, f)
            k = x[["site_id", "ts", "energy"]]
            if keys is None:
                keys = k
            else:
                assert keys.equals(k), "시드 세트·모델 행이 다름"
            cols += [x[f"kwh_{sd}"].to_numpy(dtype="float64") for sd in SETS[s]]
        arr[mn] = np.vstack(cols)                    # (6, n)  순서 = SEEDS
    grp = keys.site_id.map(mirror).to_numpy()
    kk = pd.DataFrame({"g": grp, "ts": keys.ts.to_numpy()})
    code = kk.groupby(["g", "ts"], sort=True).ngroup().to_numpy()
    ng = int(code.max()) + 1
    base = pd.DataFrame({"group": grp, "ts": keys.ts.to_numpy(), "energy": keys.energy.to_numpy()}).groupby(["group", "ts"], as_index=False).agg(actual=("energy", "sum"))
    assert len(base) == ng
    ts_b = pd.Series(pd.DatetimeIndex(base.ts))
    s_, tb, _ = par[f]
    data[f] = dict(keys=keys, arr=arr, code=code, ng=ng, base=base, s_=s_, tb=tb, t=years(ts_b), ts_b=ts_b,
                   wfac=PENALTY_RATE * ts_b.map(smp).to_numpy() * k_of(ts_b), hour=ts_b.dt.hour.to_numpy(),
                   actual=base.actual.to_numpy(dtype="float64"), st=st)


def bundle_dg(d, site_fc):
    b = np.bincount(d["code"], weights=site_fc, minlength=d["ng"])
    return dg_apply(b, d["s_"], d["t"], d["tb"])


def Wof(d, fc, actual=None):
    a = d["actual"] if actual is None else actual
    return float((d["wfac"] * np.abs(fc - a)).sum())


# 점검: P13+DG(3개 중앙값 결합) == 로그
for f in FOLDS:
    d = data[f]
    for i, s in enumerate(("S1", "S2")):
        sl = slice(3 * i, 3 * i + 3)
        S = np.median(d["arr"]["학생m"][sl], axis=0); C = np.median(d["arr"]["CatBoostm"][sl], axis=0)
        w = Wof(d, bundle_dg(d, 0.5 * S + 0.5 * C))
        ref = float(LW[f"cv3p13:P13:{s}:{f}"])
        assert abs(w - ref) <= 1.0, (s, f, w, ref)
print("[점검] 3개 중앙값 결합 +DG W = 로그 cv3p13:P13 (4칸 모두 1원 이내)\n")

# ======================================================== Q1
print("=" * 70, "\nQ1. 0으로 예측한 행의 실적 (P13+DG 저장 예측)  [처음]\n", "=" * 70, sep="")
EB = [(-np.inf, -10.0, "≤ −10°"), (-10.0, -5.0, "−10~−5°"), (-5.0, 0.0, "−5~0°"), (0.0, np.inf, "> 0°")]
HOURS = list(range(24))
q1b, q1c = {}, {}
for f in FOLDS:
    d = data[f]; keys = d["keys"]; st = d["st"]
    e0 = elev_at(keys.ts, keys.site_id, 0); e1 = elev_at(keys.ts, keys.site_id, 1)
    hh = pd.DatetimeIndex(keys.ts).hour.to_numpy()
    energy = keys.energy.to_numpy(dtype="float64")
    capr = keys.site_id.map(cap).to_numpy(dtype="float64")
    # ---- 학습 구간 같은 조건 행의 (월, 고도(ts−1h) 5°)별 가중 중앙값 (고정 통계)
    gr = C8.gen_raw_cache()
    gr = gr[(gr.ts < st) & gr.ts.dt.hour.between(15, 22)]
    ge0 = elev_at(gr.ts, gr.site_id, 0); ge1 = elev_at(gr.ts, gr.site_id, 1)
    sel = (ge0 <= 0) & (ge1 > 0)
    g = gr[sel].copy(); g["e1"] = ge1[sel]
    ts_g = pd.Series(pd.DatetimeIndex(g.ts), index=g.index)
    g["w"] = ts_g.map(smp).to_numpy() * k_of(ts_g) * g.site_id.map(cap).to_numpy(dtype="float64")
    g["u"] = np.clip(g.energy.to_numpy(dtype="float64") / g.site_id.map(cap).to_numpy(dtype="float64"), 0, 1.2)
    g = g[np.isfinite(g.w) & (g.w > 0)]
    g["m"] = pd.DatetimeIndex(g.ts).month; g["b"] = np.floor(g.e1 / 5).astype(int)
    stat = {k: wmedian(x.u.to_numpy(), x.w.to_numpy()) for k, x in g.groupby(["m", "b"])}
    print(f"\n--- {f}: 학습 구간 조건 행 {len(g):,}개, (월, 5° 구간) 통계 {len(stat)}칸 (학습 구간 raw 생성량, outage 제외 처리 안 함) ---")
    # ---- 검증 구간 대상 행
    tgt = (e0 <= 0) & (e1 > 0)
    m_ = pd.DatetimeIndex(keys.ts).month.to_numpy(); b_ = np.floor(e1 / 5).astype(int)
    vmap = pd.Series([stat.get((int(a), int(b)), np.nan) for a, b in zip(m_, b_)])
    # 오라클: 검증 구간 같은 조건 행에서 직접
    ts_k = pd.Series(pd.DatetimeIndex(keys.ts))
    wv = ts_k.map(smp).to_numpy() * k_of(ts_k) * capr
    uv = np.clip(energy / capr, 0, 1.2)
    ok = tgt & np.isfinite(wv) & (wv > 0)
    ora = {}
    dfv = pd.DataFrame({"m": m_[ok], "b": b_[ok], "u": uv[ok], "w": wv[ok]})
    for k, x in dfv.groupby(["m", "b"]):
        ora[k] = wmedian(x.u.to_numpy(), x.w.to_numpy())
    omap = pd.Series([ora.get((int(a), int(b)), np.nan) for a, b in zip(m_, b_)])
    cov = tgt & vmap.notna().to_numpy()
    print(f"검증 대상 행(고도(ts) ≤ 0, 고도(ts−1h) > 0) {int(tgt.sum()):,}, 고정 통계로 채울 수 있는 행 {int(cov.sum()):,} ({cov.sum()/max(tgt.sum(),1):.2%}), 대상 행 실적 합 {energy[tgt].sum():,.0f} kWh (전체 실적 합의 {energy[tgt].sum()/energy.sum():.3%})")
    for i, s in enumerate(("S1", "S2")):
        sl = slice(3 * i, 3 * i + 3)
        S = np.median(d["arr"]["학생m"][sl], axis=0); C = np.median(d["arr"]["CatBoostm"][sl], axis=0)
        blend = 0.5 * S + 0.5 * C
        fc0 = bundle_dg(d, blend); W0 = Wof(d, fc0)
        # (a)
        z = (blend == 0) & (energy > 0)
        if i == 0 or True:
            print(f"\n[{s}] (a) 예측 0인 행 {int((blend==0).sum()):,} 중 실적 > 0: {int(z.sum()):,}행, 실적 합 {energy[z].sum():,.1f} kWh (전체 실적 합의 {energy[z].sum()/energy.sum():.3%}); 대상 조건 행 중 예측이 0이 아닌 행 {int((tgt & (blend != 0)).sum()):,}")
            hc = pd.Series(hh[z]).value_counts().reindex(HOURS, fill_value=0)
            es = pd.Series(energy[z]).groupby(hh[z]).sum().reindex(HOURS, fill_value=0.0)
            print("    ts 시별 행 수: " + ", ".join(f"{h}시 {int(hc[h]):,}" for h in HOURS if hc[h] > 0))
            print("    ts 시별 실적 합(kWh): " + ", ".join(f"{h}시 {es[h]:,.0f}" for h in HOURS if hc[h] > 0))
            for lab, ev in (("고도(ts)", e0), ("고도(ts−1h)", e1)):
                parts = []
                for lo, hi, nm in EB:
                    mm = z & (ev > lo) & (ev <= hi)
                    parts.append(f"{nm} {int(mm.sum()):,}행/{energy[mm].sum():,.0f}kWh")
                print(f"    {lab} 구간: " + " | ".join(parts))
        # (b)
        act_alt = d["actual"] - np.bincount(d["code"], weights=np.where(z, energy, 0.0), minlength=d["ng"])
        Walt = Wof(d, fc0, act_alt)
        q1b[(f, s)] = (W0, Walt)
        print(f"    (b) 묶음 W {W0:,.0f} → 그 행 실적을 0으로 바꾼 W {Walt:,.0f}: 차이(W−W_alt) {W0 - Walt:+,.0f}원 ({(W0 - Walt)/W0:+.3%})")
        # (c)
        for lab, mp in (("고정 통계(학습 구간)", vmap), ("오라클(검증 구간)", omap)):
            use = tgt & mp.notna().to_numpy()
            new = blend.copy()
            new[use] = mp.to_numpy()[use] * capr[use]
            W1 = Wof(d, bundle_dg(d, new))
            q1c[(f, s, lab)] = W1 - W0
            print(f"    (c) {lab}: 바꾼 행 {int(use.sum()):,}, 바꾼 예측 합 {new[use].sum():,.0f} kWh, W {W1:,.0f}, ΔW {W1 - W0:+,.0f}원 ({(W1 - W0)/M:+.3f}M)")

print("\n--- Q1c 요약 (ΔW, 단위 M원; 세트 평균) ---")
for lab in ("고정 통계(학습 구간)", "오라클(검증 구간)"):
    fm = {f: np.mean([q1c[(f, s, lab)] for s in ("S1", "S2")]) / M for f in FOLDS}
    print(f"{lab}: " + ", ".join(f"{f} {v:+.3f}" for f, v in fm.items()) + f" | fold2·fold3 평균 {np.mean(list(fm.values())):+.3f}M | 칸별 " +
          ", ".join(f"{s}·{f} {q1c[(f,s,lab)]/M:+.3f}" for f in FOLDS for s in ("S1", "S2")))
lab = "고정 통계(학습 구간)"
fm = [np.mean([q1c[(f, s, lab)] for s in ("S1", "S2")]) / M for f in FOLDS]
print(f"[판정, 결과 전 고정] 고정 통계 ΔW 평균 {np.mean(fm):+.3f}M ≤ −0.15M: {'예' if np.mean(fm) <= -0.15 else '아니오'}, 두 fold 모두 음수: {'예' if all(v < 0 for v in fm) else '아니오'} → "
      + ("실험 후보" if (np.mean(fm) <= -0.15 and all(v < 0 for v in fm)) else "닫음"))

# ======================================================== Q2
print("\n" + "=" * 70, "\nQ2. 시드 잡음 (cv3_p13 학생m·CatBoostm, 시드 6개)  [처음]\n", "=" * 70, sep="")
R = {}     # (모델/결합, fold) -> dict(w1=[6], w3=[S1,S2], w6)
for f in FOLDS:
    d = data[f]; A = d["arr"]
    for name in ("학생m", "CatBoostm", "P13결합"):
        if name == "P13결합":
            site = lambda sel: 0.5 * sel("학생m") + 0.5 * sel("CatBoostm")
            w1 = [Wof(d, bundle_dg(d, 0.5 * A["학생m"][k] + 0.5 * A["CatBoostm"][k])) for k in range(6)]
            w3 = [Wof(d, bundle_dg(d, 0.5 * np.median(A["학생m"][3*i:3*i+3], 0) + 0.5 * np.median(A["CatBoostm"][3*i:3*i+3], 0))) for i in range(2)]
            w6 = Wof(d, bundle_dg(d, 0.5 * np.median(A["학생m"], 0) + 0.5 * np.median(A["CatBoostm"], 0)))
        else:
            w1 = [Wof(d, bundle_dg(d, A[name][k])) for k in range(6)]
            w3 = [Wof(d, bundle_dg(d, np.median(A[name][3*i:3*i+3], 0))) for i in range(2)]
            w6 = Wof(d, bundle_dg(d, np.median(A[name], 0)))
        R[(name, f)] = dict(w1=np.array(w1), w3=np.array(w3), w6=w6)
print("\nQ2a/b. +DG 묶음 W (단위 M원)")
print(f"{'모델':<10}{'fold':<7}{'시드1개 평균':>12}{'범위(최소~최대)':>20}{'3개 중앙값 S1':>14}{'S2':>9}{'3개 평균':>9}{'6개 중앙값':>11}{'6개−3개':>9}")
for name in ("학생m", "CatBoostm", "P13결합"):
    for f in FOLDS:
        r = R[(name, f)]
        print(f"{name:<10}{f:<7}{r['w1'].mean()/M:12.3f}{r['w1'].min()/M:11.3f}~{r['w1'].max()/M:7.3f}{r['w3'][0]/M:14.3f}{r['w3'][1]/M:9.3f}{r['w3'].mean()/M:9.3f}{r['w6']/M:11.3f}{(r['w6']-r['w3'].mean())/M:+9.3f}")
    dm = np.mean([R[(name, f)]["w6"] - R[(name, f)]["w3"].mean() for f in FOLDS]) / M
    print(f"{name:<10}{'두 fold 평균 6개−3개':<27}{dm:+.3f}M")
dcomb = [(R[("P13결합", f)]["w6"] - R[("P13결합", f)]["w3"].mean()) / M for f in FOLDS]
print(f"\n[판정, 결과 전 고정] P13 결합 6개−3개: fold2 {dcomb[0]:+.3f}, fold3 {dcomb[1]:+.3f}, 평균 {np.mean(dcomb):+.3f}M ≤ −0.15M: {'예 → 시드 늘리기 후보' if np.mean(dcomb) <= -0.15 else '아니오 → 닫음'}")
print("\nQ2b 참고: P13 결합 시드 1개(학생 시드 k + CatBoost 시드 k 쌍) 평균 W와 3개·6개 차이 (M원)")
for f in FOLDS:
    r = R[("P13결합", f)]
    print(f"  {f}: 1개 {r['w1'].mean()/M:.3f} → 3개 {r['w3'].mean()/M:.3f} ({(r['w3'].mean()-r['w1'].mean())/M:+.3f}) → 6개 {r['w6']/M:.3f} ({(r['w6']-r['w3'].mean())/M:+.3f})")

# c) 한낮 오차 상관
print("\nQ2c. 같은 모델 다른 시드 쌍의 한낮(ts 11~15) 묶음 오차 상관 (+DG 뒤 예측 − 실적, 15쌍 평균)")
for name in ("학생m", "CatBoostm"):
    out = []
    for f in FOLDS:
        d = data[f]; mid = np.isin(d["hour"], range(11, 16))
        E = np.vstack([(bundle_dg(d, d["arr"][name][k]) - d["actual"])[mid] for k in range(6)])
        c = np.corrcoef(E)
        iu = np.triu_indices(6, 1)
        same = [c[i, j] for i, j in zip(*iu) if (i < 3) == (j < 3)]
        diff = [c[i, j] for i, j in zip(*iu) if (i < 3) != (j < 3)]
        out.append((f, c[iu].mean(), c[iu].min(), c[iu].max(), np.mean(same), np.mean(diff)))
        print(f"  {name:<10}{f}: 15쌍 평균 {c[iu].mean():.4f} (최소 {c[iu].min():.4f}, 최대 {c[iu].max():.4f}) | 같은 세트 안 {np.mean(same):.4f}, 다른 세트 {np.mean(diff):.4f}")
    print(f"  {name:<10}두 fold 평균 {np.mean([o[1] for o in out]):.4f}")

# d) W(n) = W∞ + c/n
print("\nQ2d. W(n) = W∞ + c/n (n = 1, 3, 6 최소제곱, 단위 M원). n=1은 시드 6개 평균, n=3은 S1·S2 평균, n=6은 6개 중앙값")
print(f"{'대상':<10}{'fold':<7}{'W∞':>8}{'c':>8}{'적합 잔차(n=1/3/6)':>26}{'5→10 ΔW':>10}{'5→15 ΔW':>10}   (참고: n=3,6 두 점만으로 c)")
sumd = {}
for name in ("학생m", "CatBoostm", "P13결합"):
    for f in FOLDS:
        r = R[(name, f)]
        y = np.array([r["w1"].mean(), r["w3"].mean(), r["w6"]]) / M
        x = np.array([1.0, 1 / 3, 1 / 6])
        c, w_inf = np.polyfit(x, y, 1)
        res = y - (w_inf + c * x)
        c36 = (y[2] - y[1]) / (1 / 6 - 1 / 3)
        d10, d15 = c * (1 / 10 - 1 / 5), c * (1 / 15 - 1 / 5)
        sumd.setdefault(name, []).append((d10, d15, c36 * (1 / 10 - 1 / 5), c36 * (1 / 15 - 1 / 5)))
        print(f"{name:<10}{f:<7}{w_inf:8.3f}{c:8.3f}   {res[0]:+.3f}/{res[1]:+.3f}/{res[2]:+.3f}{d10:+10.3f}{d15:+10.3f}   c36={c36:.3f} → {c36*(1/10-1/5):+.3f}/{c36*(1/15-1/5):+.3f}")
print("\n두 fold 평균 예상 ΔW (M원, 시드 5→10 / 5→15): n=1,3,6 적합 | n=3,6 두 점")
for name, v in sumd.items():
    a = np.mean(v, axis=0)
    print(f"  {name:<10}{a[0]:+.3f} / {a[1]:+.3f} | {a[2]:+.3f} / {a[3]:+.3f}")

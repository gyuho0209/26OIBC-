"""읽기 전용 진단 E3·E4: 학습 마지막 1년(fold3 검증 구간) vs 평가 구간 예보 열 월별 분포·채움 비율. 집계만 출력."""
import sys, os, time
sys.stdout.reconfigure(encoding="utf-8")
SRC = r"C:\Users\Administrator\Desktop\OBIC 경진대회\src"
sys.path.insert(0, SRC)
os.chdir(os.path.dirname(SRC))
import numpy as np, pandas as pd
import pipeline as P
import gfs_features as G
from cv3 import FOLDS
from validators import expected_ts
from scoring import k_of

t0 = time.time()
sites = pd.read_csv(f"{P.RAW}/sites.csv")
smap = sites.set_index("site_id")[["wa_station", "wb_station"]]
BASE = P.WA_BASE + P.WB_BASE                       # A·B 기본 14열
GF = list(G.GFS_FEATS)                             # GFS 6열
COLS = BASE + GF
table = G.load_table()
f3 = [x for x in FOLDS if x[0] == "fold3"][0]
print(f"[읽기 전용 E3·E4] 학습 마지막 1년 = fold3 검증 구간 {f3[1]} ~ {f3[2]} (실적 행이 있는 발전소-시각, 태양고도>0), 평가 구간 = 253곳 × 8,760시각 (태양고도>0)")
print(f"열: A·B 기본 {len(BASE)}열 (A 열은 site_frame의 A→B 대체 뒤 값 = 모델 입력) + GFS {len(GF)}열. round 17 프레임")


def flags(part: str) -> dict:
    """(관측소, ts) 단위 round 17 → round 10 채움 상태. 'cloud': 0 round17 있음 / 1 round10으로 채움 / 2 둘 다 없음, 'anyfill': base 열 중 하나라도 round10으로 채움."""
    out = {}
    for kind, st, cols in (("A", "wa_station", P.WA_BASE), ("B", "wb_station", P.WB_BASE)):
        fn = "wa" if kind == "A" else "wb"
        f = pd.read_parquet(f"{P.PROC}/forecast_{fn}_{part}.parquet", columns=[st, "round", "ts"] + cols)
        f["ts"] = f.ts.dt.as_unit("us")
        idx = pd.MultiIndex.from_frame(f[[st, "ts"]].drop_duplicates())
        main = f[f["round"] == 17].set_index([st, "ts"])[cols].reindex(idx)
        alt = f[f["round"] == 10].set_index([st, "ts"])[cols].reindex(idx)
        cl = cols[0]
        cloud = np.where(main[cl].notna(), 0, np.where(alt[cl].notna(), 1, 2)).astype("int8")
        anyfill = (main.isna() & alt.notna()).any(axis=1).to_numpy()
        out[kind] = pd.DataFrame({"cloud": cloud, "anyfill": anyfill}, index=idx).reset_index().rename(columns={st: "station"})
        del f, main, alt
    return out


def build(base: pd.DataFrame, fc: dict, part: str) -> pd.DataFrame:
    fr = P.predict_frames(base, sites, fc)[17]
    fr = fr[fr.elev > 0].reset_index(drop=True)
    X = fr[["site_id", "ts"] + BASE + ["a_src_missing", "b_src_missing"]].copy()
    g = G.gfs_columns(X.ts, table)
    for c in GF:
        X[c] = g[c]
    X["month"] = (pd.DatetimeIndex(X.ts) - pd.Timedelta(hours=1)).month.to_numpy()
    fl = flags(part)
    for kind, st in (("A", "wa_station"), ("B", "wb_station")):
        X["station"] = X.site_id.map(smap[st])
        m = X[["station", "ts"]].merge(fl[kind], on=["station", "ts"], how="left")
        X[f"{kind}_cloud"] = m.cloud.fillna(2).astype("int8").to_numpy()      # 행 자체가 없으면 '둘 다 없음'
        X[f"{kind}_anyfill"] = m.anyfill.fillna(False).astype(bool).to_numpy()
    X = X.drop(columns="station")
    X["A_left_nan"] = X[P.WA_BASE].isna().any(axis=1)
    X["B_left_nan"] = X[P.WB_BASE].isna().any(axis=1)
    return X


# ---- 학습 마지막 1년
gen = pd.read_parquet(f"{P.PROC}/generation.parquet", columns=["site_id", "ts"])
gen["ts"] = gen.ts.dt.as_unit("us")
gen = gen[(gen.ts >= f3[1]) & (gen.ts <= f3[2])].reset_index(drop=True)
Xt = build(gen[["site_id", "ts"]], P.load_forecasts("train"), "train")
print(f"학습 마지막 1년 낮 행 {len(Xt):,}개 ({time.time()-t0:.0f}초)")
# ---- 평가 구간
idx = expected_ts().as_unit("us")
base = pd.MultiIndex.from_product([sites.site_id, idx], names=["site_id", "ts"]).to_frame(index=False)
Xe = build(base, P.load_forecasts("test"), "test")
print(f"평가 구간 낮 행 {len(Xe):,}개 ({time.time()-t0:.0f}초)")

# ================= E3 =================
print("\n================ E3 월별 평균·표준편차 비교 (대상일 달력 월, 같은 달끼리: 학습 2024-06~2025-05 vs 평가 2025-06~2026-05) ================")
mt = Xt.groupby("month")[COLS].agg(["mean", "std"])
me = Xe.groupby("month")[COLS].agg(["mean", "std"])
nt, ne = Xt.groupby("month").size(), Xe.groupby("month").size()
hits, total = [], 0
for c in COLS:
    for m in range(1, 13):
        mu_t, sd_t, mu_e, sd_e = mt[(c, "mean")][m], mt[(c, "std")][m], me[(c, "mean")][m], me[(c, "std")][m]
        if not (np.isfinite(mu_t) and np.isfinite(mu_e) and np.isfinite(sd_t) and sd_t > 0):
            hits.append((c, m, None, mu_t, mu_e, sd_t, sd_e)) if not (np.isfinite(mu_e)) or not np.isfinite(mu_t) else None
            continue
        total += 1
        r = (mu_e - mu_t) / sd_t
        if abs(mu_e - mu_t) > 0.5 * sd_t:
            hits.append((c, m, r, mu_t, mu_e, sd_t, sd_e))
nan_cells = [h for h in hits if h[2] is None]
real = [h for h in hits if h[2] is not None]
print(f"유효 (열, 월) 칸 {total}개 중 |평균 차| > 0.5 × 학습 월 표준편차: {len(real)}칸. (한쪽이 전부 NaN이라 비교 못 한 칸 {len(nan_cells)}개)")
print("열별 해당 월 목록: 월(차이/학습SD) — 평균은 학습→평가")
for c in COLS:
    hs = [h for h in real if h[0] == c]
    if hs:
        print(f"  {c}: {len(hs)}개월 | " + ", ".join(f"{h[1]}월({h[2]:+.2f}SD; {h[3]:.3g}→{h[4]:.3g}; SD {h[5]:.3g}→{h[6]:.3g})" for h in hs))
    else:
        print(f"  {c}: 해당 월 없음")
if nan_cells:
    print("  비교 못 한 칸: " + ", ".join(f"{h[0]} {h[1]}월" for h in nan_cells))
big = sorted(real, key=lambda h: -abs(h[2]))[:8]
print("  |차이/SD| 상위 8칸: " + "; ".join(f"{h[0]} {h[1]}월 {h[2]:+.2f}" for h in big))
# 열 전체(월 구분 없이) 평균 이동
print("  참고: 열 전체 평균 이동(평가−학습)/학습 SD, |값|≥0.25인 열만: " + ", ".join(
    f"{c} {(Xe[c].mean()-Xt[c].mean())/Xt[c].std():+.2f}" for c in COLS if abs((Xe[c].mean() - Xt[c].mean()) / Xt[c].std()) >= 0.25))

# ================= E4 =================
print("\n================ E4 월별 채운 예보 행 비율 (태양고도>0 발전소-시각 행 기준, %, 학습→평가) ================")
def pct(X, col, val=None):
    s = X[col] if val is None else (X[col] == val)
    return s.groupby(X.month).mean() * 100

def line(title, ft, fe):
    print(f"  {title}")
    print("   월 | " + " | ".join(f"{m:>2}월 {ft[m]:5.1f}→{fe[m]:5.1f}" for m in range(1, 7)))
    print("      | " + " | ".join(f"{m:>2}월 {ft[m]:5.1f}→{fe[m]:5.1f}" for m in range(7, 13)))
    print(f"      전체 {Xt[ft.name].mean()*100 if False else ft.mul(nt).sum()/nt.sum():.1f} → {fe.mul(ne).sum()/ne.sum():.1f}")

for kind in ("A", "B"):
    print(f"\n -- {kind} 예보 --")
    for title, col, val in ((f"{kind} 운량 round 17 빈칸을 round 10으로 채운 행", f"{kind}_cloud", 1),
                            (f"{kind} 운량 round 17·10 모두 없음(행 자체 없음 포함)", f"{kind}_cloud", 2)):
        a, b = pct(Xt, col, val).rename(col), pct(Xe, col, val).rename(col)
        line(title, a, b)
    a, b = pct(Xt, f"{kind}_anyfill").rename("x"), pct(Xe, f"{kind}_anyfill").rename("x")
    line(f"{kind} 기본 열 중 하나라도 round 10으로 채운 행", a, b)
    a, b = pct(Xt, f"{kind.lower()}_src_missing").rename("x"), pct(Xe, f"{kind.lower()}_src_missing").rename("x")
    line(f"{kind} 기본·파생 열(A_SRC/B_SRC) 중 하나라도 비어 A↔B 대체 대상이 된 행 (round 대체 뒤, A↔B 대체 전)" if kind == "A" else f"B 운량·파생 열 중 하나라도 비어 있는 행 (round 대체 뒤)", a, b)
    a, b = pct(Xt, f"{kind}_left_nan").rename("x"), pct(Xe, f"{kind}_left_nan").rename("x")
    line(f"{kind} 기본 열 중 하나라도 끝까지 NaN (모델 입력 단계)", a, b)

# train/smp.csv의 k 열 = k_of 확인 (E2 보조, 집계만)
s = pd.read_csv(f"{P.RAW}/train/smp.csv", parse_dates=["ts"])
if "k" in s.columns:
    ts = pd.DatetimeIndex(s.ts.dt.tz_convert("Asia/Seoul"))
    print(f"\n[E2 보조] train/smp.csv k 열 {len(s):,}행 중 k_of(ts)와 일치 {int((s.k.to_numpy() == k_of(ts)).sum()):,}행, k=3인 시각 집합 {sorted(set(ts[s.k.to_numpy() == 3].hour))}")
else:
    print("\n[E2 보조] train/smp.csv에 k 열 없음")
print(f"\n총 {time.time()-t0:.0f}초")

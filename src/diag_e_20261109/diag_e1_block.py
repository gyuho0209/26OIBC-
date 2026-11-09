"""읽기 전용 진단 E1: fold3 ΔW 월 블록 재표본. 저장 예측만 사용. 집계만 출력."""
import sys, os
sys.stdout.reconfigure(encoding="utf-8")
SRC = r"C:\Users\Administrator\Desktop\OBIC 경진대회\src"
sys.path.insert(0, SRC)
os.chdir(os.path.dirname(SRC))
import numpy as np, pandas as pd
import pipeline as P
from cv3_fx import dg_params
import cv3_p8 as C8
import cv3_p13 as C13
import cv3_p15 as C15

M = 1e6
F = "fold3"
sites = pd.read_csv(f"{P.RAW}/sites.csv")
cap = sites.set_index("site_id").capacity_kw
mirror = pd.read_csv(f"{P.PROC}/composition_mirror.csv").set_index("site_id").group
smp = P.load_smp_train()
smp_df = smp.rename("smp").reset_index()
par = dg_params(sites, cap)

rng = np.random.default_rng(42)
N = 2000


def monthly(dw: pd.Series) -> pd.Series:
    idx = pd.to_datetime(pd.Index(dw.index))
    return dw.groupby(idx.strftime("%Y-%m")).sum()


def days_of(dw: pd.Series) -> pd.Series:
    idx = pd.to_datetime(pd.Index(dw.index))
    return pd.Series(1, index=idx).groupby(idx.strftime("%Y-%m")).sum()


def boot(x: np.ndarray, nd: np.ndarray, picks: np.ndarray):
    tot = x[picks].sum(axis=1)
    scaled = tot * 365.0 / nd[picks].sum(axis=1)
    return tot, scaled


def summ(v):
    return f"평균 {v.mean()/M:+.3f}M · SD {v.std(ddof=1)/M:.3f}M · 5~95% [{np.percentile(v,5)/M:+.3f}, {np.percentile(v,95)/M:+.3f}]M"


print("[읽기 전용 E1] fold3, 대상일 월 블록 12개 복원추출(월 단위 합), 2000회, seed 42. W 단위 백만 원(로컬 W, 0.10 포함)")
res = {}
for s in ("S1", "S2"):
    r8 = C8.bundle_w_p8(s, F, par, mirror, cap, smp, smp_df)
    r13 = C13.bundle_w_p13(s, F, par, mirror, cap, smp, smp_df)
    r15 = C15.bundle_w_p15(s, F, par, mirror, cap, smp, smp_df)
    m8, m13, m15 = monthly(r8[3]), monthly(r13[3]), monthly(r15[3])
    nd = days_of(r13[3])
    assert (m8.index == m13.index).all() and (m15.index == m13.index).all() and len(m13) == 12
    # settle 합과 일 W 합 일치 확인
    for nm, r, m in (("P8", r8, m8), ("P13", r13, m13), ("P15", r15, m15)):
        assert abs(m.sum() - r[2]["W"]) < 1.0, (nm, m.sum(), r[2]["W"])
    picks = rng.integers(0, 12, size=(N, 12))
    res[s] = (m8.to_numpy(), m13.to_numpy(), m15.to_numpy(), nd.to_numpy(), picks, list(m13.index))
    print(f"\n===== {s} | 월 수 {len(m13)} | 일수 {int(nd.sum())} | W P8 {m8.sum()/M:.3f}M · P13 {m13.sum()/M:.3f}M · P15 {m15.sum()/M:.3f}M")
    for lab, a, b, nm in (("P13 − P8", m13, m8, "ΔW(P13−P8)"), ("P15 − P13", m15, m13, "ΔW(P15−P13)")):
        x = (a - b).to_numpy()
        tot, sc = boot(x, nd.to_numpy().astype(float), picks)
        print(f"  {lab}: 원래 ΔW {x.sum()/M:+.3f}M | 재표본(합) {summ(tot)} | 재표본(365일 환산) {summ(sc)}")
        print(f"      월별 ΔW 부호 음수 {int((x<0).sum())}개 / 12 (월 목록 아님, 개수만) | 재표본 ΔW<0 비율 {np.mean(tot<0)*100:.1f}%")
    tot, sc = boot(m13.to_numpy(), nd.to_numpy().astype(float), picks)
    print(f"  P13+DG 자체 W: 원래 {m13.sum()/M:.3f}M | 재표본(합) {summ(tot)} | 재표본(365일 환산) {summ(sc)}")

# 두 세트 평균 ΔW
print("\n===== 두 세트 평균 (같은 월 블록 뽑기를 두 세트에 공통 적용; S1 뽑기 사용)")
picks = res["S1"][4]
nd = res["S1"][3].astype(float)
for lab, i, j in (("P13 − P8", 1, 0), ("P15 − P13", 2, 1)):
    x = ((res["S1"][i] - res["S1"][j]) + (res["S2"][i] - res["S2"][j])) / 2
    tot, sc = boot(x, nd, picks)
    print(f"  {lab}: 원래 {x.sum()/M:+.3f}M | 재표본(합) {summ(tot)} | 재표본(365일 환산) {summ(sc)} | ΔW<0 비율 {np.mean(tot<0)*100:.1f}%")
x = (res["S1"][1] + res["S2"][1]) / 2
tot, sc = boot(x, nd, picks)
print(f"  P13+DG 자체 W: 원래 {x.sum()/M:.3f}M | 재표본(합) {summ(tot)} | 재표본(365일 환산) {summ(sc)}")

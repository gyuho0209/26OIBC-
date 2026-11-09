"""읽기 전용 진단 E5·E6: fold3 경계 손실, 짧은 이력 발전소. 저장 예측·이력 집계만 출력 (행·발전소 목록 없음)."""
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
from cv3_seedsets import SETS, load_saved, ensemble
import cv3_p13 as C13
import cv3_p3 as C3

M = 1e6
F = "fold3"
TRAIN_END = pd.Timestamp("2025-06-01 00:00", tz="Asia/Seoul")
FOLD3_START = pd.Timestamp("2024-06-01 01:00", tz="Asia/Seoul")
sites = pd.read_csv(f"{P.RAW}/sites.csv")
cap = sites.set_index("site_id").capacity_kw
mirror = pd.read_csv(f"{P.PROC}/composition_mirror.csv").set_index("site_id").group
smp = P.load_smp_train()
smp_df = smp.rename("smp").reset_index()
par = dg_params(sites, cap)
ll = sites.set_index("site_id")[["lat", "lon"]]
capfull = cap.groupby(mirror).sum()
print(f"[읽기 전용 E5·E6] 묶음(mirror) 전체 설비용량 kW: " + ", ".join(f"{g} {v:,.1f}" for g, v in capfull.items()))

print("\n================ E5 경계 손실 (fold3 검증 2024-06-01 01:00 ~ 2025-06-01 00:00) ================")
for s in ("S1", "S2"):
    raw = ensemble(load_saved(C13.STM_TAG, s, F), SETS[s])           # 학생m 세트 중앙값 (발전소 단위, 야간 0 포함)
    d = raw.merge(ll, left_on="site_id", right_index=True, how="left")
    elev, _, _ = FT.solar(pd.DatetimeIndex(d.ts), d.lat.to_numpy(), d.lon.to_numpy())
    d["night"] = elev <= 0
    d["group"] = d.site_id.map(mirror)
    gs, fc, rc, dayw, S, Cc = C13.bundle_w_p13(s, F, par, mirror, cap, smp, smp_df)
    a = gs.actual.to_numpy(dtype="float64")
    wrow = PENALTY_RATE * gs.ts.map(smp).to_numpy() * k_of(gs.ts) * np.abs(fc - a)
    Wtot = wrow.sum()
    assert abs(Wtot - rc["W"]) < 1.0
    # 발전소 행 단위 야간(elev ≤ 0)
    n_all, n_night = len(d), int(d.night.sum())
    act_all, act_night = float(d.energy.sum()), float(d.energy[d.night].sum())
    pos_night = d.energy[d.night]
    print(f"\n----- {s} (학생m 저장 예측으로 행 구분, W는 P13+DG 묶음 예측) -----")
    print(f"  발전소 행 {n_all:,}개 중 elev ≤ 0 행 {n_night:,}개 ({n_night/n_all*100:.1f}%). 그 행 실적 합 {act_night:,.1f} kWh = 전체 실적 {act_all:,.0f} kWh의 {act_night/act_all*100:.4f}%")
    print(f"  elev ≤ 0 행 중 실적 > 0 인 행 {int((pos_night>0).sum()):,}개, 실적 < 0 인 행 {int((pos_night<0).sum()):,}개, 최댓값 {pos_night.max():.3f} kWh, 야간 예측 합(학생m) {float(d.kwh[d.night].sum()):.3f} kWh")
    # 묶음 단위: 모든 구성 발전소가 elev ≤ 0 인 행
    key = d.assign(nd=(~d.night).astype(int), na=d.energy.where(d.night, 0.0)).groupby(["group", "ts"], as_index=False).agg(n_day=("nd", "sum"), night_act=("na", "sum"))
    g = gs[["group", "ts"]].merge(key, on=["group", "ts"], how="left", validate="one_to_one")
    allnight = (g.n_day.to_numpy() == 0)
    wk = PENALTY_RATE * gs.ts.map(smp).to_numpy() * k_of(gs.ts)
    w_all_night = wrow[allnight].sum()
    w_night_approx = (wk * g.night_act.to_numpy()).sum()
    print(f"  묶음 행 {len(gs):,}개 중 구성 발전소 전부 elev ≤ 0 인 행 {int(allnight.sum()):,}개: 그 행 W {w_all_night/M:.4f}M = 전체 W {Wtot/M:.3f}M의 {w_all_night/Wtot*100:.4f}% (정확)")
    print(f"  elev ≤ 0 발전소 행의 실적을 전부 '오차'로 본 근사 W {w_night_approx/M:.4f}M = 전체 W의 {w_night_approx/Wtot*100:.4f}% (근사: 같은 묶음 행의 낮 오차와 상쇄 무시)")
    # 설비용량 초과
    capg = gs.cap.to_numpy(dtype="float64")
    capf = gs.group.map(capfull).to_numpy(dtype="float64")
    for nm, cc in (("가동 설비용량(그 시각 행 있는 발전소 합)", capg), ("묶음 전체 설비용량", capf)):
        r = a / cc
        day = g.n_day.to_numpy() > 0
        print(f"  [{nm}] 실적/설비용량: >1.0 {int((r>1.0).sum()):,}행 ({(r>1.0).mean()*100:.3f}% 전체, {(r>1.0)[day].mean()*100:.3f}% 낮 묶음 행), >1.2 {int((r>1.2).sum()):,}행, 최댓값 {r.max():.3f}")
    rf = fc / capg
    rf2 = fc / capf
    print(f"  예측(P13+DG)/가동 설비용량: >1.0 {int((rf>1.0).sum()):,}행, >1.2 {int((rf>1.2).sum()):,}행, 최댓값 {rf.max():.3f} | /전체 설비용량 최댓값 {rf2.max():.3f} (>1.0 {int((rf2>1.0).sum()):,}행)")
    # 실적이 설비용량을 넘는 행의 W 몫
    over = (a / capg) > 1.0
    print(f"  실적/가동 설비용량 > 1.0 인 행의 W {wrow[over].sum()/M:.4f}M = 전체 W의 {wrow[over].sum()/Wtot*100:.3f}%")

print("\n================ E6 짧은 이력 발전소 (TRAIN_END = 2025-06-01 00:00) ================")
gen = pd.read_parquet(f"{P.PROC}/generation.parquet", columns=["site_id", "ts"])
gen["ts"] = gen.ts.dt.as_unit("us")
gen = gen[gen.ts <= TRAIN_END]
first = gen.groupby("site_id").ts.min()
nday = gen.assign(d=P.target_date(gen.ts)).groupby("site_id").d.nunique()
hist = ((TRAIN_END - first).dt.total_seconds() / 86400.0).reindex(sites.site_id)
nday = nday.reindex(sites.site_id)
tot_cap = float(cap.sum())
print(f"발전소 {len(sites)}곳, 학습 구간 행 있는 곳 {int(first.notna().sum()) if False else int(hist.notna().sum())}곳, 설비용량 합 {tot_cap:,.1f} kW")
for lab, ser in (("첫 행 ~ TRAIN_END 일수", hist), ("행이 있는 대상일 수", nday)):
    for th in (90, 180, 365):
        m = ser < th
        print(f"  [{lab}] < {th}일: {int(m.sum())}곳, 설비용량 {float(cap[m.index[m]].sum()):,.1f} kW ({float(cap[m.index[m]].sum())/tot_cap*100:.2f}%)")
short = hist.index[hist < 365]
gcount = pd.Series(mirror.reindex(short)).value_counts().to_dict()
print(f"  짧은 이력(첫 행~TRAIN_END < 365일) {len(short)}곳의 mirror 묶음 분포: {gcount}, 설비용량 {cap[short].groupby(mirror.reindex(short)).sum().round(1).to_dict()}")
fs = first.reindex(short)
print(f"  그중 첫 행이 fold3 검증 시작({FOLD3_START.date()}) 이후라 fold3 학습에 이력이 전혀 없는 곳 {int((fs >= FOLD3_START).sum())}곳, 설비용량 {float(cap[fs.index[fs >= FOLD3_START]].sum()):,.1f} kW")
print(f"  이력 일수 분포(짧은 이력 곳): 최소 {hist[short].min():.0f} / 중앙값 {hist[short].median():.0f} / 최대 {hist[short].max():.0f}일")

print("\n  fold3 검증에서 짧은 이력 발전소의 W 몫 근사 (발전소 단위 |오차|, 가중 = 0.10 × SMP × k, P13 방식 50:50 결합 · DG 없음)")
for s in ("S1", "S2"):
    S_ = ensemble(load_saved(C13.STM_TAG, s, F), SETS[s])
    C_ = ensemble(load_saved(C13.CBM_TAG, s, F), SETS[s])
    assert S_[["site_id", "ts"]].equals(C_[["site_id", "ts"]])
    blend = C3.blend(S_.kwh.to_numpy(), C_.kwh.to_numpy())
    w = PENALTY_RATE * S_.ts.map(smp).to_numpy() * k_of(S_.ts)
    e = w * np.abs(blend - S_.energy.to_numpy(dtype="float64"))
    se = pd.Series(e).groupby(S_.site_id.to_numpy()).sum()
    ea = pd.Series(np.abs(blend - S_.energy.to_numpy(dtype="float64"))).groupby(S_.site_id.to_numpy()).sum()
    act = pd.Series(S_.energy.to_numpy(dtype="float64")).groupby(S_.site_id.to_numpy()).sum()
    n_rows = pd.Series(1, index=S_.site_id.to_numpy()).groupby(level=0).sum()
    is_short = se.index.isin(short)
    cs_ = float(cap[se.index[is_short]].sum()) / float(cap[se.index].sum())
    print(f"  {s}: 짧은 이력 {int(is_short.sum())}곳 (fold3에 행 있는 {len(se)}곳 중) | W 몫(가중) {se[is_short].sum()/se.sum()*100:.2f}% | |오차| kWh 몫 {ea[is_short].sum()/ea.sum()*100:.2f}% | 설비용량 몫 {cs_*100:.2f}% | 실적 몫 {act[is_short].sum()/act.sum()*100:.2f}% | 행 몫 {n_rows[is_short].sum()/n_rows.sum()*100:.2f}% → W몫/설비용량몫 {se[is_short].sum()/se.sum()/cs_:.2f}배")
    nt = set(fs.index[fs >= FOLD3_START]) if True else set()
    is_new = se.index.isin(list(nt))
    if is_new.any():
        print(f"      그중 fold3 학습에 이력 없는 {int(is_new.sum())}곳: W 몫 {se[is_new].sum()/se.sum()*100:.2f}%, 설비용량 몫 {float(cap[se.index[is_new]].sum())/float(cap[se.index].sum())*100:.2f}%")
    # 묶음 안에서 몫 (근사)
    gm = mirror.reindex(se.index)
    for gname in sorted(gm.dropna().unique()):
        mm = (gm == gname).to_numpy()
        print(f"      묶음 {gname}: 짧은 이력 W 몫 {se[mm & is_short].sum()/se[mm].sum()*100:.2f}% (그 묶음 발전소 W 합 대비)")

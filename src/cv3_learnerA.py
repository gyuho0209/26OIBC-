"""다른 학습기와 섞기(A) 1단계 진단: 선형 잎 LightGBM 후보 (시드 1개, 3구간, mirror). 운영 모델 E4는 그대로.

    python src/preprocess.py
    python src/cv3_seedsets.py         # 선행: E4 S1·S2 시드별 예측 (cv3_seedpred_E4_<세트>_<fold>.parquet)
    python src/cv3_learnerA.py         # 사전 확인 → 학습(저장된 fold는 건너뜀) → 측정
    python src/cv3_learnerA.py --report-only

후보 (실행 전 고정, 튜닝 없음): E4와 같은 피처·학습 가중치(SMP × k × 설비용량)·목표(이용률)·학습 구간(ts < fold 시작, exclude 제외)·
  피처 생성·누출 검사 경로(cv3.model_fold → pipeline.train_predict → check_no_leak). E4 파라미터(LGB_PARAMS, 600라운드) 그대로 +
  linear_tree=True, linear_lambda=1.0. 손실: LightGBM 4.7.0은 linear_tree와 l1을 같이 못 써서
  ("Cannot use regression_l1 objective when fitting linear trees", 0단계 시험) quantile(alpha=0.5)로 둠 (중앙값 목표, l1과 같은 목표).
  시드 7 하나. 새 피처 없음.
사전 확인 (하나라도 실패하면 학습 안 함): 전원 연결, selftest.py 전체 일치, E4 시드 42 fold1 재현 = 로그 cv3:E4:mirror:fold1 (57.140587M).
학습: fold1 먼저 → 소요 시간과 학습 행 수 비례로 3 fold 예상 시간 계산 → 2시간 넘으면 멈춤 (fold1 예측은 저장).
  발전소별 예측: outputs/learnerA_pred_<fold>.parquet [site_id, ts, energy, kwh] (있으면 덮어쓰지 않고 재사용).
측정 (W = 0.1 × SMP × k × |묶음 예측 − 묶음 실적|, 원):
  1. 후보 단독 W, E4(S1·S2 평균) 대비 비율
  2. E4와의 오차 겹침: 11~15시 묶음×시각 오차 상관계수, 부호 반대 비율 (세트별 계산 후 S1·S2 평균)
  3. 섞기 오라클(분류용): (1 − w)·E4 + w·후보, w = 0~1 (0.05 간격), fold별 최적 w의 개선 (3 fold, S1·S2 평균) → [DIAG]
  4. 정직한 버전(참고): 직전 fold에서 고른 w를 다음 fold에 적용 (fold2·3, 같은 세트)
  5. (참고) DG 보정 후 E4(cv3_dg와 같은 s·t̄, fold2·3) 기준으로 3을 다시 계산
  6. (참고, 분류에 안 씀, 결과를 본 뒤 추가) 예측 이상치(이용률 > 1.2 비중·최대), 발전소 예측을 설비용량 1.2배에서 자른 후보의 W·섞기 상한
메모: 후보는 시드 1개라 S1·S2(시드 3개 앙상블)보다 불리하다. 분류가 "후보"면 정식 실험(시드 세트 S1·S2, 판정 규칙 별도 고정)으로.
결과: outputs/diag_learnerA.csv, outputs/learnerA_fold_times.csv. experiment_log 기록 없음 (진단).
"""
from __future__ import annotations
import argparse, os, subprocess, sys, time
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pipeline as P
from scoring import settle, k_of, PENALTY_RATE
from validate import OUTD, aggregate
from cv3 import FOLDS, E4, model_fold
from cv3_seedsets import FOLD_NAMES, fmt, pred_path
from cv3_blend_seedsets import on_ac_power, power_str
from cv3_bc import bundles
from rejudge_tiers import check_log
from diag_pr_trend import clear_hours
from cv3_dg import slope_s, t_bar, years

M = 1e6
SEED = 7
CAND = {**E4, "objective": "quantile",
        "params": {"seed": SEED, "alpha": 0.5, "linear_tree": True, "linear_lambda": 1.0}}
REPRO_LOG, REPRO_REF_M = "cv3:E4:mirror:fold1", 57.140587
LIMIT_SEC = 2 * 3600
SET_NAMES = ("S1", "S2")
W_GRID = np.round(np.arange(0, 1.0001, 0.05), 2)
MID = list(range(11, 16))
UB_HI, UB_LO = 2e6, 1e6
APPLY = {"fold2": "fold1", "fold3": "fold2"}
OUT = f"{OUTD}/diag_learnerA.csv"
TIMES = f"{OUTD}/learnerA_fold_times.csv"
AVG = "3fold평균"


def cand_path(fold: str) -> str:
    return f"{OUTD}/learnerA_pred_{fold}.parquet"


def precheck(F, gen_raw, smp, smp_df, mirror, log) -> None:
    ac = on_ac_power()
    print(f"  전원: {power_str()}", flush=True)
    if ac is not True:
        sys.exit("[시작 안 함] 전원 연결 아님")
    r = subprocess.run([sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)), "selftest.py")],
                       cwd=P.ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace")
    tail = [ln for ln in r.stdout.splitlines() if ln.startswith("일치")]
    print(f"  selftest: 종료 코드 {r.returncode} {tail[-1] if tail else ''}", flush=True)
    if r.returncode != 0:
        sys.exit("[시작 안 함] 자체 테스트 불일치")
    name, start, end = FOLDS[0]
    tf = time.time()
    va = model_fold(E4, F, gen_raw, start, end, smp)
    W = settle(aggregate(va, mirror), smp_df)["W"]
    ref = float(log.loc[log.experiment == REPRO_LOG, "val_W"].iloc[-1])
    d = W - ref
    print(f"  E4 시드 42 {name} 재현: 재실행 {W / M:.6f}M | 로그 {ref / M:.6f}M | 차이 {d:+,.3f}원 "
          f"({fmt(time.time() - tf)}, {power_str()})", flush=True)
    if abs(d) >= 0.5 or round(ref / M, 6) != REPRO_REF_M:
        sys.exit("[시작 안 함] E4 시드 42 fold1 재현 실패")


def train(sites, smp, smp_df, mirror, log) -> bool:
    """학습. 다 끝나면 True, 예상 시간 초과로 멈추면 False."""
    todo = [f for f in FOLD_NAMES if not os.path.exists(cand_path(f))]
    if not todo:
        print("후보 예측이 모두 있음 → 학습 건너뜀", flush=True)
        return True
    t0 = time.time()
    gen_raw = pd.read_parquet(f"{P.RAW}/train/generation.parquet")
    gen_raw["ts"] = gen_raw.ts.dt.as_unit("us")
    gen = pd.read_parquet(f"{P.PROC}/generation.parquet")
    gen["ts"] = gen.ts.dt.as_unit("us")
    F = P.train_frames(gen, sites, P.load_forecasts("train"), smp)
    print(f"학습 프레임 준비 {fmt(time.time() - t0)}", flush=True)
    precheck(F, gen_raw, smp, smp_df, mirror, log)
    nrow = {n: int(((F[17].ts < s) & ~F[17].exclude).sum()) for n, s, _ in FOLDS}
    times = pd.read_csv(TIMES) if os.path.exists(TIMES) else pd.DataFrame(columns=["fold", "학습 행", "초", "전원"])
    for name, start, end in FOLDS:
        if name not in todo:
            continue
        tf = time.time()
        va = model_fold(CAND, F, gen_raw, start, end, smp)
        va[["site_id", "ts", "energy", "kwh"]].to_parquet(cand_path(name), index=False)
        sec = time.time() - tf
        times = pd.concat([times, pd.DataFrame([{"fold": name, "학습 행": nrow[name], "초": round(sec, 1),
                                                 "전원": power_str()}])], ignore_index=True)
        times.to_csv(TIMES, index=False, encoding="utf-8-sig")
        print(f"  {name} 완료 {fmt(sec)} (학습 행 {nrow[name]:,}, {power_str()}) → {cand_path(name)}", flush=True)
        if name == "fold1":
            est = sec * sum(nrow.values()) / nrow["fold1"]
            print(f"  3 fold 예상 시간 (학습 행 비례) {fmt(est)} (한도 {fmt(LIMIT_SEC)})", flush=True)
            if est > LIMIT_SEC:
                print("[멈춤] 3 fold 예상 시간이 2시간을 넘음 → fold2·3 학습 안 함 (fold1 예측은 저장)", flush=True)
                return False
    print(f"학습 전체 {fmt(time.time() - t0)}", flush=True)
    return True


def report(sites, smp, mirror, log) -> None:
    pd.set_option("display.width", 200)
    cap = sites.set_index("site_id").capacity_kw
    x = clear_hours(sites)
    gen = pd.read_parquet(f"{P.PROC}/generation.parquet", columns=["site_id", "ts", "exclude"])
    gen["ts"] = gen.ts.dt.as_unit("us")
    gen = gen.merge(sites[["site_id", "capacity_kw", "lat", "lon"]], on="site_id", how="left")
    R, best_w = [], {}

    def rec(item, lvl, f, s, metric, v):
        R.append({"항목": item, "구분": lvl, "fold": f, "세트": s, "지표": metric, "값": float(v)})

    for name, start, end in FOLDS:
        cv = pd.read_parquet(cand_path(name))
        cv["ts"] = cv.ts.dt.as_unit("us")
        gc = aggregate(cv, mirror)
        G = {s: bundles(s, name, mirror, cap) for s in SET_NAMES}
        g0 = G["S1"]
        m = g0[["group", "ts", "actual"]].merge(gc.rename(columns={"actual": "a_c", "forecast": "fc"}),
                                                on=["group", "ts"], how="left")
        assert m.fc.notna().all() and np.allclose(m.actual, m.a_c), "후보·E4 묶음 행 불일치"
        fc = m.fc.to_numpy()
        act = g0.actual.to_numpy()
        c = PENALTY_RATE * g0.ts.map(smp).to_numpy() * k_of(g0.ts)
        Wc = float((c * np.abs(fc - act)).sum())
        rec("1 후보 단독", "W", name, "공통", "W", Wc)
        # (참고, 분류에 안 씀, 결과를 본 뒤 추가) 예측 이상치: 발전소 이용률 > 1.2, 1.2배에서 자른 예측
        cr = cv.kwh / cv.site_id.map(cap)
        dayc = cv.kwh > 0
        rec("6 (참고) 예측 이상치", "발전소 행", name, "공통", "이용률>1.2 행 비중%", (cr > 1.2).sum() / dayc.sum() * 100)
        rec("6 (참고) 예측 이상치", "발전소 행", name, "공통", "최대 이용률", cr.max())
        rec("6 (참고) 예측 이상치", "발전소 행", name, "공통", "낮 예측 이용률 중앙값", cr[dayc].median())
        rec("6 (참고) 예측 이상치", "발전소 행", name, "공통", "낮 실적 이용률 중앙값",
            (cv.energy / cv.site_id.map(cap))[dayc].median())
        gcc = aggregate(cv.assign(kwh=np.minimum(cv.kwh, 1.2 * cv.site_id.map(cap))), mirror)
        fcc = g0[["group", "ts"]].merge(gcc, on=["group", "ts"], how="left").forecast.to_numpy()
        rec("6 (참고) 예측 이상치", "1.2배 자른 후보", name, "공통", "W", float((c * np.abs(fcc - act)).sum()))
        mid = g0.hour.isin(MID).to_numpy()
        dg = None
        if name in APPLY:
            s_, _ = slope_s(x, start, cap)
            dg = (s_, t_bar(gen, start))
        for s in SET_NAMES:
            g = G[s]
            assert (g.ts.values == g0.ts.values).all() and (g.group.values == g0.group.values).all()
            fe = g.forecast.to_numpy()
            We = float((c * np.abs(fe - act)).sum())
            check_log({("base", s, name): We}, {("base", s, name): f"cv3seed:E4:{s}:{name}"}, log, "기준 E4")
            rec("0 기준", "E4 W", name, s, "W", We)
            rec("1 후보 단독", "E4 대비", name, s, "W 비율", Wc / We)
            ee, ec = (fe - act)[mid], (fc - act)[mid]
            rec("2 오차 겹침", "11~15시", name, s, "상관계수", np.corrcoef(ee, ec)[0, 1])
            nz = (ee != 0) & (ec != 0)
            rec("2 오차 겹침", "11~15시", name, s, "부호 반대 비율%", (np.sign(ee[nz]) != np.sign(ec[nz])).mean() * 100)
            cc = np.array([(c * np.abs((1 - w) * fe + w * fcc - act)).sum() for w in W_GRID])
            rec("6 (참고) 예측 이상치", "1.2배 자른 후보", name, s, "W 비율", float((c * np.abs(fcc - act)).sum()) / We)
            rec("6 (참고) 예측 이상치", "1.2배 자른 후보 섞기", name, s, "최적 w", float(W_GRID[cc.argmin()]))
            rec("6 (참고) 예측 이상치", "1.2배 자른 후보 섞기", name, s, "개선 상한", We - cc.min())
            curve = np.array([(c * np.abs((1 - w) * fe + w * fc - act)).sum() for w in W_GRID])
            wb = float(W_GRID[curve.argmin()])
            best_w[(s, name)] = wb
            rec("3 섞기 오라클", "E4 기준", name, s, "최적 w", wb)
            rec("3 섞기 오라클", "E4 기준", name, s, "개선 상한", We - curve.min())
            if name in APPLY:
                wp = best_w[(s, APPLY[name])]
                rec("4 정직(직전 fold w)", "E4 기준", name, s, "적용 w", wp)
                rec("4 정직(직전 fold w)", "E4 기준", name, s, "개선",
                    We - float((c * np.abs((1 - wp) * fe + wp * fc - act)).sum()))
                fd = np.clip(fe * (1.0 + dg[0] * (years(g.ts) - dg[1])), 0, None)
                Wd = float((c * np.abs(fd - act)).sum())
                cd = np.array([(c * np.abs((1 - w) * fd + w * fc - act)).sum() for w in W_GRID])
                rec("5 DG 기준 섞기 오라클", "DG 보정 E4 기준", name, s, "DG 보정 후 W", Wd)
                rec("5 DG 기준 섞기 오라클", "DG 보정 E4 기준", name, s, "최적 w", float(W_GRID[cd.argmin()]))
                rec("5 DG 기준 섞기 오라클", "DG 보정 E4 기준", name, s, "개선 상한", Wd - cd.min())
                rec("5 DG 기준 섞기 오라클", "E4 기준", name, s, "개선 상한", We - curve.min())

    D = pd.DataFrame(R)
    key = ["항목", "구분", "fold", "지표"]
    D = pd.concat([D, D[D.세트 != "공통"].groupby(key, sort=False).값.mean().reset_index().assign(세트="평균")],
                  ignore_index=True)
    grp = ["항목", "구분", "세트", "지표"]
    nf = D.groupby(grp, sort=False).fold.nunique()
    fm = D.groupby(grp, sort=False).값.mean().reset_index()
    fm["fold"] = [AVG if nf[tuple(r)] == 3 else "fold2·3 평균" for r in fm[grp].itertuples(index=False)]
    D = pd.concat([D, fm], ignore_index=True)[["항목", "구분", "fold", "세트", "지표", "값"]]
    D.to_csv(OUT, index=False, encoding="utf-8-sig")

    def tab(item, s, metrics, fmt_):
        x_ = D[(D.항목 == item) & (D.세트 == s) & D.지표.isin(metrics)]
        t = x_.pivot_table(index=["구분", "지표"], columns="fold", values="값", sort=False)
        cols = [c for c in FOLD_NAMES + [AVG, "fold2·3 평균"] if c in t.columns]
        return t[cols].apply(lambda col: col.map(fmt_)).to_string()

    money = lambda v: "" if pd.isna(v) else (f"{v:,.3f}" if abs(v) < 2 else f"{v:,.0f}")
    if os.path.exists(TIMES):
        print("\n=== 학습 시간 ===\n" + pd.read_csv(TIMES).to_string(index=False))
    print("\n=== 1. 후보 단독 W (원) vs E4 ===")
    print(tab("1 후보 단독", "공통", ["W"], money))
    print(tab("0 기준", "평균", ["W"], money))
    print(tab("1 후보 단독", "평균", ["W 비율"], money))
    print("\n=== 2. E4와의 오차 겹침 (11~15시, S1·S2 평균) ===\n"
          + tab("2 오차 겹침", "평균", ["상관계수", "부호 반대 비율%"], lambda v: f"{v:.3f}"))
    print("\n=== 3. 섞기 오라클 ===")
    for s in SET_NAMES + ("평균",):
        print(f"[{s}]\n" + tab("3 섞기 오라클", s, ["최적 w", "개선 상한"], money))
    print("\n=== 4. 정직한 버전 (직전 fold w, S1·S2 평균) ===\n"
          + tab("4 정직(직전 fold w)", "평균", ["적용 w", "개선"], money))
    print("\n=== 5. (참고) DG 보정 E4 기준 섞기 오라클 (fold2·3, S1·S2 평균) ===\n"
          + tab("5 DG 기준 섞기 오라클", "평균", ["DG 보정 후 W", "최적 w", "개선 상한"], money))
    print("\n=== 6. (참고, 분류에 안 씀, 결과를 본 뒤 추가) 예측 이상치와 1.2배 자른 후보 ===\n"
          + tab("6 (참고) 예측 이상치", "공통", ["이용률>1.2 행 비중%", "최대 이용률", "낮 예측 이용률 중앙값",
                                          "낮 실적 이용률 중앙값", "W"], money)
          + "\n" + tab("6 (참고) 예측 이상치", "평균", ["W 비율", "최적 w", "개선 상한"], money))
    v = D[(D.항목 == "3 섞기 오라클") & (D.지표 == "개선 상한") & (D.fold == AVG)].set_index("세트").값
    u = v["평균"]
    cls = "후보" if u >= UB_HI else ("보류" if u >= UB_LO else "제외")
    print(f"\n=== [DIAG] 분류: 섞기 오라클 상한 3 fold 평균 S1 {v['S1']:,.0f} / S2 {v['S2']:,.0f} / "
          f"S1·S2 평균 {u:,.0f}원 → {cls} ===")
    print(f"\n저장: {OUT} ({len(D)}행)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--report-only", action="store_true")
    a = ap.parse_args()
    miss = [pred_path("E4", s, f) for s in SET_NAMES for f in FOLD_NAMES if not os.path.exists(pred_path("E4", s, f))]
    if miss:
        sys.exit(f"[중단] 저장된 E4 예측 없음: {miss}")
    sites = pd.read_csv(f"{P.RAW}/sites.csv")
    smp = P.load_smp_train()
    smp_df = smp.rename("smp").reset_index()
    mirror = pd.read_csv(f"{P.PROC}/composition_mirror.csv").set_index("site_id").group
    log = pd.read_csv(f"{OUTD}/experiment_log.csv")
    if not a.report_only and not train(sites, smp, smp_df, mirror, log):
        sys.exit(3)
    report(sites, smp, mirror, log)


if __name__ == "__main__":
    main()

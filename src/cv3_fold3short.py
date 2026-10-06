"""fold3 학습 데이터 양 축소 실험 (C안: 날짜 무작위 추출, mirror).

    python src/cv3_fold3short.py                # 학습 → 보고
    python src/cv3_fold3short.py --resume       # 중단된 실행 이어서
    python src/cv3_fold3short.py --report-only  # 저장된 예측으로 보고만

목적: 블렌드 50:50이 fold3에서만 개선된 것이 '학습 데이터 양' 때문인지 확인.
방법: fold3 학습 기간(ts < 2024-06-01 01:00) 전체에서 대상일(ts − 1h)을 무작위 순서로 뽑아,
      학습 행 수가 fold2 학습 행 수(ts < 2023-06-01 01:00, 장애 제외)에 처음 도달할 때까지 추가.
      → 계절·발전소 구성은 유지하고 양만 fold2 수준으로 줄임. 날짜 단위라 같은 날 묶음 합계가 깨지지 않음.
      날짜 추출 rng 시드 = DAY_SEED (42). 뽑힌 날짜는 data/processed/cv3_f3short_days.csv 에 저장.
      E4(발전소 모델)와 묶음 모델 모두 이 날짜로만 학습. 검증은 기존 fold3(2024-06 ~ 2025-05) 그대로.
      시드 세트 S0·S1·S2 (cv3_seedsets와 같음), 블렌드 = 0.5 × E4 + 0.5 × 묶음 모델.
피처: E4와 같음 (D-1 10·17시 발행 예보, 결정적 값 → 예측 시점에 사용 가능).
저장: data/processed/cv3_seedpred_E4f3short_<세트>_fold3.parquet  [site_id, ts, energy, kwh_<시드>...]
      data/processed/cv3_grouppred_f3short_<세트>_fold3.parquet [group, ts, fc_group, fc_<시드>...]
      이미 있는 파일은 덮어쓰지 않음. experiment_log.csv에는 행 추가만.
전원이 배터리면 시작하지 않음 (--allow-battery로 무시).

판정 (실행 전에 고정, 결과를 보고 바꾸지 않음): 자른 fold3에서 블렌드 − E4 ΔW의 세 세트 평균이
  0 이상 → "데이터 양 가설 지지",  −2백만 원 이하 → "지지 안 됨",  그 사이 → "판단 보류".
"""
from __future__ import annotations
import argparse, os, sys, time
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pipeline as P
from scoring import settle
from validate import OUTD, log_experiment
from cv3 import FOLDS, E4
from cv3_seedsets import SETS, fmt, run_fold, ensemble
from cv3_site_group import group_model, group_eval
from cv3_blend_seedsets import on_ac_power, power_str, blend_table, load_group, settle_col

DAY_SEED = 42
FOLD = "fold3"
START, END = FOLDS[2][1], FOLDS[2][2]
FOLD2_START = FOLDS[1][1]
DAYS_PATH = f"{P.PROC}/cv3_f3short_days.csv"


def e4_path(s: str) -> str:
    return f"{P.PROC}/cv3_seedpred_E4f3short_{s}_{FOLD}.parquet"


def grp_path(s: str) -> str:
    return f"{P.PROC}/cv3_grouppred_f3short_{s}_{FOLD}.parquet"


def sample_days(F17: pd.DataFrame) -> tuple[np.ndarray, list, int, int]:
    """fold3 학습 후보 날짜를 무작위 순서로 쌓아 fold2 학습 행 수에 처음 도달할 때까지. 반환: (F 행 마스크, 날짜, 목표 행, 실제 행)."""
    excl = F17.exclude.to_numpy()
    n_target = int(((F17.ts < FOLD2_START).to_numpy() & ~excl).sum())
    cand = (F17.ts < START).to_numpy() & ~excl
    day = P.target_date(F17.ts).to_numpy()
    cnt = pd.Series(day[cand]).value_counts().sort_index()          # 날짜 정렬 후 섞기 → 재현 가능
    order = np.random.default_rng(DAY_SEED).permutation(len(cnt))
    cum = cnt.iloc[order].cumsum().to_numpy()
    k = int(np.searchsorted(cum, n_target)) + 1
    chosen = sorted(cnt.index[order[:k]])
    mask = cand & pd.Series(day).isin(set(chosen)).to_numpy()
    return mask, chosen, n_target, int(mask.sum())


def blend_from(pv_e4: pd.DataFrame, gp: pd.DataFrame, mirror, cap) -> pd.DataFrame:
    """cv3_blend_seedsets.blend_table과 같은 계산 (E4 예측을 인자로 받음)."""
    g = group_eval(pv_e4, mirror, cap).rename(columns={"forecast": "e4"})
    g = g.merge(gp[["group", "ts", "fc_group"]], on=["group", "ts"], how="left")
    g["grp"] = g.fc_group.fillna(g.e4)
    g["blend"] = 0.5 * g.e4 + 0.5 * g.grp
    return g[["group", "ts", "actual", "e4", "grp", "blend"]]


def load_saved(s: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    va = pd.read_parquet(e4_path(s))
    gp = pd.read_parquet(grp_path(s))
    if list(va.columns) != ["site_id", "ts", "energy"] + [f"kwh_{sd}" for sd in SETS[s]] or \
       list(gp.columns) != ["group", "ts", "fc_group"] + [f"fc_{sd}" for sd in SETS[s]]:
        sys.exit(f"저장된 예측 열이 예상과 다름: {s}")
    va["ts"], gp["ts"] = va.ts.dt.as_unit("us"), gp.ts.dt.as_unit("us")
    return va, gp


def train(sites, smp, smp_df, mirror, cap, resume: bool) -> None:
    exist = [p for s in SETS for p in (e4_path(s), grp_path(s)) if os.path.exists(p)]
    if exist and not resume:
        sys.exit(f"이미 있는 예측 파일 (덮어쓰지 않음, 이어서 하려면 --resume): {exist}")
    t0 = time.time()
    log = pd.read_csv(f"{OUTD}/experiment_log.csv")
    todo = [s for s in SETS if not (os.path.exists(e4_path(s)) and os.path.exists(grp_path(s)))]
    print(f"남은 세트: {todo} | {power_str()}", flush=True)
    gen_raw = pd.read_parquet(f"{P.RAW}/train/generation.parquet")
    gen_raw["ts"] = gen_raw.ts.dt.as_unit("us")
    gen = pd.read_parquet(f"{P.PROC}/generation.parquet")
    gen["ts"] = gen.ts.dt.as_unit("us")
    F = P.train_frames(gen, sites, P.load_forecasts("train"), smp)

    mask, days, n_target, n_got = sample_days(F[17])
    dd = pd.DataFrame({"target_date": pd.to_datetime(days)})
    if os.path.exists(DAYS_PATH):                    # 이어하기: 같은 날짜가 뽑히는지 확인 (덮어쓰지 않음)
        old = pd.read_csv(DAYS_PATH, parse_dates=["target_date"])
        same = list(old.target_date.dt.strftime("%Y-%m-%d")) == list(dd.target_date.dt.strftime("%Y-%m-%d"))
        if not same:                                 # 날짜 문자열로 비교 (datetime 단위 s/us 차이는 무시)
            sys.exit(f"[중단] 저장된 추출 날짜와 다시 뽑은 날짜가 다름: {DAYS_PATH}")
    else:
        dd.to_csv(DAYS_PATH, index=False)
    n_all = int(((F[17].ts < START).to_numpy() & ~F[17].exclude.to_numpy()).sum())
    months = dd.target_date.dt.month.value_counts().sort_index().to_dict()
    print(f"[단계 0 완료] 학습 프레임 준비·날짜 추출 {fmt(time.time() - t0)} | 날짜 {len(days)}일 "
          f"({dd.target_date.min().date()} ~ {dd.target_date.max().date()}) | 학습 행 {n_got:,} "
          f"(목표 fold2 {n_target:,}, 전체 fold3 {n_all:,}의 {n_got / n_all * 100:.1f}%) | 월별 일수 {months}", flush=True)

    for i, s in enumerate(SETS, 1):
        ts0 = time.time()
        if os.path.exists(e4_path(s)) and os.path.exists(grp_path(s)):
            va, gp = load_saved(s)
            how = "저장본 사용"
        else:
            if os.path.exists(e4_path(s)):               # 이어하기: E4만 저장된 경우
                va = pd.read_parquet(e4_path(s))
                va["ts"] = va.ts.dt.as_unit("us")
            else:
                va = run_fold(E4, SETS[s], F, gen_raw, START, END, smp, tr_extra=mask)
                va.to_parquet(e4_path(s), index=False)
            gp, n_g = group_model(E4, F, START, END, smp, mirror, seeds=SETS[s], keep_seeds=True, tr_extra=mask)
            gp.to_parquet(grp_path(s), index=False)
            how = f"{fmt(time.time() - ts0)}, {power_str()}, 묶음 학습 행 {n_g:,}"
        g = blend_from(ensemble(va, SETS[s]), gp, mirror, cap)
        r = {c: settle_col(g, c, smp_df) for c in ("e4", "grp", "blend")}
        rows = [(f"cv3f3short:{kind}:{s}:{FOLD}",
                 f"fold3 학습 날짜 추출(시드 {DAY_SEED}, 학습 행 {n_got:,}) | {kind} 시드세트 {s} {SETS[s]} | 구성 mirror",
                 r[c]["S"], r[c]["W"], r[c]["R"], r[c]["AE"])
                for kind, c in (("E4", "e4"), ("묶음단독", "grp"), ("블렌드", "blend"))]
        logged = log.experiment.isin([row[0] for row in rows])
        if logged.any():
            if int(logged.sum()) != len(rows):
                sys.exit(f"[중단] {s} 로그 행이 일부만 있음 → 확인 필요")
            note = "로그 행은 이미 있음 → 추가 안 함"
        else:
            log_experiment(rows)
            note = "로그 3행 추가"
        print(f"  {s}: E4 W={r['e4']['W'] / 1e6:.3f}M | 묶음 단독 W={r['grp']['W'] / 1e6:.3f}M | "
              f"블렌드 W={r['blend']['W'] / 1e6:.3f}M | ΔW={(r['blend']['W'] - r['e4']['W']) / 1e6:+.3f}M ({how}) | {note}",
              flush=True)
        print(f"[단계 {i}/{len(SETS)} 완료] {s} {fmt(time.time() - ts0)} | 누적 {fmt(time.time() - t0)}", flush=True)


def report(smp, smp_df, mirror, cap) -> None:
    pd.set_option("display.width", 250)
    M = 1e6
    rows = []
    for s in SETS:
        va, gp = load_saved(s)
        g = blend_from(ensemble(va, SETS[s]), gp, mirror, cap)
        w = {c: settle_col(g, c, smp_df)["W"] / M for c in ("e4", "grp", "blend")}
        gf = blend_table(s, FOLD, load_group(s, FOLD), mirror, cap)             # 전체 fold3 (기존 저장본)
        wf = {c: settle_col(gf, c, smp_df)["W"] / M for c in ("e4", "blend")}
        rows.append({"세트": s, "E4": w["e4"], "묶음 단독": w["grp"], "블렌드": w["blend"],
                     "ΔW(자른 fold3)": w["blend"] - w["e4"], "ΔW(전체 fold3, 참고)": wf["blend"] - wf["e4"]})
    t = pd.DataFrame(rows).set_index("세트")
    t.loc["세 세트 평균"] = t.mean()
    print("\n=== 자른 fold3 (학습 날짜 추출), W·ΔW 백만원 ===\n" + t.round(3).to_string())
    m = float(t.loc["세 세트 평균", "ΔW(자른 fold3)"])
    verdict = "데이터 양 가설 지지" if m >= 0 else ("지지 안 됨" if m <= -2 else "판단 보류")
    print(f"\n판정 (세 세트 평균 ΔW {m:+.3f}M; 0 이상 지지 / −2 이하 지지 안 됨 / 그 사이 보류): {verdict}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--report-only", action="store_true")
    ap.add_argument("--resume", action="store_true", help="저장된 세트는 읽어서 쓰고 남은 세트만 학습")
    ap.add_argument("--allow-battery", action="store_true", help="배터리 상태여도 학습 시작")
    a = ap.parse_args()
    sites = pd.read_csv(f"{P.RAW}/sites.csv")
    cap = sites.set_index("site_id").capacity_kw
    smp = P.load_smp_train()
    smp_df = smp.rename("smp").reset_index()
    mirror = pd.read_csv(f"{P.PROC}/composition_mirror.csv").set_index("site_id").group
    if not a.report_only:
        if on_ac_power() is False and not a.allow_battery:
            sys.exit("[시작 안 함] 배터리로 동작 중 → 전원을 연결하고 다시 실행 (무시하려면 --allow-battery)")
        train(sites, smp, smp_df, mirror, cap, a.resume)
    report(smp, smp_df, mirror, cap)


if __name__ == "__main__":
    main()

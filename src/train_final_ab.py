"""최종 제출용 A·B 결합: 발전소별 kWh = 0.5 × E4 + 0.25 × A′ + 0.25 × B′ (cv3_ab_split과 같은 규칙), 구성 mirror.

    python src/selftest.py                      # 먼저: 자체 테스트 전체 일치 확인
    python src/train_final_ab.py [--name e4ab_comb_mirror] [--seeds 7,42,123,2024,31337]

E4: data/processed/test_pred_sites_e4ens5_mirror.parquet (train_final.py, 시드 5개 중앙값) 그대로 씀. 재학습 없음.
    쓰기 전에 행 순서·결측과, mirror 합계가 outputs/submissions/e4ens5_mirror/forecast.csv와 같은지 대조.
A 전용·B 전용: 전체 학습 구간(~2025-06-01 00:00)으로 시드별 학습 → 발전소별 예측의 중앙값.
  학습 행에서 그 제공사 예보가 빈 행(a/b_src_missing, round 10·17 프레임 중 하나라도) 제외 — cv3_ab_split과 같음.
결합: A′ = 평가 구간에서 A가 빈 행이면 E4, 아니면 A 전용 (B′ 같음). cv3_ab_split.combine 그대로.
피처 생성 시각: E4와 같음 (D-1 10·17시 발행 예보 + 결정적 값). 평가 구간 smp.csv의 SMP 값은 읽지 않음.
검사 (하나라도 실패하면 출력 폴더에 submission_FAILED.csv만 남기고 종료 코드 1):
  1) 묶음 구성 validate_groups (학습 전)
  2) 누출 검사: A 전용·B 전용·E4 피처 × 학습 데이터 + 평가 구간 추론 데이터, 기준 17:00
     (학습 전. train_predict 안에서도 시드마다 다시 검사)
  3) E4 예측 파일 대조 (설정, 행 순서, 결측, e4ens5_mirror 제출 파일과 합계 일치)
  4) 저장 전 제출 검사 validate_submission + 저장한 파일 재검사 check — 임시 폴더에서 한 뒤 통과하면 출력 폴더로 복사
출력 (덮어쓰지 않음, 하나라도 이미 있으면 시작 안 함):
  outputs/submissions/<이름>/{composition.csv, forecast.csv}
  data/processed/test_pred_sites_<이름>.parquet [site_id, ts, kwh] (결합)
  data/processed/test_pred_ab_<이름>.parquet [site_id, ts, e4, a_<시드>..., b_<시드>..., a_missing, b_missing, kwh]
  outputs/submission_log.csv 한 줄 (생성만, 미제출)
전원이 배터리면 시작하지 않음 (--allow-battery로 무시).
"""
from __future__ import annotations
import argparse, csv, datetime, json, os, shutil, sys, tempfile, time
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pipeline as P
import cv3_ab_split as AB
from cv3 import E4
from cv3_blend_seedsets import on_ac_power, power_str
from validators import validate_groups, save_submission, print_result, FAILED_NAME
from check_submission import check
from train_final import TRAIN_END, test_frames

E4_NAME = "e4ens5_mirror"
E4_PRED = f"{P.PROC}/test_pred_sites_{E4_NAME}.parquet"
E4_SUB = os.path.join(P.ROOT, "outputs", "submissions", E4_NAME)
MIRROR = f"{P.PROC}/composition_mirror.csv"
OUTD, PRED_DIR = os.path.join(P.ROOT, "outputs"), P.PROC   # 출력 위치 (자체 점검 때 임시 폴더로 바꿈)
SEEDS = "7,42,123,2024,31337"
M = 1e3                                              # kWh → MWh


def fmt(sec: float) -> str:
    return f"{int(sec // 60)}분 {int(sec % 60):02d}초"


def fail(out_dir: str, stage: str, msgs: list[str]) -> None:
    """출력 폴더에 submission_FAILED.csv(실패 단계·내용)만 남기고 종료."""
    os.makedirs(out_dir, exist_ok=True)
    pd.DataFrame({"stage": stage, "_errors": msgs}).to_csv(os.path.join(out_dir, FAILED_NAME), index=False)
    print(f"[FAIL] {stage} → {out_dir}에 {FAILED_NAME}만 저장하고 멈춤")
    for m in msgs:
        print("  -", m)
    sys.exit(1)


def group_sums(per_site: pd.DataFrame, comp: pd.DataFrame) -> pd.DataFrame:
    """[site_id, ts, kwh] → [group, ts, kwh] (묶음·시각 합계, group·ts 순)."""
    grp = comp.set_index("site_id").group
    return (per_site.assign(group=per_site.site_id.map(grp))
                    .groupby(["group", "ts"], as_index=False).kwh.sum().sort_values(["group", "ts"])
                    .reset_index(drop=True))


def to_forecast(g: pd.DataFrame) -> pd.DataFrame:
    """train_final.py와 같은 제출 형식 [group, ts(+09:00 문자열), forecast_kwh]."""
    f = g.rename(columns={"kwh": "forecast_kwh"}).copy()
    f["ts"] = f.ts.dt.strftime("%Y-%m-%d %H:%M:%S%z").str.replace(r"(\d{2})(\d{2})$", r"\1:\2", regex=True)
    return f[["group", "ts", "forecast_kwh"]]


def load_e4(base: pd.DataFrame, comp: pd.DataFrame, out_dir: str) -> np.ndarray:
    """E4 발전소별 예측 (base 행 순서). 대조에 실패하면 멈춤."""
    with open(f"{P.PROC}/best_stage1_cfg.json", encoding="utf-8") as fh:
        cfg = json.load(fh)["cfg"]
    errs = []
    if cfg != E4:
        errs.append(f"best_stage1_cfg.json 설정 {cfg} ≠ cv3 E4 {E4}")
    e4 = pd.read_parquet(E4_PRED)
    e4["ts"] = e4.ts.dt.as_unit("us")
    if list(e4.columns) != ["site_id", "ts", "kwh"] or len(e4) != len(base):
        fail(out_dir, "E4 예측 파일 대조", [f"{E4_PRED}: 열 {list(e4.columns)}, {len(e4):,}행 (기대 {len(base):,}행)"])
    if not ((e4.site_id.astype(str).to_numpy() == base.site_id.astype(str).to_numpy()).all()
            and pd.DatetimeIndex(e4.ts).equals(pd.DatetimeIndex(base.ts))):
        errs.append("행 순서(site_id, ts)가 추론 기준표와 다름")
    k = e4.kwh.to_numpy()
    if not np.isfinite(k).all() or (k < 0).any():
        errs.append(f"결측·비유한 {int((~np.isfinite(k)).sum())}행, 음수 {int((k < 0).sum())}행")
    ref = pd.read_csv(os.path.join(E4_SUB, "forecast.csv"), dtype={"ts": str})
    mine = to_forecast(group_sums(e4, comp))
    if not (mine.group.equals(ref.group) and mine.ts.equals(ref.ts)):
        errs.append(f"{E4_NAME}/forecast.csv와 묶음·시각 순서가 다름")
    else:
        d = float(np.abs(mine.forecast_kwh.to_numpy() - ref.forecast_kwh.to_numpy()).max())
        if d > 1e-6:
            errs.append(f"{E4_NAME}/forecast.csv와 묶음 합계 최대 차이 {d:.3g} kWh")
    if errs:
        fail(out_dir, "E4 예측 파일 대조", errs)
    return k


def local_s_note() -> str:
    """로컬 S 칸: cv3_ab_split 결합의 fold3 S (시드 세트 S1·S2). 전체 기간 모델의 S는 없음."""
    try:
        log = pd.read_csv(os.path.join(P.ROOT, "outputs", "experiment_log.csv")).set_index("experiment")
        return "NA(cv3ab 결합 fold3 S: " + ", ".join(f"{s}={log.loc[f'cv3ab:결합:{s}:fold3', 'val_S']:.0f}"
                                                   for s in ("S1", "S2")) + ")"
    except (KeyError, OSError):
        return "NA"


def report(checks, e4g, cg, ag, bg, times, t_prep, t_all) -> None:
    pd.set_option("display.width", 250)
    print("\n=== 검사 결과 ===\n" + pd.DataFrame(checks, columns=["검사", "결과", "내용"]).to_string(index=False))

    rows = []
    for g in ("G1", "G2", "합계"):
        sel = (lambda x: x) if g == "합계" else (lambda x, g=g: x[x.group == g])
        e, c, a, b = (float(sel(x).kwh.sum()) / M for x in (e4g, cg, ag, bg))
        rows.append({"묶음": g, f"{E4_NAME} (MWh)": e, "A·B 결합 (MWh)": c, "차이 (MWh)": c - e,
                     "차이 %": 100 * (c - e) / e, "(참고) A′ 단독": a, "(참고) B′ 단독": b})
    print("\n=== 묶음별 예측 합계 (평가 구간 1년, A′·B′ = 빈 행은 E4) ===\n"
          + pd.DataFrame(rows).set_index("묶음").round(2).to_string())

    x = e4g.rename(columns={"kwh": "e4"}).assign(comb=cg.kwh.to_numpy(), d=cg.kwh.to_numpy() - e4g.kwh.to_numpy())
    rows = []
    for g in ("G1", "G2"):
        for label, m in (("낮 전체", lambda y: (y.e4 > 0) | (y.comb > 0)),
                         ("11~15시", lambda y: ((y.e4 > 0) | (y.comb > 0)) & y.ts.dt.hour.between(11, 15))):
            y = x[(x.group == g)]
            y = y[m(y)]
            ad = y.d.abs()
            rows.append({"묶음": g, "구간": label, "시간 수": len(y), "평균 차이": y.d.mean(), "평균 |차이|": ad.mean(),
                         "평균 |차이|/E4 %": 100 * ad.sum() / y.e4.sum(), "|차이| 99%": ad.quantile(0.99),
                         "최대 +": y.d.max(), "최대 + 시각": y.ts[y.d.idxmax()].strftime("%Y-%m-%d %H시"),
                         "최대 −": y.d.min(), "최대 − 시각": y.ts[y.d.idxmin()].strftime("%Y-%m-%d %H시")})
    print("\n=== 시간당 예측 차이 (결합 − E4, 묶음 단위 kWh) ===\n"
          + pd.DataFrame(rows).set_index(["묶음", "구간"]).round(1).to_string())

    t = pd.DataFrame(times)
    print("\n=== 학습 시간 ===\n" + t.assign(시간=t.초.map(fmt)).to_string(index=False))
    s = t.groupby("모델").초.sum()
    print("  " + " | ".join(f"{k} 합계 {fmt(v)}" for k, v in s.items())
          + f" | 데이터 준비 {fmt(t_prep)} | 전체 {fmt(t_all)}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="e4ab_comb_mirror")
    ap.add_argument("--seeds", default=SEEDS, help="A·B 전용 모델 시드 (쉼표 구분, 중앙값)")
    ap.add_argument("--allow-battery", action="store_true", help="배터리 상태여도 학습 시작")
    a = ap.parse_args()
    t_all = time.time()
    seeds = [int(s) for s in a.seeds.split(",")]
    out_dir = os.path.join(OUTD, "submissions", a.name)
    p_site, p_ab = f"{PRED_DIR}/test_pred_sites_{a.name}.parquet", f"{PRED_DIR}/test_pred_ab_{a.name}.parquet"
    exist = [p for p in (out_dir, p_site, p_ab) if os.path.exists(p)]
    if exist:
        sys.exit(f"[시작 안 함] 이미 있음 (덮어쓰지 않음): {exist}")
    if on_ac_power() is False and not a.allow_battery:
        sys.exit("[시작 안 함] 배터리로 동작 중 → 전원을 연결하고 다시 실행 (무시하려면 --allow-battery)")
    print(f"시작 {datetime.datetime.now():%Y-%m-%d %H:%M:%S} | {power_str()} | A·B 전용 시드 {seeds} | 출력 {out_dir}",
          flush=True)

    checks = []
    sites = pd.read_csv(f"{P.RAW}/sites.csv")
    comp = pd.read_csv(MIRROR)[["site_id", "group"]]
    gres = validate_groups(comp, sites)
    print_result(gres, "묶음 구성 검사 (mirror)")
    if not gres.ok:
        fail(out_dir, "묶음 구성 검사", gres.errors)
    checks.append(("묶음 구성 validate_groups", "통과", "mirror, 253곳, G1·G2 각 20MW 이상"))

    smp = P.load_smp_train()
    gen = pd.read_parquet(f"{P.PROC}/generation.parquet")
    gen["ts"] = gen.ts.dt.as_unit("us")
    gen = gen[gen.ts <= TRAIN_END]
    TR = P.train_frames(gen, sites, P.load_forecasts("train"), smp)
    base, PR = test_frames(sites)
    for name, cfg in (("A 전용", AB.cfg_of("A")), ("B 전용", AB.cfg_of("B")), ("E4", E4)):
        ff = P.feats_for(cfg)
        try:
            P.check_no_leak(ff, cfg, TR, PR, where=f"train_final_ab {name}")
        except AssertionError as e:
            fail(out_dir, f"누출 검사 {name}", str(e).splitlines())
        checks.append((f"누출 검사 {name}", "통과", f"피처 {len(ff)}개, 학습 + 평가 구간 추론 데이터, 기준 17:00"))
    print("[OK] 누출 검사 (A 전용·B 전용·E4)", flush=True)

    k = load_e4(base, comp, out_dir)
    checks.append(("E4 예측 파일 대조", "통과", f"설정 = E4, 행 순서·결측 정상, {E4_NAME}/forecast.csv와 합계 일치"))
    print(f"[OK] E4 예측 파일 대조 ({E4_PRED})", flush=True)
    t_prep = time.time() - t_all
    print(f"[준비 완료] {fmt(t_prep)} | 학습 {gen.ts.min()} ~ {gen.ts.max()}", flush=True)

    excl, day = TR[17].exclude.to_numpy(), PR[17].elev.to_numpy() > 0
    preds, miss, times = {}, {}, []
    for src in AB.SRCS:
        m_tr = AB.src_missing(TR, src)
        mask = ~excl & ~m_tr
        miss[src] = AB.src_missing(PR, src)
        print(f"{src} 전용: 피처 {len(P.feats_for(AB.cfg_of(src)))}개, 학습 {int(mask.sum()):,}행 "
              f"(빈 행 {int((~excl & m_tr).sum()):,}행 제외) | 평가 구간 낮 시간 빈 행 {int((miss[src] & day).sum()):,} "
              f"/ {int(day.sum()):,} → 결합에서 E4 값", flush=True)
        for sd in seeds:
            t0 = time.time()
            preds[(src, sd)] = P.train_predict({**AB.cfg_of(src), "params": {"seed": sd}}, TR, PR, mask, smp)
            times.append({"모델": f"{src} 전용", "시드": sd, "초": round(time.time() - t0, 1), "전원(끝)": power_str()})
            print(f"  {src} 전용 시드 {sd} 완료 ({fmt(time.time() - t0)}, {power_str()})", flush=True)

    ens = {src: np.median(np.vstack([preds[(src, sd)] for sd in seeds]), axis=0) for src in AB.SRCS}
    comb = AB.combine(k, ens["A"], ens["B"], miss["A"], miss["B"])
    per_site = base.assign(kwh=comb)
    e4g = group_sums(base.assign(kwh=k), comp)
    cg = group_sums(per_site, comp)
    assert cg.group.equals(e4g.group) and cg.ts.equals(e4g.ts)
    ag = group_sums(base.assign(kwh=np.where(miss["A"], k, ens["A"])), comp)
    bg = group_sums(base.assign(kwh=np.where(miss["B"], k, ens["B"])), comp)

    with tempfile.TemporaryDirectory() as tmp:       # 임시 폴더에서 저장·재검사 → 통과한 파일만 출력 폴더로
        res = save_submission(tmp, to_forecast(cg), comp, sites)
        if not res.ok:
            os.makedirs(out_dir)
            shutil.copy(os.path.join(tmp, FAILED_NAME), out_dir)
            print(f"[FAIL] 저장 전 제출 검사 → {out_dir}에 {FAILED_NAME}만 저장하고 멈춤")
            sys.exit(1)
        errs = check(tmp)
        if errs:
            fail(out_dir, "저장 파일 재검사", errs)
        os.makedirs(out_dir)
        for n in ("forecast.csv", "composition.csv"):
            shutil.copy(os.path.join(tmp, n), out_dir)
    checks.append(("저장 전 제출 검사 validate_submission", "통과" + (" (경고)" if res.warnings else ""),
                   "; ".join(res.warnings) or "17,520행, 결측·음수·용량 1.2배 초과 없음"))
    checks.append(("저장 파일 재검사 check", "통과", "composition 254줄, forecast 17,521줄 (헤더 포함)"))

    per_site.to_parquet(p_site, index=False)
    det = base.assign(e4=k, **{f"a_{sd}": preds[("A", sd)] for sd in seeds},
                      **{f"b_{sd}": preds[("B", sd)] for sd in seeds},
                      a_missing=miss["A"], b_missing=miss["B"], kwh=comb)
    det.to_parquet(p_ab, index=False)
    print(f"저장: {out_dir}/{{forecast,composition}}.csv, {p_site}, {p_ab}", flush=True)

    log = os.path.join(OUTD, "submission_log.csv")
    with open(log, "a", newline="", encoding="utf-8-sig") as fh:
        csv.writer(fh).writerow([
            datetime.date.today().isoformat(), f"outputs/submissions/{a.name}/",
            f"A·B 결합 0.5·E4+0.25·A′+0.25·B′ (빈 행은 E4, cv3_ab_split 규칙) | E4 = {E4_NAME} 예측 재사용 | "
            f"A·B 전용 cfg={json.dumps(E4, ensure_ascii=False)}+source | 구성=data/processed/composition_mirror.csv | "
            f"전체기간 재학습 | 시드 {seeds} 중앙값 | 리더보드 후보(판정 단계) | 생성만(미제출)",
            local_s_note(), "통과"])
    report(checks, e4g, cg, ag, bg, times, t_prep, time.time() - t_all)


if __name__ == "__main__":
    main()

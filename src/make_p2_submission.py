"""[P2] 결합 제출 파일(DG 전) 생성. 규칙: CLAUDE.md [P2-SUB] (2026-11-05 04:06 고정). [P2]가 리더보드 후보일 때만 실행한다.

    python src/make_p2_submission.py                                   # e4csfxgrb5_mirror 생성
    python src/make_dg_submission.py --src e4csfxgrb5_mirror --name e4csfxgrb5_mirror_dg   # 그다음 [DG-final]
    python src/check_fx_sub.py e4csfxgrb5_mirror_dg --preset P2        # [P2-SUB] 조건 검사

계산: forecast_kwh = 0.5 × e4csfxgr5_mirror + 0.5 × 묶음 모델(시드 7·42·123·2024·31337 중앙값). 묶음 모델이 없는 시각은 e4csfxgr5_mirror 값. 비율은 고정이고 인자로 바꿀 수 없다.
발전소 모델은 다시 학습하지 않는다. e4csfxgr5_mirror/forecast.csv의 SHA256이 기록과 다르면 만들지 않는다.
피처 생성 시각: src/cv3_p2.py 머리말과 같다. 묶음 모델은 train_final과 같은 학습 구간(TRAIN_END 이전)의 실적과 train SMP로만 학습한다. 평가 구간 실적·SMP는 읽지 않는다.
전원·가용성: train_final의 F1 경로와 같다. 배터리로 확인되면 멈추고, 가용성 검사 실패·경고가 있으면 학습하지 않는다.
출력: outputs/submissions/<이름>/{forecast.csv, composition.csv}, outputs/submission_log.csv 한 줄 ("생성만(미제출)", cfg에 "blend": "P2").
"""
from __future__ import annotations
import argparse, csv, datetime, hashlib, json, os, sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pipeline as P
from scoring import k_of
from validators import save_submission, print_result
from check_submission import check
from check_availability import availability
from cv3_site_group import G_PARAMS, G_ROUNDS, group_frame
from cv3_p2 import BLEND_WEIGHT, blend, check_eval_frame, eval_group_frame, group_feats, group_inputs
import train_final as TF

SRC = "e4csfxgr5_mirror"
SRC_SHA256 = "6D58DBACF8D0F6D907FE8A18158678E783D20377539BF79368259B999CFACC0D"
DST = "e4csfxgrb5_mirror"
SEEDS = [7, 42, 123, 2024, 31337]
SUB = os.path.join(P.ROOT, "outputs", "submissions")


def ts_text(ts: pd.Series) -> pd.Series:
    """train_final이 forecast.csv에 쓰는 시각 문자열과 같은 형식."""
    return ts.dt.strftime("%Y-%m-%d %H:%M:%S%z").str.replace(r"(\d{2})(\d{2})$", r"\1:\2", regex=True)


def blend_forecast(fc: pd.DataFrame, gp: pd.DataFrame) -> pd.DataFrame:
    """fc = [group, ts 문자열, forecast_kwh], gp = [group, ts 문자열, fc_group]. 행 순서를 유지하고 없는 시각은 fc 값이다."""
    m = fc[["group", "ts"]].merge(gp[["group", "ts", "fc_group"]], on=["group", "ts"], how="left", validate="one_to_one")
    assert m[["group", "ts"]].equals(fc[["group", "ts"]].reset_index(drop=True)), "행 순서가 바뀜"
    return fc.assign(forecast_kwh=blend(fc.forecast_kwh.to_numpy(dtype="float64"), m.fc_group.to_numpy(dtype="float64")))


def group_final(cfg: dict, TR: dict, PR: dict, mask: np.ndarray, smp: pd.Series, comp: pd.Series, group_cap: pd.Series) -> pd.DataFrame:
    """전체 학습 구간 묶음 모델. group_model과 같은 입력·목표·가중치·설정이고 예측만 평가 구간 프레임에 한다."""
    si = group_inputs(cfg)
    P.check_no_leak(si, {**cfg, "mode": "both"}, TR, PR, where="P2 제출")
    gtr = group_frame(P.both_frame(TR[17][mask], TR[10][mask]), comp, si)
    gpr = eval_group_frame(PR, comp, si)
    print("평가 구간 묶음 프레임: " + check_eval_frame(gpr, si, group_cap), flush=True)
    feats = group_feats(si)
    y = (gtr.act / gtr.cap_active).clip(0, 1.2)
    w = pd.DatetimeIndex(gtr.ts).map(smp).to_numpy() * k_of(gtr.ts) * gtr.cap_active.to_numpy()
    preds = []
    for sd in SEEDS:
        m = P.fit(gtr[feats].astype("float32"), y, w, params={**G_PARAMS, "seed": sd}, n_rounds=G_ROUNDS)
        preds.append(np.clip(m.predict(gpr[feats].astype("float32")), 0, None) * gpr.cap_active.to_numpy())
        print(f"  묶음 모델 시드 {sd} 완료", flush=True)
    return gpr[["group", "ts"]].assign(fc_group=np.median(np.vstack(preds), axis=0))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default=DST)
    a = ap.parse_args()
    src, dst = os.path.join(SUB, SRC), os.path.join(SUB, a.name)
    if os.path.exists(dst):
        print(f"[중단] 출력 폴더가 이미 있음 (덮어쓰지 않음): {dst}")
        return 2
    with open(os.path.join(src, "forecast.csv"), "rb") as fh:
        got = hashlib.sha256(fh.read()).hexdigest().upper()
    if got != SRC_SHA256:
        print(f"[중단] {SRC}/forecast.csv 해시가 기록과 다름: {got}")
        return 1
    from cv3_blend_seedsets import on_ac_power, power_str
    gate = TF.power_gate(on_ac_power())
    if gate == "멈춤":
        print(f"[중단] 전원 상태: {power_str()} → 학습하지 않음")
        return 3
    if gate == "경고":
        print("[경고] 전원 상태를 알 수 없음 (Windows 밖 등) → 확인 없이 계속한다", flush=True)
    with open(os.path.join(P.ROOT, "config", "csfxg2_cfg.json"), encoding="utf-8") as fh:
        spec = json.load(fh)
    sites = pd.read_csv(f"{P.RAW}/sites.csv")
    comp_df = pd.read_csv(os.path.join(src, "composition.csv"))
    comp = comp_df.set_index("site_id").group
    group_cap = sites.assign(group=sites.site_id.map(comp)).groupby("group").capacity_kw.sum()
    smp = P.load_smp_train()
    gen = pd.read_parquet(f"{P.PROC}/generation.parquet")
    gen["ts"] = gen.ts.dt.as_unit("us")
    gen = gen[gen.ts <= TF.TRAIN_END]
    TR = P.train_frames(gen, sites, P.load_forecasts("train"), smp)
    mask = ~TR[17].exclude.to_numpy()
    _, PR = TF.test_frames(sites)
    cfg = TF.fx_cfg(spec["cfg"], TR, PR, sites)
    res = availability(cfg, TR, PR, mask, out=os.path.join(P.ROOT, "outputs", f"availability_report_{a.name}.csv"))
    if not res.ok or res.warnings:
        print_result(res, "평가 구간 가용성 실패 또는 경고 → 학습하지 않음")
        return 1
    gp = group_final(cfg, TR, PR, mask, smp, comp, group_cap)
    fc = pd.read_csv(os.path.join(src, "forecast.csv"), dtype={"ts": str})
    out = blend_forecast(fc, gp.assign(ts=ts_text(gp.ts)))
    os.makedirs(dst, exist_ok=True)
    r = save_submission(dst, out, comp_df, sites)
    rc = 0 if r.ok and not check(dst) else 1
    log = os.path.join(P.ROOT, "outputs", "submission_log.csv")
    cfg_log = {**spec["cfg"], "blend": "P2"}
    with open(log, "a", newline="", encoding="utf-8-sig") as fh:
        csv.writer(fh).writerow([datetime.date.today().isoformat(), f"outputs/submissions/{a.name}/",
                                 f"[P2] {BLEND_WEIGHT} × {SRC} + {1 - BLEND_WEIGHT} × 묶음 모델 | cfg={json.dumps(cfg_log, ensure_ascii=False)} | "
                                 f"구성={SRC} composition 그대로 | 전체기간 재학습 | 묶음 모델 시드 {SEEDS} 중앙값 | 생성만(미제출)", "NA", "통과" if rc == 0 else "실패"])
    print(f"{a.name}: 종료 코드 {rc}")
    return rc


if __name__ == "__main__":
    sys.exit(main())

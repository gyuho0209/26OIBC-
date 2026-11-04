"""평가 구간 가용성 검사 (R5, 학습 없음): 모델 피처가 평가 구간에 제공되는 데이터로 계산되는지 확인.

    python src/check_availability.py [--cfg data/processed/best_stage1_cfg.json]

원천 시각 검사(leakcheck.assert_no_leak)는 "전날 같은 시각 실적"처럼 시각은 이르지만 평가 구간에 없는 데이터
(발전 실적·실측 기상·SMP)로 만든 피처를 통과시킬 수 있다. 이 구멍을 두 단계로 막는다.
A. 정적 검사: 피처별 원천 종류 (pipeline.kind_map_for = site_kind/kind_maps + cfg["extra_kind"]).
   등록 없음·금지 종류(actual_energy, observed_weather, smp)·알 수 없는 종류면 실패. (→ 2026-11-04 holiday는 10/27 공지에 맞춰 허용 종류로 옮겼다, [H])
   solar_calc(태양 위치·청천일사)는 허용하되 [규정 확인 필요]로 따로 집계.
B. 동적 검사: validators.check_eval_availability(학습 피처 행렬, 평가 구간 피처 행렬). 실패 F1~F3, 경고 W1~W4.
   원천 종류에 외부 자료(leakcheck.EXTERNAL_KINDS)가 있는 열이 있을 때만 validators.check_external_uniform도 돌린다.
   실패 F4 = 같은 시각에 발전소마다 값이 다름. 그런 열이 없으면 이 검사는 돌지 않고 결과도 그대로다.
   학습 행렬 = train_final과 같은 학습 행 (~2025-06-01 00:00, 태양고도>0, exclude 아님).
   평가 행렬 = train_final.test_frames (제출 추론 데이터) → pipeline.frame_pairs (train_predict와 같은 생성 함수).
   읽는 것: sites.csv, 전처리 예보(train·test), generation.parquet, train/smp.csv(train_frames 인자, 피처 아님).
   평가 구간 smp.csv는 읽지 않는다.
출력: outputs/availability_report.csv. 실패가 하나라도 있으면 종료 코드 1.
train_final.py는 학습 전에 같은 함수(availability)를 부르고, 실패하면 학습하지 않는다.
"""
from __future__ import annotations
import argparse, json, os, sys
from collections import Counter
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pipeline as P
import leakcheck as LC
from validators import Result, check_eval_availability, check_external_uniform, print_result

REPORT = os.path.join(P.ROOT, "outputs", "availability_report.csv")


def static_summary(feats: list[str], kinds: dict) -> list[tuple[str, str]]:
    """A. 원천 종류별 피처 수, [규정 확인 필요] 피처, 정적 검사 결과 출력. 반환: leakcheck.kind_problems."""
    per, combo = Counter(), Counter()
    for f in feats:
        k = LC.kinds_of(kinds.get(f))
        per.update(k or ("(미등록)",))
        combo["+".join(k) or "(미등록)"] += 1
    order = list(LC.ALLOWED_KINDS + LC.FORBIDDEN_KINDS)
    print(f"[A] 원천 종류별 피처 수 (피처 {len(feats)}개, 여러 종류인 피처는 종류마다 셈)", flush=True)
    for k in order + sorted(set(per) - set(order)):
        tag = " (금지)" if k in LC.FORBIDDEN_KINDS else " [규정 확인 필요]" if k in LC.REVIEW_KINDS else ""
        print(f"  {k:18s} {per.get(k, 0):3d}{tag}")
    print("  종류 조합별:")
    for k, n in combo.most_common():
        print(f"    {n:3d}  {k}")
    review = [f for f in feats if any(x in LC.REVIEW_KINDS for x in LC.kinds_of(kinds.get(f)))]
    print(f"  [규정 확인 필요] solar_calc 사용 피처 {len(review)}개: {review}")
    probs = LC.kind_problems(feats, kinds)
    print(f"  정적 검사: {'통과' if not probs else f'실패 {len(probs)}건'}")
    for f, r in probs:
        print(f"    - {f}: {r}")
    return probs


def availability(cfg: dict, TR: dict, PR: dict, mask: np.ndarray, out: str | None = REPORT) -> Result:
    """A 정적 검사 + B 동적 검사. TR = pipeline.train_frames, PR = train_final.test_frames 결과, mask = 학습 행.
    보고서는 out에 저장 (None이면 저장 안 함). 반환 Result.errors = 실패(F1~F4), warnings = 경고(W1~W4)."""
    feats, kinds = P.feats_for(cfg), P.kind_map_for(cfg)
    static_summary(feats, kinds)
    ext = [f for f in feats if any(x in LC.EXTERNAL_KINDS for x in LC.kinds_of(kinds.get(f)))]
    res, reps = Result(), []
    pairs = P.frame_pairs(cfg, TR, PR)
    for r, (tr, pr) in zip(P.ROUNDS if len(pairs) > 1 else [None], pairs):
        used = pr.elev.to_numpy() > 0
        print(f"[B] 동적 검사{'' if r is None else f' (round {r})'}: 학습 {int(mask.sum()):,}행, "
              f"평가 {len(pr):,}행 (예측값 쓰는 태양고도>0 {int(used.sum()):,}행)", flush=True)
        rr, rep = check_eval_availability(tr.loc[mask, feats], pr[feats], kinds=kinds,
                                          ev_site=pr.site_id.to_numpy(), ev_used=used)
        if ext:
            bad = sorted(set(check_external_uniform(tr.loc[mask, ["ts"] + ext], ext)) | set(check_external_uniform(pr[["ts"] + ext], ext)))
            print(f"  외부 자료 열 {len(ext)}개: 같은 시각 같은 값 검사 {'통과' if not bad else f'실패 {bad}'}", flush=True)
            if bad:
                rr.errors.append(f"F4 외부 자료가 같은 시각에 발전소마다 다름 {len(bad)}개: {bad}")
                rep.loc[rep.feature.isin(bad), "status"] = "FAIL:F4"
        if r is not None:
            rep["feature"] = rep.feature + f" [round {r}]"
        res.merge(rr)
        reps.append(rep)
    del pairs
    rep = pd.concat(reps, ignore_index=True)
    if out:
        rep.to_csv(out, index=False, encoding="utf-8-sig")
        print(f"  보고서 저장: {os.path.relpath(out, P.ROOT)} ({len(rep)}행)")
    st = rep.status.str.replace(" [규정 확인 필요]", "", regex=False)
    print(f"  상태: OK {int((st == 'OK').sum())}, 실패 {int(st.str.contains('FAIL').sum())}, "
          f"경고만 {int((st.str.startswith('WARN')).sum())} / {len(rep)}개")
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cfg", default=f"{P.PROC}/best_stage1_cfg.json")
    a = ap.parse_args()
    import train_final as TF                         # train_final이 이 모듈을 불러오므로 함수 안에서 (순환 방지)
    with open(a.cfg, encoding="utf-8") as f:
        spec = json.load(f)
    cfg = spec["cfg"]
    print(f"설정: {spec.get('name')} {cfg} | 피처 {len(P.feats_for(cfg))}개", flush=True)
    sites = pd.read_csv(f"{P.RAW}/sites.csv")
    gen = pd.read_parquet(f"{P.PROC}/generation.parquet")
    gen["ts"] = gen.ts.dt.as_unit("us")
    gen = gen[gen.ts <= TF.TRAIN_END]
    TR = P.train_frames(gen, sites, P.load_forecasts("train"), P.load_smp_train())
    mask = ~TR[17].exclude.to_numpy()
    _, PR = TF.test_frames(sites)
    res = availability(cfg, TR, PR, mask)
    print_result(res, "평가 구간 가용성 검사" + (" 통과" if res.ok else " 실패"))
    return 0 if res.ok else 1


if __name__ == "__main__":
    sys.exit(main())

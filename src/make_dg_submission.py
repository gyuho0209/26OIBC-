"""[DG] 리더보드 비교용 제출 파일 (학습 없음): e4ens5_mirror 예측 × (1 + s × (t − t̄)).

    python src/make_dg_submission.py [--src e4ens5_mirror] [--name e4ens5_mirror_dg]

인자 없이 실행하면 위 기본값 (2026-10-11 생성과 같음). 재현 확인은 --src·--name에 새 이름을 준다 (docs/REPRODUCE.md).

규칙: CLAUDE.md [DG]·[DG-final] (2026-10-11 실행 전 고정).
  s  = train_final과 같은 학습 구간(ts ≤ TRAIN_END) 전체의 실적과 A 실측 운량(맑은 시각 선택용)만으로 [DG]와 같은
       방법·기준(b)으로 구한 발전소별 PR 기울기의 설비용량 가중 중앙값 (1/년). cv3_dg.slope_s 그대로.
       생성 시각: 학습 구간 실적·실측 기상 → 평가 구간 시작 전에 확정된 고정값. 평가 구간 실측·실적은 쓰지 않음.
  t̄  = 같은 학습 구간 학습 마스크 행(exclude 아님, 태양고도 > 0)의 설비용량 가중 평균 시점 (년). cv3_dg.t_bar 그대로.
  t  = 대상 시각 (년, 2020-01-01 00:00 KST 기준). 결정적 값.
  s가 −3%/년 ~ 0%/년 밖이면 파일을 만들지 않고 멈춘다. 한 번만 계산 (출력 폴더가 이미 있으면 계산 전에 멈춤).
입력: outputs/submissions/e4ens5_mirror/{forecast.csv, composition.csv} (읽기만, 수정하지 않음)
출력: outputs/submissions/e4ens5_mirror_dg/{forecast.csv, composition.csv} — validators.save_submission 경유
      (forecast_kwh × 배율, 0 미만은 0. ts 문자열·composition 내용은 그대로).
      이어서 check_submission.py, selftest.py 실행. outputs/submission_log.csv 에 "생성만(미제출)" 한 줄.
      그 줄의 원본 모델 이름·판정·local_S(fold3 검증 S)는 --src 폴더의 생성 기록(submission_log의 "생성만(미제출)" 줄)
      cfg로 정한다: E4 → cv3dg 행, E4 + "target": "cs" → cv3csdg 행, 여기에 "fx": "F1" → cv3fx 행. 기록이 없거나 그 밖의 cfg면 계산 전에 멈춤.
      F1은 새로 계산한 s·t̄가 [DG-final]과 같은지 기존 e4cs5_mirror·e4cs5_mirror_dg 파일로 확인하고, 다르면 만들지 않는다.
      여기에 "gfs": "G1"도 있으면 cv3gfs 행, "gfs": "G2"면 cv3g2 행, "gfs": "G3"면 cv3g3 행, "gfs": "G4"면 cv3g4 행, "gfs": "G5"면 cv3g5 행. s·t̄ 확인은 F1과 같다.
      "gfs": "G2"에 "lowdemand": "H"도 있으면 cv3h 행. s·t̄ 확인은 F1과 같다.
      "gfs": "G2"에 "blend": "P2"도 있으면 cv3p2 행 (make_p2_submission이 만든 결합 파일). s·t̄ 확인은 F1과 같다.
      "gfs": "G2"에 "blend": "P1"도 있으면 cv3p1 행 (make_p1_submission이 만든 평균 파일). s·t̄ 확인은 F1과 같다.
      "gfs": "G2"에 "blend": "P3"도 있으면 cv3p3 행 (make_p3_submission이 만든 결합 파일). s·t̄ 확인은 F1과 같다. [P3-SUB] 생성 기준은 make_p3_submission·check_fx_sub가 확인한다.
      "gfs": "G2"에 "blend": "P8"도 있으면 cv3p8 행 (make_p8_submission이 만든 결합 파일). s·t̄ 확인은 F1과 같다. [P8-SUB] 생성 조건은 make_p8_submission·check_fx_sub가 확인한다.
      "gfs": "G2"에 "blend": "P13"도 있으면 cv3p13 행 (make_p13_submission이 만든 결합 파일). s·t̄ 확인은 F1과 같다. [P13-SUB] 생성 조건은 make_p13_submission·check_fx_sub가 확인한다.
      "gfs": "G2"에 "blend": "P14"도 있으면 cv3p14 행 (make_p14_submission이 만든 결합 파일). s·t̄ 확인은 F1과 같다. [P14-SUB] 생성 조건은 make_p14_submission·check_fx_sub가 확인한다.
      "gfs": "G2"에 "blend": "P15"도 있으면 cv3p15 행 (make_p15_submission이 만든 결합 파일). s·t̄ 확인은 F1과 같다. [P15-SUB] 생성 조건은 make_p15_submission·check_fx_sub가 확인한다.
      "gfs": "G2"에 "blend": "P16"도 있으면 cv3p16 행 (make_p16_submission이 만든 결합 파일). s·t̄ 확인은 F1과 같다. [P16-SUB] 생성 조건은 make_p16_submission·check_fx_sub가 확인한다.
      "gfs": "G2"에 "blend": "P17"도 있으면 cv3p17 행 (make_p17_submission이 만든 결합 파일). s·t̄ 확인은 F1과 같다. [P17-SUB] 생성 조건은 make_p17_submission·check_fx_sub가 확인한다.
"""
from __future__ import annotations
import argparse, csv, datetime, hashlib, json, os, subprocess, sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pipeline as P
from validators import save_submission, group_capacity, expected_ts
from train_final import TRAIN_END
from diag_pr_trend import clear_hours
from cv3 import E4
from cv3_dg import slope_s, t_bar, years, EPOCH, YEAR

SRC_NAME, DST_NAME = "e4ens5_mirror", "e4ens5_mirror_dg"
SUB = os.path.join(P.ROOT, "outputs", "submissions")
LOG = os.path.join(P.ROOT, "outputs", "submission_log.csv")
S_MIN, S_MAX = -0.03, 0.0
CUTOFF = TRAIN_END + pd.Timedelta(hours=1)        # slope_s·t_bar는 ts < cutoff → train_final의 ts ≤ TRAIN_END와 같음
# --src 생성 기록 cfg의 학습 목표(target) → 기록 문구·판정·fold3 검증 S 로그 행. DG 판정 기록이 있는 원본만
DG_SRC = {None: {"label": "E4", "tier": "[DG] 리더보드 후보(판정 v2, fold2·3)",
                 "s_log": "cv3dg", "s_row": "cv3dg:DG:{}:fold3"},
          "cs": {"label": "cs(청천 기준 목표)", "tier": "cs+DG 리더보드 후보(판정 v2, fold2·3, cs 단독 대비)",
                 "s_log": "cv3csdg", "s_row": "cv3csdg:{}:fold3"}}
# cfg "fx"가 있는 원본 ([FX]). check_dg: 다시 계산한 s·t̄가 [DG-final]과 같은지 기존 cs+DG 파일로 확인
DG_SRC_FX = {("cs", "F1"): {"label": "cs+F1", "tier": "F1+DG 리더보드 후보(판정 v2, fold2·3, cs+DG 대비)",
                            "s_log": "cv3fx", "s_row": "cv3fx:F1:{}:fold3", "check_dg": True}}
# cfg "gfs"도 있는 원본 ([GFS]). s·t̄ 확인은 F1과 같다
DG_SRC_GFS = {("cs", "F1", "G1"): {"label": "cs+F1+G1", "tier": "G1+DG 리더보드 후보(판정 v2, fold2·3, F1+DG 대비)",
                                   "s_log": "cv3gfs", "s_row": "cv3gfs:G1:{}:fold3", "check_dg": True},
              ("cs", "F1", "G2"): {"label": "cs+F1+G2", "tier": "G2+DG 리더보드 후보(판정 v2, fold2·3, G1+DG 대비)",
                                   "s_log": "cv3g2", "s_row": "cv3g2:G2:{}:fold3", "check_dg": True},
              ("cs", "F1", "G3"): {"label": "cs+F1+G3", "tier": "G3+DG 리더보드 후보(판정 v2, fold2·3, G2+DG 대비)",
                                   "s_log": "cv3g3", "s_row": "cv3g3:G3:{}:fold3", "check_dg": True},
              ("cs", "F1", "G4"): {"label": "cs+F1+G4", "tier": "G4+DG 리더보드 후보(판정 v2, fold2·3, G2+DG 대비)",
                                   "s_log": "cv3g4", "s_row": "cv3g4:G4:{}:fold3", "check_dg": True},
              ("cs", "F1", "G5"): {"label": "cs+F1+G5", "tier": "G5+DG 리더보드 후보(판정 v2, fold2·3, G2+DG 대비, 제출 파일은 생성 기준 A ≤ −1.2M일 때만)",
                                   "s_log": "cv3g5", "s_row": "cv3g5:G5:{}:fold3", "check_dg": True}}
# cfg "lowdemand"도 있는 원본 ([H]). s·t̄ 확인은 F1과 같다. 판정 문구는 cv3h 기록을 따른다 (차이 없음일 때의 제출 예외 포함)
DG_SRC_LOW = {("cs", "F1", "G2", "H"): {"label": "cs+F1+G2+H", "tier": "H+DG ([H] 판정 v2, fold2·3, G2+DG 대비, experiment_log memo:저수요일 H 판정)",
                                        "s_log": "cv3h", "s_row": "cv3h:H:{}:fold3", "check_dg": True}}
# cfg "blend"도 있는 원본 ([P2]·[P1]). s·t̄ 확인은 F1과 같다
DG_SRC_BLEND = {("cs", "F1", "G2", "P2"): {"label": "cs+F1+G2 묶음 결합", "tier": "P2+DG 리더보드 후보(판정 v2, fold2·3, G2+DG 대비)",
                                           "s_log": "cv3p2", "s_row": "cv3p2:P2:{}:fold3", "check_dg": True},
                ("cs", "F1", "G2", "P1"): {"label": "G2·G3·G4·H 저장 예측 앙상블", "tier": "P1+DG 리더보드 후보(판정 v2, fold2·3, G2+DG 대비)",
                                           "s_log": "cv3p1", "s_row": "cv3p1:P1:{}:fold3", "check_dg": True},
                ("cs", "F1", "G2", "P3"): {"label": "cs+F1+G2 CatBoost 결합", "tier": "P3+DG 리더보드 후보(판정 v2, fold2·3, G2+DG 대비, 제출 파일은 생성 기준 A ≤ −1.2M일 때만)",
                                           "s_log": "cv3p3", "s_row": "cv3p3:P3:{}:fold3", "check_dg": True},
                ("cs", "F1", "G2", "P8"): {"label": "증류 학생 + CatBoost 결합", "tier": "P8+DG 차이 없음(유지)(판정 v2, fold2·3, P3+DG 대비, [SUB-1106] 생성 조건 A ≤ −0.3M 충족)",
                                           "s_log": "cv3p8", "s_row": "cv3p8:P8:{}:fold3", "check_dg": True},
                ("cs", "F1", "G2", "P13"): {"label": "학습량 학생m + CatBoostm 결합", "tier": "P13+DG (판정 v2, fold2·3, P8+DG 대비, 판정은 experiment_log memo:학습량 P13 판정, [SUB-1106] 생성 조건 충족 시에만 생성)",
                                            "s_log": "cv3p13", "s_row": "cv3p13:P13:{}:fold3", "check_dg": True},
                ("cs", "F1", "G2", "P14"): {"label": "학습률 절반 학생mm + CatBoostmm 결합", "tier": "P14+DG (판정 v2, fold2·3, P13+DG 대비, 판정은 experiment_log memo:학습률 P14 판정, [SUB-1106] 생성 조건 충족 시에만 생성)",
                                            "s_log": "cv3p14", "s_row": "cv3p14:P14:{}:fold3", "check_dg": True},
                ("cs", "F1", "G2", "P15"): {"label": "발전소 통계 열 학생t + CatBoostt 결합", "tier": "P15+DG (판정 v2, fold2·3, P13+DG 대비, 판정은 experiment_log memo:발전소 통계 P15 판정, [SUB-1106] 생성 조건 충족 시에만 생성)",
                                            "s_log": "cv3p15", "s_row": "cv3p15:P15:{}:fold3", "check_dg": True},
                ("cs", "F1", "G2", "P16"): {"label": "섞은 정답 학생h + CatBoostm 결합", "tier": "P16+DG (판정 v2, fold2·3, P13+DG 대비, 판정은 experiment_log memo:학생 정답 섞기 P16 판정, [SUB-1106] 생성 조건 충족 시에만 생성)",
                                            "s_log": "cv3p16", "s_row": "cv3p16:P16:{}:fold3", "check_dg": True},
                ("cs", "F1", "G2", "P17"): {"label": "최근 연도 가중 학생r + CatBoostr 결합", "tier": "P17+DG (판정 v2, fold2·3, P13+DG 대비, 판정은 experiment_log memo:최근 연도 가중 P17 판정, [SUB-1106] 생성 조건 충족 시에만 생성)",
                                            "s_log": "cv3p17", "s_row": "cv3p17:P17:{}:fold3", "check_dg": True},
                ("cs", "F1", "G2", "P21"): {"label": "P13 + 황혼 행 채우기(학습 구간 고정 통계)", "tier": "P21+DG (판정 v2, fold2·3, P13+DG 대비, 판정은 experiment_log memo:황혼 행 P21 판정, [P21-SUB] 생성 조건 충족 시에만 생성)",
                                            "s_log": "cv3p21", "s_row": "cv3p21:P21:{}:fold3", "check_dg": True},
                ("cs", "F1", "G2", "P22"): {"label": "CAMS 열 학생e + CatBooste 결합 + 황혼 행 채우기", "tier": "P22+DG (판정 v2, fold2·3, P13+DG 대비(P21 없이), 판정은 experiment_log memo:P13 CAMS P22 판정, [P22-SUB]·[SUB-1106] 생성 조건 충족 시에만 생성)",
                                            "s_log": "cv3p22", "s_row": "cv3p22:P22:{}:fold3", "check_dg": True}}
DG_CHECK_TOL = 1e-6                                   # kWh. 기존 cs+DG 파일을 다시 만들었을 때 허용하는 최대 절대 차이


def sha256(p: str) -> str:
    with open(p, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest().upper()


def src_info(src_name: str) -> dict | None:
    """--src 폴더의 생성 기록(submission_log의 마지막 "생성만(미제출)" 줄)의 cfg로 DG_SRC 항목을 고름.
    train_final 기록 형식("… | cfg={…} | …")만 인정 (A·B 결합의 "A·B 전용 cfg={…}+source" 등은 제외).
    기록이 없거나 cfg가 E4(target 제외)와 다르거나 DG 판정 기록이 없는 target이면 None."""
    log = pd.read_csv(LOG, dtype=str, encoding="utf-8-sig")
    made = log[(log.file == f"outputs/submissions/{src_name}/")
               & log.method.str.contains("생성만(미제출)", regex=False)]
    if made.empty or " | cfg=" not in made.method.iloc[-1]:
        return None
    m = made.method.iloc[-1]
    cfg, end = json.JSONDecoder().raw_decode(m, m.index(" | cfg=") + 7)
    if not m.startswith(" | ", end) or {k: v for k, v in cfg.items() if k not in ("target", "fx", "gfs", "lowdemand", "blend")} != E4:
        return None
    if cfg.get("blend"):
        return DG_SRC_BLEND.get((cfg.get("target"), cfg.get("fx"), cfg.get("gfs"), cfg["blend"]))
    if cfg.get("lowdemand"):
        return DG_SRC_LOW.get((cfg.get("target"), cfg.get("fx"), cfg.get("gfs"), cfg["lowdemand"]))
    if cfg.get("gfs"):
        return DG_SRC_GFS.get((cfg.get("target"), cfg.get("fx"), cfg["gfs"]))
    if cfg.get("fx"):
        return DG_SRC_FX.get((cfg.get("target"), cfg["fx"]))
    return DG_SRC.get(cfg.get("target"))


def log_fields(src_name: str, info: dict, s: float, n: int, tb: float) -> tuple[str, str]:
    """submission_log 한 줄의 (method, local_S). local_S = 원본에 맞는 DG 검증 행의 fold3 S."""
    lg = pd.read_csv(os.path.join(P.ROOT, "outputs", "experiment_log.csv")).set_index("experiment").val_S
    r = info["s_row"]
    local_s = f"NA({info['s_log']} fold3 S: S1={lg[r.format('S1')]:.0f}, S2={lg[r.format('S2')]:.0f})"
    method = (f"[DG] 성능 감소 반영 후처리: {src_name} forecast × (1 + s(t − t̄)), s={s * 100:+.3f}%/년 "
              f"(기울기 대상 {n}곳, 기준 b), t̄={tb:.3f}년({(EPOCH + tb * YEAR).strftime('%Y-%m-%d')}), "
              f"학습 구간 ts ≤ {TRAIN_END.strftime('%Y-%m-%d %H:%M')} | {info['label']} = {src_name} 예측 재사용 | "
              f"구성={src_name} composition 그대로 | {info['tier']} | 생성만(미제출)")
    return method, local_s


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=SRC_NAME, help="입력 제출 폴더 이름 (E4 예측)")
    ap.add_argument("--name", default=DST_NAME, help="출력 제출 폴더 이름")
    a = ap.parse_args()
    src_name, dst_name = a.src, a.name
    src, dst = os.path.join(SUB, src_name), os.path.join(SUB, dst_name)
    if not os.path.isdir(src):
        print(f"[중단] 입력 폴더 없음: {src}")
        return 1
    if os.path.exists(dst):
        print(f"[중단] 출력 폴더가 이미 있음 (덮어쓰지 않음, s·t̄ 다시 계산 안 함): {dst}")
        return 1
    info = src_info(src_name)
    if info is None:
        print(f"[중단] {src_name}의 생성 기록(submission_log)이 없거나 DG 판정 기록이 있는 원본(E4, cs)이 아님 → 만들지 않음")
        return 1
    if info["label"] == "cs+F1+G5":                   # [G5-SUB] 제출 파일 생성 기준(리더보드 후보 + A ≤ −1.2M)을 기록에서 확인하고, 어긋나면 만들지 않는다
        from cv3_g5 import gate_from_log
        gate_ok, gate_txt = gate_from_log(pd.read_csv(os.path.join(P.ROOT, "outputs", "experiment_log.csv")))
        print(f"[G5-SUB] 생성 기준: {gate_txt}")
        if not gate_ok:
            print("[중단] [G5-SUB] 생성 기준을 못 넘음 → 만들지 않음")
            return 1
    sites = pd.read_csv(f"{P.RAW}/sites.csv")
    cap = sites.set_index("site_id").capacity_kw

    # ---- s·t̄ (학습 구간 전체, 한 번만)
    x = clear_hours(sites)
    s, n = slope_s(x, CUTOFF, cap)
    gen = pd.read_parquet(f"{P.PROC}/generation.parquet", columns=["site_id", "ts", "exclude"])
    gen["ts"] = gen.ts.dt.as_unit("us")
    gen = gen.merge(sites[["site_id", "capacity_kw", "lat", "lon"]], on="site_id", how="left")
    tb = t_bar(gen, CUTOFF)
    ev = expected_ts()
    rate = s * (years(ev) - tb) * 100
    print(f"s = {s * 100:+.3f} %/년 (기울기 대상 {n}곳, 기준 b, 학습 구간 ts ≤ {TRAIN_END})")
    print(f"t̄ = {tb:.3f}년 ({(EPOCH + tb * YEAR).strftime('%Y-%m-%d')})")
    print(f"평가 구간 보정률: 평균 {rate.mean():+.3f}%, 시작 {rate[0]:+.3f}% ({ev[0]}), 끝 {rate[-1]:+.3f}% ({ev[-1]})")
    if not (S_MIN <= s <= S_MAX):
        print(f"[중단] s가 {S_MIN * 100:.0f}%/년 ~ {S_MAX * 100:.0f}%/년 밖 → 파일을 만들지 않음 ([DG-final])")
        return 1
    if info.get("check_dg"):                          # 새로 계산한 s·t̄ = [DG-final]인지: 기존 cs+DG 파일을 같은 값으로 다시 만들어 비교
        ra = pd.read_csv(os.path.join(SUB, "e4cs5_mirror", "forecast.csv"), dtype={"ts": str})
        rb = pd.read_csv(os.path.join(SUB, "e4cs5_mirror_dg", "forecast.csv"), dtype={"ts": str})
        if not ra[["group", "ts"]].equals(rb[["group", "ts"]]):
            print("[중단] 기존 cs·cs+DG 파일의 행이 다름 → 만들지 않음")
            return 1
        d = float(np.abs(np.clip(ra.forecast_kwh.to_numpy() * (1.0 + s * (years(pd.to_datetime(ra.ts)) - tb)), 0, None)
                         - rb.forecast_kwh.to_numpy()).max())
        print(f"[DG-final] 확인: e4cs5_mirror × 새 s·t̄ 와 e4cs5_mirror_dg 의 최대 절대 차이 {d:.3e} kWh (허용 {DG_CHECK_TOL:.0e})", flush=True)
        if d >= DG_CHECK_TOL:
            print("[중단] s·t̄가 [DG-final]과 다름 → 만들지 않음")
            return 1

    # ---- 후처리
    fc = pd.read_csv(os.path.join(src, "forecast.csv"), dtype={"ts": str})
    comp = pd.read_csv(os.path.join(src, "composition.csv"))
    t = years(pd.to_datetime(fc.ts))
    out = fc.copy()
    out["forecast_kwh"] = np.clip(fc.forecast_kwh.to_numpy() * (1.0 + s * (t - tb)), 0, None)
    res = save_submission(dst, out, comp, sites)
    if not res.ok:
        print("[실패] 제출 검사 실패")
        return 1

    py = sys.executable
    rc_c = subprocess.run([py, os.path.join(P.ROOT, "src", "check_submission.py"), dst]).returncode
    print(f"check_submission.py 종료 코드 {rc_c}", flush=True)
    rc_s = subprocess.run([py, os.path.join(P.ROOT, "src", "selftest.py")]).returncode
    print(f"selftest.py 종료 코드 {rc_s}", flush=True)

    # ---- 나란히 비교
    rows = []
    for name, d in ((src_name, src), (dst_name, dst)):
        f = pd.read_csv(os.path.join(d, "forecast.csv"))
        c = pd.read_csv(os.path.join(d, "composition.csv"))
        gc = group_capacity(c, sites)
        mwh = f.groupby("group").forecast_kwh.sum() / 1000
        rows.append({"폴더": name, "SHA256 forecast": sha256(os.path.join(d, "forecast.csv")),
                     "SHA256 composition": sha256(os.path.join(d, "composition.csv")),
                     **{f"설비용량 {g}(kW)": gc[g] for g in gc.index},
                     **{f"예측 합계 {g}(MWh)": mwh[g] for g in mwh.index}, "예측 합계(MWh)": mwh.sum()})
    t2 = pd.DataFrame(rows).set_index("폴더").T
    print("\n=== 나란히 비교 ===")
    for k in ("SHA256 forecast", "SHA256 composition"):
        for name in (src_name, dst_name):
            print(f"{k:<20} {name:<18} {t2.loc[k, name]}")
    num = t2.drop(index=["SHA256 forecast", "SHA256 composition"]).astype(float)
    num["차이%"] = (num[dst_name] / num[src_name] - 1) * 100
    print(num.apply(lambda c: c.map(lambda v: f"{v:,.3f}") if c.name == "차이%" else c.map(lambda v: f"{v:,.1f}"))
          .to_string())
    same_comp = t2.loc["SHA256 composition", src_name] == t2.loc["SHA256 composition", dst_name]
    print(f"composition 해시 같음: {same_comp}")

    # ---- 기록
    ok = res.ok and rc_c == 0 and rc_s == 0 and same_comp
    method, local_s = log_fields(src_name, info, s, n, tb)
    with open(LOG, "a", newline="", encoding="utf-8-sig") as fh:
        csv.writer(fh).writerow([datetime.date.today().isoformat(), f"outputs/submissions/{dst_name}/",
                                 method, local_s, "통과" if ok else "실패"])
    print(f"submission_log.csv에 한 줄 추가 ({'통과' if ok else '실패'})")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

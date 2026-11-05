"""[P1] 평균 제출 파일(DG 전) 생성. 규칙: CLAUDE.md [P1-SUB] (2026-11-05 09:10 고정). 판정이 리더보드 후보이고 A ≤ −1.2M이고 사용자가 승인했을 때만 실행한다.

    python src/make_p1_submission.py                                   # e4csfxgra5_mirror 생성
    python src/make_dg_submission.py --src e4csfxgra5_mirror --name e4csfxgra5_mirror_dg   # 그다음 [DG-final]
    python src/check_fx_sub.py e4csfxgra5_mirror_dg --preset P1        # [P1-SUB] 조건 검사

계산: forecast_kwh = 1/4 × (e4csfxgr5_mirror + e4csfxgv5_mirror + e4csfxgs5_mirror + e4csfxgrh5_mirror). 가중치와 모델 구성은 고정이고 인자로 바꿀 수 없다.
학습이 없다. 세 입력(G3·G4·H)은 먼저 train_final로 만든다 (config/csfxg3_cfg.json·csfxg4_cfg.json·csfxg2h_cfg.json, 시드 5개). 전원·저장본 해시·가용성 검사는 그 단계에서 한다.
피처 생성 시각: 네 입력의 규칙과 같다 (src/cv3_p1.py 머리말). 평가 구간 실적·SMP는 읽지 않는다.
멈추는 경우: 출력 폴더가 이미 있음, experiment_log의 판정이 [P1-SUB] 생성 기준을 못 넘음, e4csfxgr5_mirror/forecast.csv 해시가 기록과 다름, 입력의 생성 기록이 설정·시드·통과와 다름, 구성이나 행이 다름.
출력: outputs/submissions/<이름>/{forecast.csv, composition.csv}, outputs/submission_log.csv 한 줄 ("생성만(미제출)", cfg에 "blend": "P1").
"""
from __future__ import annotations
import argparse, csv, datetime, hashlib, json, os, sys
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pipeline as P
from validators import save_submission
from check_submission import check
from cv3_p1 import MODELS, WEIGHT, ensemble, gate_from_log

INPUTS = {"G2": "e4csfxgr5_mirror", "G3": "e4csfxgv5_mirror", "G4": "e4csfxgs5_mirror", "H": "e4csfxgrh5_mirror"}
CONFIGS = {"G2": "csfxg2_cfg.json", "G3": "csfxg3_cfg.json", "G4": "csfxg4_cfg.json", "H": "csfxg2h_cfg.json"}
SRC_SHA256 = "6D58DBACF8D0F6D907FE8A18158678E783D20377539BF79368259B999CFACC0D"
DST = "e4csfxgra5_mirror"
SEEDS = [7, 42, 123, 2024, 31337]
SUB = os.path.join(P.ROOT, "outputs", "submissions")
LOG = os.path.join(P.ROOT, "outputs", "submission_log.csv")


def average_forecasts(frames: dict) -> pd.DataFrame:
    """frames[m] = [group, ts 문자열, forecast_kwh]. 행이 모두 같아야 하고 (다르면 AssertionError) 첫 모델의 행 순서를 유지한다."""
    assert tuple(frames) == MODELS, f"모델 구성이 다름 {tuple(frames)}"
    first = frames[MODELS[0]]
    for m in MODELS:
        assert list(frames[m].columns) == ["group", "ts", "forecast_kwh"], f"{m}: 열이 다름"
        assert first[["group", "ts"]].equals(frames[m][["group", "ts"]]), f"{m}: (group, ts) 행이 다름"
    return first.assign(forecast_kwh=ensemble([frames[m].forecast_kwh.to_numpy(dtype="float64") for m in MODELS]))


def check_made(log: pd.DataFrame, m: str, cfg: dict) -> str | None:
    """입력 폴더의 생성 기록이 규칙과 같은지. submission_log의 마지막 "생성만(미제출)" 줄의 cfg·시드·통과를 본다. 어긋나면 이유를 돌려준다."""
    made = log[(log.file == f"outputs/submissions/{INPUTS[m]}/") & log.method.str.contains("생성만(미제출)", regex=False)]
    if made.empty or " | cfg=" not in made.method.iloc[-1]:
        return f"{m}: 생성 기록 없음"
    text = made.method.iloc[-1]
    got, _ = json.JSONDecoder().raw_decode(text, text.index(" | cfg=") + 7)
    if got != cfg:
        return f"{m}: cfg가 다름 {got}"
    if f"시드 {SEEDS} 중앙값" not in text:
        return f"{m}: 시드 5개 기록이 아님"
    if made.iloc[-1, -1] != "통과":
        return f"{m}: 생성 기록이 통과가 아님 ({made.iloc[-1, -1]})"
    return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default=DST)
    a = ap.parse_args()
    dst = os.path.join(SUB, a.name)
    if os.path.exists(dst):
        print(f"[중단] 출력 폴더가 이미 있음 (덮어쓰지 않음): {dst}")
        return 2
    ok, why = gate_from_log(pd.read_csv(os.path.join(P.ROOT, "outputs", "experiment_log.csv")))
    print(f"[P1-SUB] 생성 기준: {why}")
    if not ok:
        print("[중단] [P1-SUB] 생성 기준을 못 넘음 → 만들지 않음")
        return 1
    with open(os.path.join(SUB, INPUTS["G2"], "forecast.csv"), "rb") as fh:
        got = hashlib.sha256(fh.read()).hexdigest().upper()
    if got != SRC_SHA256:
        print(f"[중단] {INPUTS['G2']}/forecast.csv 해시가 기록과 다름: {got}")
        return 1
    log = pd.read_csv(LOG, dtype=str, encoding="utf-8-sig")
    specs = {}
    for m in MODELS:
        with open(os.path.join(P.ROOT, "config", CONFIGS[m]), encoding="utf-8") as fh:
            specs[m] = json.load(fh)["cfg"]
        err = check_made(log, m, specs[m])
        if err:
            print(f"[중단] {err}")
            return 1
    frames, comps = {}, {}
    for m in MODELS:
        frames[m] = pd.read_csv(os.path.join(SUB, INPUTS[m], "forecast.csv"), dtype={"ts": str})
        comps[m] = pd.read_csv(os.path.join(SUB, INPUTS[m], "composition.csv"))
        if not comps[MODELS[0]].equals(comps[m]):
            print(f"[중단] {INPUTS[m]}의 구성이 {INPUTS[MODELS[0]]}와 다름")
            return 1
    try:
        out = average_forecasts(frames)
    except AssertionError as e:
        print(f"[중단] {e}")
        return 1
    sites = pd.read_csv(f"{P.RAW}/sites.csv")
    os.makedirs(dst, exist_ok=True)
    r = save_submission(dst, out, comps[MODELS[0]], sites)
    rc = 0 if r.ok and not check(dst) else 1
    cfg_log = {**specs["G2"], "blend": "P1"}
    with open(LOG, "a", newline="", encoding="utf-8-sig") as fh:
        csv.writer(fh).writerow([datetime.date.today().isoformat(), f"outputs/submissions/{a.name}/",
                                 f"[P1] {WEIGHT} × ({' + '.join(INPUTS[m] for m in MODELS)}) | cfg={json.dumps(cfg_log, ensure_ascii=False)} | "
                                 f"구성={INPUTS['G2']} composition 그대로 | 학습 없음 | 입력 시드 {SEEDS} 중앙값 | 생성만(미제출)", "NA", "통과" if rc == 0 else "실패"])
    print(f"{a.name}: 종료 코드 {rc}")
    return rc


if __name__ == "__main__":
    sys.exit(main())

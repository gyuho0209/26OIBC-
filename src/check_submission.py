"""제출 파일 검사 (저장된 파일 대상).

    python src/check_submission.py outputs/submissions/<name>

검사 내용은 validators.validate_submission (묶음 구성 + 예측) 과 같고, 여기서는 파일 단위 검사를 더한다:
  composition.csv 헤더 포함 254행, forecast.csv 헤더 포함 17,521행, ts를 문자열 그대로 읽어 타임존 표기 확인.
제출 파일을 만들 때는 train_final 이 저장 '전에' validators.save_submission 으로 같은 검사를 한다.
"""
from __future__ import annotations
import os, sys
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from validators import RAW, expected_ts, validate_submission, group_capacity, print_result  # noqa: F401 (expected_ts 재노출)


def check(sub_dir: str) -> list[str]:
    errs: list[str] = []
    sites = pd.read_csv(f"{RAW}/sites.csv")
    cp, fp = os.path.join(sub_dir, "composition.csv"), os.path.join(sub_dir, "forecast.csv")
    for p, n in ((cp, 254), (fp, 17_521)):
        if not os.path.exists(p):
            return [f"{os.path.basename(p)} 없음"]
        with open(p, encoding="utf-8") as f:
            k = sum(1 for _ in f)
        if k != n:
            errs.append(f"{os.path.basename(p)} 행 수 {k:,} (기대 {n:,}, 헤더 포함)")
    c = pd.read_csv(cp)
    fc = pd.read_csv(fp, dtype={"ts": str})
    res = validate_submission(fc, c, sites)
    print_result(res, f"파일 검사 {sub_dir}")
    if not res.errors and list(c.columns) == ["site_id", "group"]:
        cap = group_capacity(c, sites)
        print("묶음 설비용량(kW):", {g: round(float(v), 1) for g, v in cap.items()},
              "| 발전소 수:", c.group.value_counts().sort_index().to_dict())
        print("예측 합계(MWh):", (pd.to_numeric(fc.forecast_kwh).groupby(fc.group).sum() / 1e3).round(1).to_dict())
    return errs + res.errors


def main() -> int:
    if len(sys.argv) != 2:
        print(__doc__)
        return 2
    errs = check(sys.argv[1])
    if errs:
        print("[FAIL] 검사 실패")
        for e in errs:
            print("  -", e)
        return 1
    print("[OK] 검사 통과")
    return 0


if __name__ == "__main__":
    sys.exit(main())

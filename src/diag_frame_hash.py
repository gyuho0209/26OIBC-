"""진단 (학습 없음, 읽기 전용): train_final 경로의 학습·추론 입력이 바이트 단위로 같은지 확인. 값은 출력하지 않고 해시만 저장한다.

    python src/diag_frame_hash.py make <cfg 경로> <출력 json>    # train_final.main()을 그대로 돌리되 학습 직전에 멈추고 해시 저장
    python src/diag_frame_hash.py same <a.json> <b.json>         # 두 해시가 완전히 같은지 (옵션 꺼짐 = 기존과 같음)
    python src/diag_frame_hash.py prefix <기준.json> <후보.json>  # 후보가 기준의 입력을 그대로 두고 열만 더했는지 (F1 대 cs)

make: pipeline.train_predict 자리에서 멈춘다 → 모델 학습·제출 폴더 생성·submission_log 기록이 없다. 가용성 보고서도 저장하지 않는다.
저장 항목: 학습·추론 행렬(train_predict에 들어가는 float32 값, 열별 SHA256), 프레임 4개(TR·PR의 round 17·10, 전체 열), 목표 y, 가중치, 학습 행 수.
같은 cfg로 코드 수정 전후를 비교한다. 종료 코드: 0 = 같음, 1 = 다름.
"""
from __future__ import annotations
import hashlib, json, os, sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pipeline as P

FRAMES = ("TR17", "TR10", "PR17", "PR10")


def sha_col(s: pd.Series) -> str:
    if pd.api.types.is_datetime64_any_dtype(s):
        b = s.astype("int64").to_numpy().tobytes()
    elif pd.api.types.is_numeric_dtype(s) or pd.api.types.is_bool_dtype(s):
        b = s.to_numpy().tobytes()
    else:
        b = "\n".join(s.astype(str)).encode("utf-8")
    return hashlib.sha256(b).hexdigest()


def sha_frame(d: pd.DataFrame) -> dict:
    return {"columns": list(d.columns), "dtypes": [str(t) for t in d.dtypes], "n": len(d), "sha": {c: sha_col(d[c]) for c in d.columns}}


def make(cfg_path: str, out: str) -> int:
    import train_final as TF
    os.chdir(P.ROOT)
    orig_av = TF.availability

    def capture(cfg, TR, PR, mask, smp, return_models=False):
        feats = P.feats_for(cfg)
        tr, pr = P.frame_pairs(cfg, TR, PR)[0]
        x = tr[mask]
        w = P.train_weights(x, cfg, smp)
        man = {"cfg": {k: v for k, v in cfg.items() if k not in ("extra_src", "extra_kind", "extra")}, "feats": feats,
               "train_matrix": sha_frame(x[feats].astype("float32")), "pred_matrix": sha_frame(pr[feats].astype("float32")),
               "y": hashlib.sha256(x.y.to_numpy().tobytes()).hexdigest(), "w": hashlib.sha256(np.asarray(w).tobytes()).hexdigest(),
               "TR17": sha_frame(TR[17]), "TR10": sha_frame(TR[10]), "PR17": sha_frame(PR[17]), "PR10": sha_frame(PR[10]),
               "mask": int(mask.sum())}
        with open(out, "w", encoding="utf-8") as fh:
            json.dump(man, fh)
        print(f"해시 저장: 피처 {len(feats)}개, 학습 {man['train_matrix']['n']:,}행, 추론 {man['pred_matrix']['n']:,}행", flush=True)
        sys.exit(0)

    P.train_predict = capture                        # 학습하지 않는다
    TF.availability = lambda cfg, TR, PR, mask, **kw: orig_av(cfg, TR, PR, mask, out=None)   # 보고서를 저장하지 않는다
    sys.argv = ["train_final.py", "--name", "__hash_test__", "--cfg", cfg_path,
                "--composition", "data/processed/composition_mirror.csv", "--seeds", "7"]
    try:
        TF.main()
    except SystemExit as e:
        return int(e.code or 0)
    print("[오류] train_predict 앞에서 멈추지 않음")
    return 1


def load(p: str) -> dict:
    with open(p, encoding="utf-8") as fh:
        return json.load(fh)


def same(pa: str, pb: str) -> int:
    a, b = load(pa), load(pb)
    bad = [k for k in sorted(set(a) | set(b)) if a.get(k) != b.get(k)]
    n = sum(len(a[k]["sha"]) for k in ("train_matrix", "pred_matrix", *FRAMES))
    print(f"비교한 열 해시 {n}개, 다른 항목: {bad if bad else '없음'}")
    for k in bad:
        if isinstance(a.get(k), dict) and "sha" in a[k]:
            cols = [c for c in a[k]["sha"] if a[k]["sha"].get(c) != b[k]["sha"].get(c)]
            print(f"  {k}: 값이 다른 열 {len(cols)}개 {cols[:10]}")
    return 1 if bad else 0


def prefix(pa: str, pb: str) -> int:
    a, b = load(pa), load(pb)
    n = len(a["feats"])
    rows = {"피처 앞부분 같음": b["feats"][:n] == a["feats"], "y·w·학습 행 수 같음": all(a[k] == b[k] for k in ("y", "w", "mask"))}
    for k in ("train_matrix", "pred_matrix", *FRAMES):
        rows[f"{k} 기준 열 값 같음"] = all(b[k]["sha"].get(c) == v for c, v in a[k]["sha"].items()) and a[k]["n"] == b[k]["n"]
        m = len(a[k]["columns"])
        rows[f"{k} 기준 열 순서·dtype 같음"] = b[k]["columns"][:m] == a[k]["columns"] and b[k]["dtypes"][:m] == a[k]["dtypes"]
    for k, v in rows.items():
        print(f"  {k}: {v}")
    print(f"피처 {n}개 → {len(b['feats'])}개, 더해진 피처 {len(b['feats']) - n}개")
    return 0 if all(rows.values()) else 1


def main() -> int:
    if len(sys.argv) != 4 or sys.argv[1] not in ("make", "same", "prefix"):
        print(__doc__)
        return 2
    return {"make": make, "same": same, "prefix": prefix}[sys.argv[1]](sys.argv[2], sys.argv[3])


if __name__ == "__main__":
    sys.exit(main())

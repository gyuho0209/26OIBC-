"""[P11] 신경망(torch 2.15.0 CPU MLP)을 세 번째 학습기로 더한 (학생 + CatBoost + N) ÷ 3 결합, 그 뒤 DG. 비교 기준은 P8+DG.
규칙: CLAUDE.md [P11-SCREEN]·[P11]·[P11-SUB]·[P11-LB] (2026-11-07 12:25 실행 전 고정, 커밋 aef34b6). 설계·계산 순서: 그 커밋의 docs/PLAN_p11_20261107.md.

    python src/cv3_p11.py --synthetic                         # 합성 시험 ⓪ (자료 없음, 구현 첫 단계)
    python src/cv3_p11.py --run --no-other-training           # 사전 확인 → 1단계(시드 2024, 결정성 확인, 31337, 1234) → 선별 보고 → 통과 + 사전 승인 표시면 2단계 9회 → 판정 v2 보고 (기록 없음)
    python src/cv3_p11.py --run --no-other-training --resume  # 저장된 시드는 읽어서 쓰고 남은 것만 학습 (사전 확인은 다시 함)
    python src/cv3_p11.py --screen-report [--log]             # 저장본으로 선별 보고 (--log: 1단계에서 닫을 때 experiment_log memo)
    python src/cv3_p11.py --report-only [--log]               # 저장본으로 판정 v2 보고 (--log: cv3p11:P11:<세트>:<fold>, memo:신경망 P11 판정)
    python src/cv3_p11.py --check-only                        # 규칙 문구·고정값·버전만 확인 (학습 없음)

N: G2와 같은 163열·cs 목표·가중치·학습 행·mirror·시드 세트. pipeline.train_predict 안 fit만 hook으로 바꾼다(pipeline.py는 고치지 않는다).
  홀드아웃 = 학습 행 중 대상일이 학습 구간 마지막 61일인 행, 적합 행 = 학습 행 − 홀드아웃. 검증 fold는 쓰지 않는다.
  A단계: 적합 행으로 학습, 에폭마다 홀드아웃 가중 L1(Σ w|r̂ − r| ÷ Σ w), 최솟값이 6에폭 연속 줄지 않거나 60에폭이면 멈춤, E* = 최솟값 에폭(같으면 앞).
  B단계: 같은 시드로 처음부터 학습 행 전체로 정확히 E*에폭. 예측은 B단계 모델.
  전처리 통계는 그 단계 갱신 행으로만(A = 적합 행, B = 학습 행 전체): 중앙값 채우기 + 결측 표시 열, 평균·표준편차 표준화, ±10 자르기.
  구조 256·256·128 ReLU, 드롭아웃 0.1(첫째·둘째 은닉층 뒤), 선형 출력(편향 = 갱신 행 r의 가중 중앙값). 손실 배치 평균 w_n × |r̂ − r|, w_n = w ÷ 갱신 행 w 평균.
  AdamW 1e-3·weight_decay 1e-4, 배치 2,048, float32. 스레드 8·interop 1, 결정적 연산, DataLoader num_workers 0, 시드 고정 Generator.
피처 생성 시각·원천 종류: G2와 같다(입력 163열, 예보 열 D-1 10·17시 발행, 태양 계산 수식, 달력 ts, G1·G2 열 −665분, F1 열은 src/cv3_fx.py 머리말).
  평가 구간 실적·SMP는 읽지 않는다. 사전학습 가중치는 없다(무작위 초기화).
torch는 함수 안에서 불러온다(torch가 없는 제출 경로·selftest가 그대로 돌게, requirements.txt 밖).
구조·학습 설정·비율·시드·문턱을 바꾸는 명령줄 인자는 없다. 제출 파일은 만들지 않는다.
--no-other-training: 다른 세션의 학습이 없음을 세션 목록과 실행 중인 python 프로세스로 확인했다는 표시. 없으면 학습하지 않는다.
학습 중: 15초마다 전원을 확인하고, 끊기면 종료 코드 3으로 끝낸다. 끝난 시드 저장본은 남는다 (--resume).
저장 (덮어쓰지 않음): data/processed/cv3_seedpred_E4csF1G2nn_<세트>_<fold>[_seed<시드>][_rep].parquet·.json,
  outputs/p11_synthetic.txt, p11_fold_times.csv, p11_screen.txt, p11_report.txt, p11_status.txt, p11_run.log, p11_availability_report.csv.
"""
from __future__ import annotations
import argparse, datetime, gc, json, math, os, subprocess, sys, time, traceback, warnings
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pipeline as P
from scoring import k_of, PENALTY_RATE, settle
from validate import OUTD, aggregate, log_experiment
from cv3 import FOLDS, E4, model_fold
from cv3_seedsets import SETS, fmt, load_saved, pred_path
from cv3_blend_seedsets import on_ac_power, power_str
from cv3_bc import bundles, day_w
from cv3_dg import years
from cv3_fx import (FX_FEATS, RUN_SETS, JUDGE, CAP_TIER, BANDS, REF_FROM, REF_TO, REPRO_LOG, REPRO_REF_M, TRAIN_END, EXIT_WARN,
                    Tee, append_csv, attach_fx, dg_params, make_cfg as fx_make_cfg, start_watchdog)
from cv3_g2 import plan_regions
from cv3_p2 import dg_apply
import cv3_p3 as C3
from cv3_p3 import FEATS_SHA, N_G2, feats_sha, meta_path, rho_mid, repro_result
import cv3_p5 as Q5
from cv3_p6 import sub_threshold, sub_gate, remaining_submissions
import cv3_p8 as Q8
import cv3_p9 as Q9
from rejudge_tiers import v2_stats, tier_v2, check_log
from validators import print_result
from gfs_features import G2_REGIONS, G2_FEATS, GFS_SRC_MIN, MANIFEST_SHA256, add_g2_to_cfg, add_to_cfg, check_regions, manifest_sha

M_ = 1e6
G2_TAG = "E4csF1G2"                   # cv3g2 저장 예측 (참고 x)
CB_TAG = C3.TAG                       # cv3p3 CatBoost 저장 예측 "E4csF1G2cb" (새 학습 없음)
ST_TAG = Q8.TAG                       # cv3_p8 학생 저장 예측 "E4csF1G2ds" (새 학습 없음)
TAG = "E4csF1G2nn"                    # 신경망 저장 예측
TORCH_VER = "2.15.0"
NN = {"hidden": (256, 256, 128), "dropout": 0.1, "lr": 1e-3, "weight_decay": 1e-4, "batch": 2048, "max_epochs": 60, "patience": 6,
      "clip_z": 10.0, "std_floor": 1e-12, "holdout_days": 61, "threads": 8, "interop": 1}      # [P11-SCREEN] 고정
RULE_KEY = "[P11-SCREEN] 신경망 3번째 학습기 1단계 선별 (2026-11-07 12:25 실행 전 고정"
RULE_KEY2 = "[P11] 신경망 3번째 학습기 결합 판정 (2026-11-07 12:25 실행 전 고정"
RULE_COMMIT = "aef34b6"
ARCH_TEXT = "구조: 은닉층 256·256·128, ReLU, 드롭아웃 0.1(첫째·둘째 은닉층 뒤), 선형 출력 1개(출력 편향 = 그 단계 갱신 행 r의 가중 중앙값)"
TRAIN_TEXT = "학습: AdamW 학습률 1e-3·weight_decay 1e-4, 배치 2,048, A단계 최대 60에폭·인내 6, float32"
STAGE_TEXT = "B단계(다시 학습): 같은 시드로 처음부터 학습 행 전체로 정확히 E*에폭 학습하고, 예측에는 B단계 모델을 쓴다"
DET_TEXT = "결정성: torch 스레드 8·interop 1, 결정적 연산 켬, DataLoader num_workers 0, 섞기는 시드 고정 Generator(RandomSampler + BatchSampler)"
SCREEN_TEXT = "선별 문턱: fold3·S1 P11+DG의 P8+DG 대비 ΔW < −0.3M일 때만 2단계로 간다"
STAGE2_TEXT = "(→ 2026-11-07 사용자 사전 승인: 1단계가 문턱을 통과하면 승인 없이 2단계를 이어서 실행하고 판정까지 기록한다"
SCREEN_THR = -300_000.0               # 원. 미만(<)이면 통과, −300,000원 정확히는 불통과
SCREEN_SET, SCREEN_FOLD = "S1", "fold3"
REP_SEED = 2024                       # 결정성 확인 시드 (1단계)
STAGE2_CELLS = [("S2", "fold3"), ("S1", "fold2"), ("S2", "fold2")]
P8_MEAN_M = 129.459
G2_CHECK_SEED = 2024
MEMO = "memo:신경망 P11 판정"
MEMO_SCREEN = "memo:신경망 P11 선별 판정"
PRED_CHUNK = 262_144                  # 예측·홀드아웃 평가 묶음 크기 (값에 영향 없음, 메모리용)

TIMES = f"{OUTD}/p11_fold_times.csv"
SYN_OUT = f"{OUTD}/p11_synthetic.txt"
SCREEN_OUT = f"{OUTD}/p11_screen.txt"
REPORT_OUT = f"{OUTD}/p11_report.txt"
STATUS = f"{OUTD}/p11_status.txt"
AV_REPORT = f"{OUTD}/p11_availability_report.csv"
RUNLOG = f"{OUTD}/p11_run.log"
LAST = ["시작 전"]
_INTEROP = []


def done(stage: str) -> None:
    LAST[0] = stage
    print(f"[단계 완료] {stage}", flush=True)


def status(msg: str) -> None:
    with open(STATUS, "a", encoding="utf-8") as fh:
        fh.write(f"{datetime.datetime.now():%Y-%m-%d %H:%M:%S} | {msg} | 마지막으로 끝난 단계: {LAST[0]}\n")


def power_ok() -> bool:
    ok = on_ac_power() is True
    if not ok:
        status(f"중단: 학습 중 전원 끊김 ({power_str()})")
        print(f"\n[중단] 학습 중 전원 끊김 ({power_str()}) → 종료. 끝난 시드 저장본은 남음, --resume으로 이어서 가능", flush=True)
    return ok


def fold_of(name: str) -> tuple:
    return next(x for x in FOLDS if x[0] == name)


def seed_path(s: str, fold: str, seed: int, rep: bool = False) -> str:
    return f"{P.PROC}/cv3_seedpred_{TAG}_{s}_{fold}_seed{seed}{'_rep' if rep else ''}.parquet"


# ---------------------------------------------------------------- 판정에 쓰는 수식 (이 함수들로만 계산한다)
def screen_pass(dw: float) -> bool:
    """[P11-SCREEN] ΔW(원, P8+DG 대비) < −300,000원이면 통과. −300,000원 정확히는 불통과."""
    return bool(dw < SCREEN_THR)


def blend3(S: np.ndarray, C: np.ndarray, N: np.ndarray) -> np.ndarray:
    """B = (S + C + N) ÷ 3. 모양 차이·NaN은 코드 오류로 본다."""
    S, C, N = (np.asarray(v, dtype="float64") for v in (S, C, N))
    if not (S.shape == C.shape == N.shape) or any(np.isnan(v).any() for v in (S, C, N)):
        raise ValueError(f"결합 입력 이상: 모양 {S.shape}, {C.shape}, {N.shape}")
    return (S + C + N) / 3.0


def expected_q(x: float, rho: float) -> float:
    """1/3 결합 예상 비율 q = √((4 + x² + 4ρx) ÷ 9). P11 = 2/3 × P8 + 1/3 × N, x = W_N ÷ W_P8 (정규 근사, 참고 출력)."""
    return math.sqrt((4.0 + x * x + 4.0 * rho * x) / 9.0)


# ---------------------------------------------------------------- 홀드아웃·전처리 (numpy만, torch 없이 시험 가능)
def holdout_split(ts_rows: pd.Series, expect_last: datetime.date) -> tuple[np.ndarray, str]:
    """학습 행의 대상일(ts − 1시간의 날짜)로 마지막 61일 홀드아웃을 나눈다. 반환 (홀드아웃 마스크, 설명).
    마지막 날 ≠ expect_last, 홀드아웃 대상일이 61개 연속이 아님, 적합 행이 없음이면 AssertionError."""
    td = pd.to_datetime(P.target_date(pd.Series(ts_rows).reset_index(drop=True))).to_numpy()
    last = pd.Timestamp(td.max()).date()
    if last != expect_last:
        raise AssertionError(f"[P11] 학습 행 마지막 대상일 {last} ≠ 학습 구간 마지막 대상일 {expect_last}")
    first = last - datetime.timedelta(days=NN["holdout_days"] - 1)
    hold = td >= np.datetime64(first)
    days = np.unique(td[hold])
    want = np.arange(np.datetime64(first), np.datetime64(last) + np.timedelta64(1, "D"), dtype="datetime64[D]")
    if len(days) != NN["holdout_days"] or not np.array_equal(days.astype("datetime64[D]"), want):
        raise AssertionError(f"[P11] 홀드아웃 대상일이 {NN['holdout_days']}개 연속이 아님 ({len(days)}개)")
    if hold.all() or not hold.any():
        raise AssertionError("[P11] 적합 행 또는 홀드아웃 행이 없음")
    return hold, f"홀드아웃 대상일 {first}~{last} ({len(days)}일, {int(hold.sum()):,}행), 적합 {int((~hold).sum()):,}행"


class Prep:
    """그 단계 갱신 행(통계 행)으로만 정한 결측 채우기·결측 표시 열·표준화. transform은 다른 행에도 같은 통계를 쓴다."""

    def __init__(self, med, mean, std, ind, n_rows: int):
        self.med, self.mean, self.std, self.ind, self.n_rows = med, mean, std, ind, n_rows

    @classmethod
    def fit(cls, X: np.ndarray) -> "Prep":
        X = np.asarray(X, dtype="float32")
        nan = np.isnan(X)
        ind = np.flatnonzero(nan.any(axis=0))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)          # 모두 NaN인 열의 nanmedian 경고 → 아래에서 0으로
            med = np.nanmedian(X, axis=0).astype("float64")
        med = np.where(np.isnan(med), 0.0, med)
        Xf = np.where(nan, med.astype("float32"), X)
        mean = Xf.mean(axis=0, dtype="float64")
        std = Xf.std(axis=0, dtype="float64")
        std = np.where(std <= NN["std_floor"], 1.0, std)
        return cls(med, mean, std, ind, len(X))

    def transform(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype="float32")
        nan = np.isnan(X)
        Xf = np.where(nan, self.med.astype("float32"), X)
        z = np.clip((Xf - self.mean.astype("float32")) / self.std.astype("float32"), -NN["clip_z"], NN["clip_z"])
        return np.ascontiguousarray(np.hstack([z, nan[:, self.ind].astype("float32")]), dtype="float32")

    def other_nan(self, X: np.ndarray) -> int:
        """통계 행에는 NaN이 없고 이 행들에만 NaN이 있는 열 수 (표시 열 없이 채우기만 한 열)."""
        cols = np.flatnonzero(np.isnan(np.asarray(X, dtype="float32")).any(axis=0))
        return int(len(np.setdiff1d(cols, self.ind)))

    def sha(self) -> str:
        import hashlib
        h = hashlib.sha256()
        for a in (self.med, self.mean, self.std, self.ind.astype("int64")):
            h.update(np.ascontiguousarray(a).tobytes())
        return h.hexdigest()


def es_step(state: dict, ep: int, loss: float) -> bool:
    """조기 종료 상태 갱신. 최솟값이 줄면(엄격히 작으면) 최솟값 에폭을 바꾼다(같으면 앞 에폭). 멈출 때 True."""
    if loss < state.get("best", math.inf):
        state["best"], state["best_ep"] = float(loss), ep
    return ep - state.get("best_ep", 0) >= NN["patience"] or ep >= state.get("max_epochs", NN["max_epochs"])


# ---------------------------------------------------------------- torch
def load_torch():
    try:
        import torch
    except ImportError as e:
        sys.exit(f"[사전 확인 실패] torch를 불러올 수 없음 ({e}). docs/PLAN_p11_20261107.md 13장의 버전을 설치한다")
    return torch


def torch_setup(torch) -> str:
    """스레드 8·interop 1·결정적 연산. interop은 프로세스에서 한 번만 정할 수 있다. 다르면 AssertionError."""
    torch.set_num_threads(NN["threads"])
    if not _INTEROP:
        try:
            torch.set_num_interop_threads(NN["interop"])
        except RuntimeError:
            pass
        _INTEROP.append(True)
    torch.use_deterministic_algorithms(True)
    got = (torch.get_num_threads(), torch.get_num_interop_threads(), torch.are_deterministic_algorithms_enabled())
    if got != (NN["threads"], NN["interop"], True):
        raise AssertionError(f"[P11] torch 스레드·결정성 설정이 다름: {got}")
    return f"스레드 {got[0]}, interop {got[1]}, 결정적 연산 {got[2]}"


def check_torch(torch) -> str:
    if torch.__version__.split("+")[0] != TORCH_VER or torch.version.cuda is not None:
        sys.exit(f"[사전 확인 실패] torch 버전·빌드가 규칙과 다름: {torch.__version__}, cuda {torch.version.cuda}")
    with open(os.path.join(P.ROOT, "requirements.txt"), encoding="utf-8") as fh:
        if any(l.split("#")[0].strip().lower().startswith("torch") for l in fh):
            sys.exit("[사전 확인 실패] torch가 requirements.txt에 있음 (규칙: requirements.txt 밖)")
    return f"torch {torch.__version__} (CPU 빌드, requirements.txt 밖), {torch_setup(torch)}"


def build_mlp(torch, n_in: int, bias0: float):
    nn = torch.nn
    h1, h2, h3 = NN["hidden"]
    m = nn.Sequential(nn.Linear(n_in, h1), nn.ReLU(), nn.Dropout(NN["dropout"]),
                      nn.Linear(h1, h2), nn.ReLU(), nn.Dropout(NN["dropout"]),
                      nn.Linear(h2, h3), nn.ReLU(), nn.Linear(h3, 1))
    with torch.no_grad():
        m[-1].bias.fill_(float(bias0))
    return m


def batch_loss(torch, out, r, wn):
    """배치 평균 w_n × |r̂ − r| (w_n은 갱신 행 평균 1로 정규화한 가중치)."""
    return (wn * (out - r).abs()).mean()


def forward_np(torch, model, Xt: np.ndarray) -> np.ndarray:
    model.eval()
    out = np.empty(len(Xt), dtype="float64")
    with torch.no_grad():
        for i in range(0, len(Xt), PRED_CHUNK):
            out[i:i + PRED_CHUNK] = model(torch.from_numpy(Xt[i:i + PRED_CHUNK])).squeeze(1).double().numpy()
    return out


def train_stage(torch, Xt: np.ndarray, r: np.ndarray, w: np.ndarray, seed: int, n_epochs: int, hold=None, verbose: str = "") -> tuple:
    """한 단계 학습. hold = (X홀드아웃, r, w)면 A단계(조기 종료), None이면 B단계(정확히 n_epochs). 반환 (모델, 정보)."""
    from torch.utils.data import BatchSampler, DataLoader, Dataset, RandomSampler
    r = np.asarray(r, dtype="float64")
    w = np.asarray(w, dtype="float64")
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    model = build_mlp(torch, Xt.shape[1], Q9.weighted_median(r, w))
    X_ = torch.from_numpy(np.ascontiguousarray(Xt, dtype="float32"))
    r_ = torch.from_numpy(r.astype("float32"))
    w_ = torch.from_numpy((w / w.mean()).astype("float32"))

    class Rows(Dataset):
        def __len__(self):
            return len(r_)

        def __getitem__(self, idx):
            i = torch.as_tensor(idx, dtype=torch.long)
            return X_[i], r_[i], w_[i]
    ds = Rows()
    dl = DataLoader(ds, sampler=BatchSampler(RandomSampler(ds, generator=gen), batch_size=NN["batch"], drop_last=False), batch_size=None, num_workers=0)
    opt = torch.optim.AdamW(model.parameters(), lr=NN["lr"], weight_decay=NN["weight_decay"])
    st = {"max_epochs": n_epochs}
    hist = []
    for ep in range(1, n_epochs + 1):
        t0 = time.time()
        model.train()
        tot, n = 0.0, 0
        for xb, rb, wb in dl:
            opt.zero_grad(set_to_none=True)
            loss = batch_loss(torch, model(xb).squeeze(1), rb, wb)
            loss.backward()
            opt.step()
            tot += float(loss.detach()) * len(rb)
            n += len(rb)
        rec = {"ep": ep, "train": tot / n, "sec": round(time.time() - t0, 2)}
        if hold is not None:
            ph = forward_np(torch, model, hold[0])
            hl = float(np.sum(hold[2] * np.abs(ph - hold[1])) / np.sum(hold[2]))
            rec["hold"] = hl
            stop = es_step(st, ep, hl)
            hist.append(rec)
            if verbose:
                print(f"    {verbose} A {ep:2d}에폭: 홀드아웃 {hl:.6f} (최소 {st['best']:.6f} @{st['best_ep']}), 학습 {rec['train']:.6f}, {rec['sec']:.1f}초", flush=True)
            if stop:
                break
        else:
            hist.append(rec)
    info = {"epochs_run": len(hist), "hist": hist, "sec": round(sum(h["sec"] for h in hist), 1)}
    if hold is not None:
        info["best_epoch"], info["best_hold"] = st["best_ep"], st["best"]
    return model, info


class NNModel:
    """B단계 전처리 + MLP. predict(X) = r̂ (cs 비율). pipeline.train_predict가 clip(r̂ × d, 0, 1.2) × 설비용량으로 바꾼다."""

    def __init__(self, torch, model, prep: Prep):
        self.torch, self.model, self.prep = torch, model, prep
        self.other_nan = 0

    def predict(self, X) -> np.ndarray:
        Xn = X.to_numpy(dtype="float32") if hasattr(X, "to_numpy") else np.asarray(X, dtype="float32")
        self.other_nan = max(self.other_nan, self.prep.other_nan(Xn))
        out = np.empty(len(Xn), dtype="float64")
        for i in range(0, len(Xn), PRED_CHUNK):
            out[i:i + PRED_CHUNK] = forward_np(self.torch, self.model, self.prep.transform(Xn[i:i + PRED_CHUNK]))
        return out


def fit_nn(torch, X: np.ndarray, r: np.ndarray, w: np.ndarray, seed: int, hold: np.ndarray, max_epochs: int | None = None,
           verbose: str = "") -> tuple:
    """A단계(적합 행, 홀드아웃 조기 종료) → E* → B단계(학습 행 전체, E*에폭). max_epochs는 합성 시험 전용(실제 경로는 넘기지 않는다)."""
    X = np.asarray(X, dtype="float32")
    r, w, hold = np.asarray(r, dtype="float64"), np.asarray(w, dtype="float64"), np.asarray(hold, dtype=bool)
    fitm = ~hold
    pA = Prep.fit(X[fitm])
    if pA.n_rows != int(fitm.sum()):
        raise AssertionError("[P11] A단계 통계 행 수 ≠ 적합 행 수")
    XA, XH = pA.transform(X[fitm]), pA.transform(X[hold])
    mA, iA = train_stage(torch, XA, r[fitm], w[fitm], seed, max_epochs or NN["max_epochs"], hold=(XH, r[hold], w[hold]), verbose=verbose)
    E = int(iA["best_epoch"])
    nanA = pA.other_nan(X[hold])
    del XA, XH, mA
    gc.collect()
    pB = Prep.fit(X)
    if pB.n_rows != len(X):
        raise AssertionError("[P11] B단계 통계 행 수 ≠ 학습 행 수")
    XB = pB.transform(X)
    mB, iB = train_stage(torch, XB, r, w, seed, E, hold=None)
    del XB
    info = {"E_star": E, "A_epochs_run": iA["epochs_run"], "A_best_hold": iA["best_hold"], "A_sec": iA["sec"], "B_sec": iB["sec"],
            "A_hold_curve": [round(h["hold"], 6) for h in iA["hist"]], "A_sec_per_epoch": round(iA["sec"] / max(iA["epochs_run"], 1), 2),
            "B_sec_per_epoch": round(iB["sec"] / max(E, 1), 2), "n_in_A": XA_cols(pA, X), "n_in_B": XA_cols(pB, X), "ind_cols_B": int(len(pB.ind)),
            "ind_cols_A": int(len(pA.ind)), "hold_only_nan_cols_A": nanA, "prep_sha_B": pB.sha(), "fit_rows": int(fitm.sum()), "train_rows": len(X)}
    return NNModel(torch, mB, pB), info


def XA_cols(p: Prep, X: np.ndarray) -> int:
    return int(X.shape[1] + len(p.ind))


def train_predict_nn(cfg: dict, TR: dict, PR: dict, tr_mask: np.ndarray, smp: pd.Series, seed: int, expect_last: datetime.date,
                     verbose: str = "", max_epochs: int | None = None) -> tuple:
    """pipeline.train_predict를 그대로 부르고 그 안의 fit만 fit_nn으로 바꾼다(학습 뒤 원래 fit으로 되돌린다, 예외가 나도).
    반환 (예측, 모델, 피처, 정보). max_epochs는 selftest 전용."""
    torch = load_torch()
    info = {"torch_setup": torch_setup(torch), "fit": 0.0, "predict": 0.0}
    ts_all = TR[17].ts.reset_index(drop=True)

    class Timed:
        def __init__(self, m):
            self.m = m

        def predict(self, X):
            t0 = time.time()
            p = self.m.predict(X)
            info["predict"] += time.time() - t0
            return p

    def hook(X, y, w=None, objective="l1", params=None, n_rounds=P.N_ROUNDS):
        if objective != "l1" or (params or {}).get("seed") != seed or w is None:
            raise ValueError(f"[P11] G2 경로가 아님: objective {objective}, params {params}")
        idx = X.index.to_numpy()
        if not np.array_equal(idx, np.flatnonzero(tr_mask)):
            raise AssertionError("[P11] X.index ≠ 학습 행 위치 (행 순서가 바뀜)")
        hold, txt = holdout_split(ts_all.iloc[idx], expect_last)
        info["holdout"] = txt
        t0 = time.time()
        m, fi = fit_nn(torch, X.to_numpy(dtype="float32"), y, w, seed, hold, max_epochs=max_epochs, verbose=verbose)
        info["fit"] += time.time() - t0
        info.update(fi)
        return Timed(m)

    orig = P.fit
    P.fit = hook
    try:
        p, models, feats = P.train_predict({**cfg, "params": {"seed": seed}}, TR, PR, tr_mask, smp, return_models=True)
    finally:
        P.fit = orig
    if len(models) != 1:
        raise ValueError(f"mode both가 아니라 모델이 {len(models)}개")
    info["pred_only_nan_cols"] = models[0].m.other_nan
    return p, models[0].m, feats, info


# ---------------------------------------------------------------- 합성 시험 ⓪ (구현 첫 단계, 자료 없음)
def synthetic_check() -> list[str]:
    torch = load_torch()
    torch_setup(torch)
    out = []
    rng = np.random.default_rng(5)
    # (가) 손실: 가중치 2배 행의 기울기가 같은 오차에서 정확히 2배, 나머지는 그대로
    n = 64
    o = torch.tensor(rng.normal(size=n), dtype=torch.float32, requires_grad=True)
    rr = torch.tensor(rng.normal(size=n), dtype=torch.float32)
    wn = torch.tensor(rng.uniform(0.5, 2.0, n), dtype=torch.float32)
    dbl = torch.tensor(rng.uniform(size=n) < 0.3)
    g = []
    for wv in (wn, torch.where(dbl, 2.0 * wn, wn)):
        o.grad = None
        batch_loss(torch, o, rr, wv).backward()
        g.append(o.grad.clone())
    assert torch.equal(g[1][dbl], 2.0 * g[0][dbl]) and torch.equal(g[1][~dbl], g[0][~dbl]), "가중치 2배 행의 기울기가 2배가 아님"
    assert torch.allclose(g[0], wn * torch.sign(o.detach() - rr) / n), "기울기 ≠ w_n × sign(e) ÷ 배치"
    out.append(f"(가) 손실 기울기: 가중치 2배 행 {int(dbl.sum())}개 정확히 2배, 나머지 그대로, = w_n × sign(e) ÷ 배치 크기")
    # 합성 자료 (NaN 포함)
    n = 2000
    X = rng.normal(size=(n, 5)).astype("float32")
    X[rng.uniform(size=n) < 0.1, 1] = np.nan
    X[:, 4] = 3.0                                           # 표준편차 0 열
    r = np.clip(0.5 + 0.3 * np.nan_to_num(X[:, 0]) - 0.2 * np.nan_to_num(X[:, 1]) + rng.normal(0, 0.05, n), 0, 3)
    w = rng.uniform(1.0, 5.0, n)
    hold = np.arange(n) >= 1500

    def run(seed, wv=w):
        m, info = fit_nn(torch, X, r, wv, seed, hold, max_epochs=4)
        return m.predict(X), info
    p1, i1 = run(7)
    p2, i2 = run(7)
    p3, _ = run(8)
    assert p1.tobytes() == p2.tobytes() and i1["A_hold_curve"] == i2["A_hold_curve"], "같은 시드 2회 예측이 다름"
    assert p1.tobytes() != p3.tobytes(), "다른 시드인데 예측이 같음"
    out.append(f"(나) 결정성: 같은 시드 2회 예측 바이트 같음(A·B단계, E* {i1['E_star']}), 다른 시드는 다름")
    p4, _ = run(7, 2.0 * w)
    assert p4.tobytes() == p1.tobytes(), "모든 가중치 2배인데 결과가 달라짐 (평균 1 정규화)"
    out.append("(다) 모든 가중치 2배: 평균 1 정규화로 예측 바이트 같음")
    # (라) 조기 종료: 정해 둔 손실 순서
    seq = [5.0, 4.0, 3.0, 3.0, 3.5, 4.0, 4.0, 4.0, 4.0, 4.0, 1.0]
    st, stop_at = {"max_epochs": 60}, None
    for ep, v in enumerate(seq, 1):
        if es_step(st, ep, v):
            stop_at = ep
            break
    assert (stop_at, st["best_ep"]) == (9, 3), f"조기 종료 (멈춘 에폭, E*) = ({stop_at}, {st['best_ep']}) ≠ (9, 3)"
    st2 = {"max_epochs": 4}
    assert [es_step(st2, e, 10.0 - e) for e in (1, 2, 3, 4)] == [False, False, False, True] and st2["best_ep"] == 4, "최대 에폭"
    assert i1["A_epochs_run"] <= 4 and 1 <= i1["E_star"] <= i1["A_epochs_run"], "A단계 에폭 수"
    out.append("(라) 조기 종료: 손실 5,4,3,3,3.5,4,… → 6에폭 연속 개선 없음으로 9에폭에 멈춤, E* = 3(같은 값이면 앞), 최대 에폭에서 멈춤")
    return out


# ---------------------------------------------------------------- 사전 확인
def check_rule() -> None:
    with open(os.path.join(P.ROOT, "CLAUDE.md"), encoding="utf-8") as fh:
        text = fh.read()
    for key in (RULE_KEY, RULE_KEY2, ARCH_TEXT, TRAIN_TEXT, STAGE_TEXT, DET_TEXT, SCREEN_TEXT):
        if key not in text:
            sys.exit(f"[사전 확인 실패] CLAUDE.md 문구가 코드와 다름: {key}")
    plan = plan_regions()
    if plan != G2_REGIONS or list(plan) != G2_FEATS:
        sys.exit(f"[사전 확인 실패] 권역 표가 G2 규칙 커밋과 다름: {plan} vs {G2_REGIONS}")
    done(f"권역 표: {check_regions()}")
    f = P.feats_for(C3.g2_cfg_plan())
    if (len(f) != N_G2 or feats_sha(f) != FEATS_SHA or SETS["S1"] != [2024, 31337, 1234] or SETS["S2"] != [11, 99, 777]
            or NN != {"hidden": (256, 256, 128), "dropout": 0.1, "lr": 1e-3, "weight_decay": 1e-4, "batch": 2048, "max_epochs": 60, "patience": 6,
                      "clip_z": 10.0, "std_floor": 1e-12, "holdout_days": 61, "threads": 8, "interop": 1}):
        sys.exit(f"[사전 확인 실패] 구성이 규칙과 다름: 피처 {len(f)}개, 설정 {NN}, 시드 {SETS}")
    done(f"규칙 확인: 피처 {len(f)}개(G2 해시), 은닉층 {NN['hidden']}, 드롭아웃 {NN['dropout']}, AdamW {NN['lr']}·wd {NN['weight_decay']}, 배치 {NN['batch']}, "
         f"A단계 최대 {NN['max_epochs']}·인내 {NN['patience']}, 홀드아웃 {NN['holdout_days']}일, 비율 1/3, 문턱 ΔW < {SCREEN_THR / M_:+.1f}M(P8+DG 대비)")
    done(f"버전: {Q5.check_versions()}")
    done(check_torch(load_torch()))
    m = Q5.make_fit("p3", iterations=2)(pd.DataFrame(np.random.default_rng(0).normal(size=(200, 3)), columns=list("abc")).astype("float32"),
                                        np.random.default_rng(1).normal(size=200), None, 1)
    bad = C3.resolved_problems(C3.model_params(m), {**Q5.resolved_want("p3"), "iterations": 2, "random_seed": 1})
    if bad:
        sys.exit(f"[사전 확인 실패] P3 CatBoost 설정이 규칙과 다름: {bad}")
    done("P3 CatBoost 설정 확인 (기본값 포함, 저장 예측을 만든 설정)")


def precheck(sites, cap, mirror, smp, smp_df, log, par):
    check_rule()
    if on_ac_power() is not True:
        sys.exit(f"[사전 확인 실패] 전원 상태: {power_str()}")
    done(f"전원: {power_str()}")
    print("  자체 테스트 실행 (src/selftest.py)", flush=True)
    r = subprocess.run([sys.executable, os.path.join(P.ROOT, "src", "selftest.py")], cwd=P.ROOT, capture_output=True, text=True,
                       encoding="utf-8", errors="replace", env={**os.environ, "PYTHONIOENCODING": "utf-8"})
    last = [x for x in r.stdout.splitlines() if x.strip()][-1] if r.stdout.strip() else "(출력 없음)"
    if r.returncode != 0:
        sys.exit(f"[사전 확인 실패] selftest 종료 코드 {r.returncode}: {last}")
    done(f"selftest: {last}")
    Q9.check_p8_base(par, mirror, cap, smp, smp_df, log)
    if manifest_sha() != MANIFEST_SHA256:
        sys.exit(f"[사전 확인 실패] GFS manifest.csv SHA256이 다름: {manifest_sha()}")
    done("저장본: GFS manifest SHA256 일치")
    t0 = time.time()
    gen_raw = pd.read_parquet(f"{P.RAW}/train/generation.parquet")
    gen_raw["ts"] = gen_raw.ts.dt.as_unit("us")
    gen = pd.read_parquet(f"{P.PROC}/generation.parquet")
    gen["ts"] = gen.ts.dt.as_unit("us")
    F = P.train_frames(gen, sites, P.load_forecasts("train"), smp)
    done(f"학습 프레임 준비 {fmt(time.time() - t0)}")
    name, start, end = FOLDS[0]
    tf = time.time()
    va = model_fold(E4, F, gen_raw, start, end, smp)
    W = settle(aggregate(va, mirror), smp_df)["W"]
    ref = float(log.loc[log.experiment == REPRO_LOG, "val_W"].iloc[-1])
    if abs(W - ref) >= 0.5 or round(ref / M_, 6) != REPRO_REF_M:
        sys.exit(f"[사전 확인 실패] E4 시드 42 fold1 재현 실패 (차이 {W - ref:+,.3f}원)")
    done(f"E4 시드 42 fold1 재현: {W / M_:.6f}M, 로그와 차이 {W - ref:+.3f}원 ({fmt(time.time() - tf)})")
    del va
    import train_final as TF
    from check_availability import availability
    import leakcheck as LC
    t1 = time.time()
    src_tr = attach_fx(F, "train", sites)
    _, PR = TF.test_frames(sites)
    src_te = attach_fx(PR, "test", sites)
    cfg = fx_make_cfg({k: LC.mx(src_tr[k], src_te[k]) for k in FX_FEATS})
    cfg = add_to_cfg(cfg, F, PR)
    cfg = add_g2_to_cfg(cfg, F, PR)
    if len(P.feats_for(cfg)) != N_G2 or feats_sha(P.feats_for(cfg)) != FEATS_SHA or "teacher_obs" in cfg:
        sys.exit("[사전 확인 실패] G2 피처 이름·순서가 다르거나 교사 플래그가 있음")
    done(f"G2 열 생성·결측 위치 확인 (학습·평가 프레임) {fmt(time.time() - t1)}, 피처 해시 = G2")
    P.check_no_leak(P.feats_for(cfg), cfg, F, PR, where="P11 사전 확인")
    done(f"누출 검사 통과: 입력 {len(P.feats_for(cfg))}개, 외부 열 원천 시각 {GFS_SRC_MIN}분 (기준 −420)")
    mask = ((F[17].ts <= TRAIN_END) & ~F[17].exclude).to_numpy()
    res = availability(cfg, F, PR, mask, out=AV_REPORT)
    print_result(res, "평가 구간 동적 검사 (G2 설정)")
    if not res.ok:
        sys.exit("[사전 확인 실패] 평가 구간 동적 검사 실패 항목 있음 → 학습하지 않음")
    if res.warnings:
        print("\n[멈춤] 평가 구간 동적 검사 경고가 있어 학습하지 않음:", flush=True)
        for w in res.warnings:
            print("  - " + w, flush=True)
        status("멈춤: 동적 검사 경고")
        sys.exit(EXIT_WARN)
    done("평가 구간 동적 검사 통과: 실패 없음, 경고 없음")
    del PR
    gc.collect()
    t2 = time.time()
    _, s2, e2 = fold_of("fold2")
    from cv3_seedsets import run_fold
    va = run_fold(cfg, [G2_CHECK_SEED], F, gen_raw, s2, e2, smp)
    d = Q5.compare_g2(va, load_saved(G2_TAG, "S1", "fold2"), G2_CHECK_SEED, "S1 fold2")
    if P.fit.__name__ != "fit":
        sys.exit("[사전 확인 실패] pipeline.fit이 원래 함수가 아님")
    done(f"G2 경로 확인: S1 fold2 시드 {G2_CHECK_SEED} 재학습 = cv3g2 저장본 (최대 차이 {d:.1e} kWh, {fmt(time.time() - t2)}), pipeline.fit 원래 함수")
    return F, gen_raw, cfg


# ---------------------------------------------------------------- 학습
def meta_now(feats: list[str]) -> dict:
    return {"model": "신경망 N (torch MLP, pipeline.train_predict + fit hook, A단계 → B단계)", "torch": TORCH_VER, "nn": {k: list(v) if isinstance(v, tuple) else v for k, v in NN.items()},
            "target": "cs", "n_feats": len(feats), "feats_sha": feats_sha(feats), "rule_commit": RULE_COMMIT}


SEED_INFO_KEYS = ("torch_setup", "holdout", "E_star", "A_epochs_run", "A_best_hold", "A_sec", "B_sec", "A_sec_per_epoch", "B_sec_per_epoch",
                  "A_hold_curve", "n_in_A", "n_in_B", "ind_cols_A", "ind_cols_B", "hold_only_nan_cols_A", "pred_only_nan_cols", "prep_sha_B",
                  "fit_rows", "train_rows")


def make_seed_meta(feats: list[str], seed: int, info: dict, t_sec: float) -> dict:
    """시드 저장본 메타 = meta_now(설정, 재사용 판단용) + 학습 정보. 학습 정보 키가 설정 키를 덮어쓰면 AssertionError.
    (2026-11-07 첫 실행에서 "torch" 키가 torch 설정 문구로 덮여 1단계 집계 전에 멈춘 버그를 막는다)"""
    now = meta_now(feats)
    extra = {"seed": seed, **{k: info[k] for k in SEED_INFO_KEYS}, "fit_sec": round(info["fit"], 1), "predict_sec": round(info["predict"], 1), "t_sec": round(t_sec, 1)}
    clash = sorted(set(now) & set(extra))
    if clash:
        raise AssertionError(f"[P11] 시드 메타의 학습 정보 키가 설정 키를 덮어씀: {clash}")
    meta = {**now, **extra}
    if {k: meta[k] for k in now} != now:
        raise AssertionError("[P11] 시드 메타의 설정 값이 meta_now와 다름")
    return meta


def expect_last_of(start: pd.Timestamp) -> datetime.date:
    """fold 학습 구간(ts < start)의 마지막 대상일 = (start − 2시간)의 날짜. fold 시작 01:00이면 전날."""
    return (start - pd.Timedelta(hours=2)).date()


def train_seed(cfg, F, gen_raw, smp, s: str, fold: str, seed: int, path: str) -> None:
    if on_ac_power() is not True:
        sys.exit(f"[중단] 전원 상태: {power_str()} → 학습 시작 안 함")
    if os.path.exists(path):
        sys.exit(f"[중단] 이미 있는 예측 파일 (덮어쓰지 않음): {path}")
    _, start, end = fold_of(fold)
    ts = F[17].ts
    tr_mask = ((ts < start) & ~F[17].exclude).to_numpy()
    sel = ((ts >= start) & (ts <= end)).to_numpy()
    PR = {r: F[r][sel].reset_index(drop=True) for r in P.ROUNDS}
    tw, p0 = time.time(), power_str()
    tagtxt = f"{s} {fold} 시드 {seed}" + (" (결정성 확인 2회째)" if path.endswith("_rep.parquet") else "")
    print(f"  학습 시작: 신경망 {tagtxt} | {datetime.datetime.now():%H:%M:%S} | {p0}", flush=True)
    p, m, feats, info = train_predict_nn(cfg, F, PR, tr_mask, smp, seed, expect_last_of(start), verbose=f"{s} {fold} {seed}")
    day = PR[17][["site_id", "ts"]].copy()
    day[f"kwh_{seed}"] = p
    va = gen_raw[(gen_raw.ts >= start) & (gen_raw.ts <= end)].reset_index(drop=True).merge(day, on=["site_id", "ts"], how="left")
    va[f"kwh_{seed}"] = va[f"kwh_{seed}"].fillna(0.0)
    va = va[["site_id", "ts", "energy", f"kwh_{seed}"]]
    t = time.time() - tw
    meta = make_seed_meta(feats, seed, info, t)          # 키 덮어쓰기는 예측 파일을 쓰기 전에 잡는다
    va.to_parquet(path, index=False)
    with open(meta_path(path), "w", encoding="utf-8") as fh:
        json.dump(meta, fh, ensure_ascii=False, indent=1)
    append_csv(TIMES, {"finished_at": f"{datetime.datetime.now():%Y-%m-%d %H:%M:%S}", "set": s, "fold": fold, "seed": seed, "rep": path.endswith("_rep.parquet"),
                       "train_rows": int(tr_mask.sum()), "fit_rows": info["fit_rows"], "E_star": info["E_star"], "A_epochs": info["A_epochs_run"],
                       "A_sec": info["A_sec"], "B_sec": info["B_sec"], "sec_per_epoch_A": info["A_sec_per_epoch"], "fit_sec": round(info["fit"], 1),
                       "predict_sec": round(info["predict"], 1), "t_sec": round(t, 1), "power_start": p0, "power_end": power_str()})
    done(f"신경망 {tagtxt} 저장: 학습+예측 {fmt(t)} (A단계 {info['A_epochs_run']}에폭 {fmt(info['A_sec'])}, E* {info['E_star']}, "
         f"B단계 {fmt(info['B_sec'])}) | {info['holdout']} | 입력 {info['n_in_B']}열(결측 표시 {info['ind_cols_B']}), 예측 행에만 NaN 열 {info['pred_only_nan_cols']}")
    del va, PR
    gc.collect()


def assemble(s: str, f: str, paths: dict, feats: list[str]) -> None:
    keys = ["site_id", "ts", "energy"]
    now = meta_now(feats)
    out = None
    for sd in SETS[s]:
        x = pd.read_parquet(paths[sd])
        with open(meta_path(paths[sd]), encoding="utf-8") as fh:
            m = json.load(fh)
        if list(x.columns) != keys + [f"kwh_{sd}"] or {k: m.get(k) for k in now} != now:
            sys.exit(f"[중단] 시드 저장본 열·설정이 예상과 다름: {paths[sd]}")
        if out is None:
            out = x
        else:
            if not out[keys].equals(x[keys]):
                sys.exit(f"[중단] 시드 저장본 행이 서로 다름: {paths[sd]}")
            out[f"kwh_{sd}"] = x[f"kwh_{sd}"].to_numpy()
    p = pred_path(TAG, s, f)
    if os.path.exists(p):
        sys.exit(f"[중단] 이미 있는 세트 파일 (덮어쓰지 않음): {p}")
    out.to_parquet(p, index=False)
    with open(meta_path(p), "w", encoding="utf-8") as fh:
        json.dump({**now, "seeds": SETS[s]}, fh, ensure_ascii=False, indent=1)
    done(f"신경망 {s} {f} 세트 파일 저장: 시드 {SETS[s]}")


def set_meta_ok(s: str, f: str) -> None:
    p = pred_path(TAG, s, f)
    if not os.path.exists(p):
        sys.exit(f"[중단] 세트 파일 없음: {p}")
    with open(meta_path(p), encoding="utf-8") as fh:
        saved = json.load(fh)
    if (saved.get("torch") != TORCH_VER or saved.get("n_feats") != N_G2 or saved.get("feats_sha") != FEATS_SHA or saved.get("seeds") != SETS[s]
            or saved.get("rule_commit") != RULE_COMMIT or saved.get("nn") != meta_now([])["nn"]):
        sys.exit(f"[중단] 세트 파일 설정이 현재와 다름: {p}")


def repro_check(s: str, f: str, seed: int) -> str:
    """같은 시드 2회 학습 예측 비교. 값이 다르면 멈추고 보고, 파일만 다르면 멈추고 묻는다 (cv3_p3.stop_on_repro)."""
    a, b = seed_path(s, f, seed), seed_path(s, f, seed, rep=True)
    state, detail = repro_result(a, b, f"kwh_{seed}")
    txt = f"결정성 {s} {f} 시드 {seed} 2회: {state} ({detail})"
    with open(meta_path(b), encoding="utf-8") as fh:
        m = json.load(fh)
    m["repro"] = txt
    with open(meta_path(b), "w", encoding="utf-8") as fh:
        json.dump(m, fh, ensure_ascii=False, indent=1)
    print(txt, flush=True)
    C3.stop_on_repro(state, detail)
    return txt


def train_cell(cfg, F, gen_raw, smp, s: str, f: str, resume: bool) -> None:
    if os.path.exists(pred_path(TAG, s, f)):
        if not resume:
            sys.exit(f"[중단] 이미 있는 세트 파일 (덮어쓰지 않음, 이어서 하려면 --resume): {pred_path(TAG, s, f)}")
        set_meta_ok(s, f)
        print(f"  신경망 {s} {f}: 세트 저장본 사용 (설정 같음)", flush=True)
        return
    paths = {}
    order = [(sd, False) for sd in SETS[s]]
    if (s, f) == (SCREEN_SET, SCREEN_FOLD):
        order.insert(1, (REP_SEED, True))                  # 시드 2024 → 같은 시드 다시 → 31337 → 1234
    for sd, rep in order:
        q = seed_path(s, f, sd, rep)
        if not rep:
            paths[sd] = q
        if os.path.exists(q):
            if not resume:
                sys.exit(f"[중단] 이미 있는 예측 파일 (덮어쓰지 않음, 이어서 하려면 --resume): {q}")
            print(f"  신경망 {s} {f} 시드 {sd}{' (2회째)' if rep else ''}: 저장본 사용", flush=True)
        else:
            train_seed(cfg, F, gen_raw, smp, s, f, sd, q)
        if rep:
            done(repro_check(s, f, sd))
    assemble(s, f, paths, P.feats_for(cfg))


# ---------------------------------------------------------------- 보고
def bundle_w_p11(st: str, f: str, par: dict, mirror, cap, smp, smp_df) -> tuple:
    """(1) S·C·N 묶음 합 → (2) 1/3 결합 → (3) DG. 반환 (묶음 프레임, 예측 배열, settle 결과, 일 단위 W, S, C, N 묶음 합)."""
    gs = bundles(st, f, mirror, cap, tag=ST_TAG)
    gc_ = bundles(st, f, mirror, cap, tag=CB_TAG)
    gn = bundles(st, f, mirror, cap, tag=TAG)
    Q5.same_rows(gs, gc_, gn)
    S, C, N = (g.forecast.to_numpy(dtype="float64") for g in (gs, gc_, gn))
    s_, tb, _ = par[f]
    t = years(gs.ts)
    fc = dg_apply(blend3(S, C, N), s_, t, tb)
    after = float(np.abs(fc - blend3(*(dg_apply(v, s_, t, tb) for v in (S, C, N)))).max())
    if after >= 1e-6:
        raise AssertionError(f"평균 뒤 DG와 DG 뒤 평균의 최대 차이 {after:.3e} kWh")
    return gs, fc, settle(gs[["group", "ts", "actual"]].assign(forecast=fc), smp_df), day_w(gs, fc, smp), S, C, N


def seed_meta(s: str, f: str) -> list[dict]:
    out = []
    for sd in SETS[s]:
        p = meta_path(seed_path(s, f, sd))
        if os.path.exists(p):
            with open(p, encoding="utf-8") as fh:
                out.append({"seed": sd, **json.load(fh)})
    return out


def screen_numbers(par, mirror, cap, smp, smp_df, log) -> dict:
    s, f = SCREEN_SET, SCREEN_FOLD
    set_meta_ok(s, f)
    Q8.set_meta_ok(s, f)
    gp, fp, rp, dp, Sst, Cp = Q8.bundle_w_p8(s, f, par, mirror, cap, smp, smp_df)
    g3, f3, r3, _, _ = C3.bundle_w_p3(s, f, par, mirror, cap, smp, smp_df)
    check_log({(s, f): rp["W"]}, {(s, f): f"cv3p8:P8:{s}:{f}"}, log, "기준 P8+DG")
    check_log({(s, f): r3["W"]}, {(s, f): f"cv3p3:P3:{s}:{f}"}, log, "참고 P3+DG")
    gn, fc, rc, dc, S, C, N = bundle_w_p11(s, f, par, mirror, cap, smp, smp_df)
    g2 = bundles(s, f, mirror, cap, tag=G2_TAG)
    Q5.same_rows(gp, gn, g2, g3)
    if not (np.array_equal(S, Sst) and np.array_equal(C, Cp)):
        sys.exit("[중단] P11의 학생·CatBoost 묶음 합이 P8과 다름")
    s_, tb, _ = par[f]
    t = years(gp.ts)
    a_ = gp.actual.to_numpy(dtype="float64")
    base = gp[["group", "ts", "actual"]]
    fN, fS, fC, fG = (dg_apply(v, s_, t, tb) for v in (N, S, C, g2.forecast.to_numpy(dtype="float64")))
    WN, WS, WC, WG = (settle(base.assign(forecast=v), smp_df)["W"] for v in (fN, fS, fC, fG))
    check_log({(s, f): WG}, {(s, f): f"cv3g2:G2:{s}:{f}"}, log, "단독 G2+DG")
    wt = PENALTY_RATE * gp.ts.map(smp).to_numpy() * k_of(gp.ts)
    h = gp.ts.dt.hour.to_numpy()
    dwr = wt * (np.abs(fc - a_) - np.abs(fp - a_))
    bd = {lab: float(dwr[np.isin(h, hrs)].sum()) for lab, hrs in BANDS}
    if abs(sum(bd.values()) - (rc["W"] - rp["W"])) >= 1.0:
        sys.exit("[중단] 시간대 합계 ≠ ΔW")
    x8 = WN / rp["W"]
    rho8 = rho_mid(fN, fp, a_, gp.ts)
    q = expected_q(x8, rho8)
    rep_txt = None
    rp_meta = meta_path(seed_path(s, f, REP_SEED, rep=True))
    if os.path.exists(rp_meta):
        with open(rp_meta, encoding="utf-8") as fh:
            rep_txt = json.load(fh).get("repro")
    return {"W_P8": rp["W"], "W_P3": r3["W"], "W_G2": WG, "W_ST": WS, "W_CB": WC, "W_N": WN, "W_P11": rc["W"], "dw_p8": rc["W"] - rp["W"],
            "dw_p3": rc["W"] - r3["W"], "x_G2": WN / WG, "x_P8": x8, "rho_N_P8": rho8, "q": q, "pred_dw": (q - 1.0) * rp["W"],
            "rho": {"N·학생": rho_mid(fN, fS, a_, gp.ts), "N·CatBoost": rho_mid(fN, fC, a_, gp.ts), "학생·CatBoost": rho_mid(fS, fC, a_, gp.ts),
                    "N·G2": rho_mid(fN, fG, a_, gp.ts)},
            "spread": (WS + WC + WN) / 3.0 - rc["W"], "bands": bd, "seeds": seed_meta(s, f), "repro": rep_txt, "pass": screen_pass(rc["W"] - rp["W"])}


def screen_report(par, mirror, cap, smp, smp_df, log, write_log: bool) -> bool:
    pd.set_option("display.width", 240)
    n = screen_numbers(par, mirror, cap, smp, smp_df, log)
    lines = []

    def out(x: str = "") -> None:
        print(x, flush=True)
        lines.append(x)
    out(f"===== [P11-SCREEN] 1단계 선별 ({SCREEN_SET}·{SCREEN_FOLD}) {datetime.datetime.now():%Y-%m-%d %H:%M:%S} =====")
    out(f"기준 P8+DG W {n['W_P8']:,.0f}원 (로그 cv3p8 1원 이내) | 참고 P3+DG {n['W_P3']:,.0f}원, G2+DG {n['W_G2']:,.0f}원")
    out(f"P11+DG W {n['W_P11']:,.0f}원 → P8+DG 대비 ΔW {n['dw_p8']:+,.0f}원 ({n['dw_p8'] / M_:+.3f}M)")
    out(f"선별 문턱 ΔW < {SCREEN_THR / M_:+.1f}M (경계 불통과) → {'통과' if n['pass'] else '미달 → P11을 닫는다 (2단계 실행 안 함)'}")
    out("\n=== (참고, 선별에 안 씀) ===")
    out(f"단독+DG W: 신경망 {n['W_N']:,.0f} | 학생 {n['W_ST']:,.0f} | CatBoost {n['W_CB']:,.0f} | G2 {n['W_G2']:,.0f} (원)")
    out(f"x_G2 = W_N ÷ W_G2+DG = {n['x_G2']:.4f} (신경망 − G2 {(n['W_N'] - n['W_G2']) / M_:+.3f}M) | x_P8 = W_N ÷ W_P8 = {n['x_P8']:.4f}")
    out("한낮(ts 11~15) 묶음 오차 상관(DG 뒤): " + ", ".join(f"{k} {v:.4f}" for k, v in n["rho"].items()) + f", N·P8 {n['rho_N_P8']:.4f}")
    out(f"1/3 결합 공식: q = √((4 + x² + 4ρx) ÷ 9) = {n['q']:.5f} (x {n['x_P8']:.4f}, ρ {n['rho_N_P8']:.4f}) → 예상 ΔW {n['pred_dw'] / M_:+.3f}M, 실제 {n['dw_p8'] / M_:+.3f}M")
    out(f"분산 효과 (W_S + W_C + W_N) ÷ 3 − W_P11 = {n['spread'] / M_:+.3f}M | P3+DG 대비 ΔW {n['dw_p3'] / M_:+.3f}M")
    out("시간대별 ΔW vs P8 (백만 원): " + ", ".join(f"{k} {v / M_:+.3f}" for k, v in n["bands"].items()))
    if n["repro"]:
        out(n["repro"])
    rows = [{"시드": m["seed"], "E*": m.get("E_star"), "A단계 에폭": m.get("A_epochs_run"), "A 최소 홀드아웃": m.get("A_best_hold"),
             "A초/에폭": m.get("A_sec_per_epoch"), "B초/에폭": m.get("B_sec_per_epoch"), "A단계": fmt(m.get("A_sec", 0)), "B단계": fmt(m.get("B_sec", 0)),
             "학습+예측": fmt(m.get("t_sec", 0)), "입력 열": m.get("n_in_B"), "예측 행에만 NaN 열": m.get("pred_only_nan_cols")} for m in n["seeds"]]
    out("\n=== (참고) 시드별 에폭·시간 ===\n" + pd.DataFrame(rows).to_string(index=False))
    if n["seeds"]:
        out(f"홀드아웃: {n['seeds'][0].get('holdout')}")
    with open(SCREEN_OUT, "a", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n\n")
    if write_log:
        if n["pass"]:
            print("(1단계 통과라 선별 memo를 쓰지 않음, 판정 memo는 --report-only --log)", flush=True)
        elif (log.experiment == MEMO_SCREEN).any():
            sys.exit(f"[중단] experiment_log에 {MEMO_SCREEN} 행이 이미 있음")
        else:
            es = "/".join(str(m.get("E_star")) for m in n["seeds"])
            log_experiment([(MEMO_SCREEN, (f"[P11-SCREEN] (학생 + CatBoost + 신경망 N) ÷ 3, 결합 뒤 DG, N = torch {TORCH_VER} CPU MLP(G2 163열, 256·256·128, "
                                           f"61일 홀드아웃으로 E* → 학습 행 전체 다시 학습), src/cv3_p11.py, fold3·S1 시드 3개: P8+DG 대비 ΔW {n['dw_p8'] / M_:+.3f}M "
                                           f"(문턱 < −0.3M) → 미달, P11을 닫음. 참고 N 단독+DG x_G2 {n['x_G2']:.4f}·x_P8 {n['x_P8']:.4f}, 한낮 상관 "
                                           + ", ".join(f"{k} {v:.4f}" for k, v in n["rho"].items()) + f", N·P8 {n['rho_N_P8']:.4f}, 1/3 공식 예상 {n['pred_dw'] / M_:+.3f}M, "
                                           f"E* {es}, {n['repro'] or ''}. 규칙 CLAUDE.md [P11-SCREEN] 2026-11-07 12:25 고정(커밋 {RULE_COMMIT}). "
                                           f"제출 파일 없음, 운영 모델 변경 없음."), "NA", "NA", "NA", "NA")])
            print(f"experiment_log에 {MEMO_SCREEN} 추가", flush=True)
    print(f"\n기록: {SCREEN_OUT}", flush=True)
    return n["pass"]


def report2(par, mirror, cap, smp, smp_df, log, write_log: bool) -> None:
    pd.set_option("display.width", 240)
    lines = []

    def out(x: str = "") -> None:
        print(x, flush=True)
        lines.append(x)
    W, D, RES, BD, NW, G2W, STW, CBW, CORR, SPREAD = ({} for _ in range(10))
    rows = []
    for f in JUDGE:
        for s in RUN_SETS:
            set_meta_ok(s, f)
            Q8.set_meta_ok(s, f)
            gp, fp, rp, dp, Sst, Cp = Q8.bundle_w_p8(s, f, par, mirror, cap, smp, smp_df)
            gn, fc, rc, dc, S, C, N = bundle_w_p11(s, f, par, mirror, cap, smp, smp_df)
            g2 = bundles(s, f, mirror, cap, tag=G2_TAG)
            Q5.same_rows(gp, gn, g2)
            if not (np.array_equal(S, Sst) and np.array_equal(C, Cp)):
                sys.exit("[중단] P11의 학생·CatBoost 묶음 합이 P8과 다름")
            W[("base", s, f)], W[("cand", s, f)] = rp["W"], rc["W"]
            D[("base", s, f)], D[("cand", s, f)] = dp, dc
            RES[(s, f)] = rc
            wt = PENALTY_RATE * gp.ts.map(smp).to_numpy() * k_of(gp.ts)
            a_ = gp.actual.to_numpy(dtype="float64")
            dw = wt * (np.abs(fc - a_) - np.abs(fp - a_))
            h = gp.ts.dt.hour.to_numpy()
            BD[(s, f)] = {lab: float(dw[np.isin(h, hrs)].sum()) for lab, hrs in BANDS}
            if abs(sum(BD[(s, f)].values()) - (rc["W"] - rp["W"])) >= 1.0 or abs(dc.sum() - rc["W"]) >= 1.0:
                sys.exit("[중단] 시간대·일 단위 합계 ≠ fold ΔW")
            s_, tb, _ = par[f]
            t = years(gp.ts)
            base = gp[["group", "ts", "actual"]]
            fN, fC, fG, fS = (dg_apply(v, s_, t, tb) for v in (N, C, g2.forecast.to_numpy(dtype="float64"), S))
            NW[(s, f)], CBW[(s, f)], G2W[(s, f)], STW[(s, f)] = (settle(base.assign(forecast=v), smp_df)["W"] for v in (fN, fC, fG, fS))
            CORR[(s, f)] = {"N·학생": rho_mid(fN, fS, a_, gp.ts), "N·CatBoost": rho_mid(fN, fC, a_, gp.ts), "학생·CatBoost": rho_mid(fS, fC, a_, gp.ts),
                            "N·G2": rho_mid(fN, fG, a_, gp.ts), "N·P8": rho_mid(fN, fp, a_, gp.ts)}
            SPREAD[(s, f)] = (STW[(s, f)] + CBW[(s, f)] + NW[(s, f)]) / 3.0 - rc["W"]
            rows.append({"세트": s, "fold": f, "기준 P8+DG W (원)": f"{rp['W']:,.0f}", "P11+DG W (원)": f"{rc['W']:,.0f}",
                         "ΔW (원)": f"{rc['W'] - rp['W']:+,.0f}", "ΔW ÷ 기준 %": f"{(rc['W'] - rp['W']) / rp['W'] * 100:+.3f}"})
    check_log({(s, f): W[("base", s, f)] for s in RUN_SETS for f in JUDGE}, {(s, f): f"cv3p8:P8:{s}:{f}" for s in RUN_SETS for f in JUDGE}, log, "기준 P8+DG")
    check_log({(s, f): G2W[(s, f)] for s in RUN_SETS for f in JUDGE}, {(s, f): f"cv3g2:G2:{s}:{f}" for s in RUN_SETS for f in JUDGE}, log, "단독 G2+DG")
    out(f"===== [P11] 판정 v2 {datetime.datetime.now():%Y-%m-%d %H:%M:%S} =====")
    out(f"후보: (학생 {ST_TAG} + CatBoost {CB_TAG} + 신경망 {TAG}) ÷ 3, 그 뒤 DG | 기준 P8+DG W = 로그 cv3p8 (1원 이내)")
    out("s·t̄: " + ", ".join(f"{f} {v[0] * 100:+.3f}%/년, {v[1]:.3f}년 ({v[2]}곳)" for f, v in par.items()))
    out("\n=== 세트·fold별 W와 ΔW (후보 − 기준) ===\n" + pd.DataFrame(rows).to_string(index=False))
    dws = {s: {f: W[("cand", s, f)] - W[("base", s, f)] for f in JUDGE} for s in RUN_SETS}
    dmean = {f: float(np.mean([dws[s][f] for s in RUN_SETS])) for f in JUDGE}
    for s in RUN_SETS:
        out(f"  {s}: " + " / ".join(f"{dws[s][f] / M_:+.3f}" for f in JUDGE) + f" | 2 fold 평균 {np.mean(list(dws[s].values())) / M_:+.3f} 백만 원")
    out("  두 세트 평균: " + " / ".join(f"{dmean[f] / M_:+.3f}" for f in JUDGE) + f" | A {np.mean(list(dmean.values())) / M_:+.3f} 백만 원")
    st = v2_stats(W, D, folds=JUDGE)
    raw = tier_v2(st)
    final = CAP_TIER if raw == "채택" else raw
    bad = [f for f, v in st["guard_lo"].items() if v > 0]
    ok_set = all(v < 0 for v in st["R_set"].values())
    out("\n=== 판정 v2 (fold2·3, 시드 세트 S1·S2, 기준 P8+DG) ===")
    out(f"A = {st['A']:+.3f} 백만 원")
    out(f"R = {st['R'] * 100:+.3f}% (fold별 r: " + ", ".join(f"{f} {v * 100:+.3f}%" for f, v in st["r"].items()) + ")")
    out(f"R_S1 = {st['R_set']['S1'] * 100:+.3f}%, R_S2 = {st['R_set']['S2'] * 100:+.3f}%")
    out(f"R 80번째 백분위 = {st['R_q80'] * 100:+.3f}%, R 95번째 백분위 = {st['R_q95'] * 100:+.3f}%")
    out("fold 가드 하한 (두 세트 평균 ΔW 부트스트랩 5번째 백분위, 백만 원): " + ", ".join(f"{f} {v:+.3f}" for f, v in st["guard_lo"].items())
        + f" → 위반 {','.join(bad) if bad else '없음'}")
    out(f"[J1 채택] A ≤ −2M: {st['A'] <= -2} | R 95번째 < 0: {st['R_q95'] < 0} | R_S1·R_S2 < 0: {ok_set} | 가드 위반 없음: {not bad}")
    out(f"[J2 리더보드 후보] R 80번째 < 0: {st['R_q80'] < 0} | R_S1·R_S2 < 0: {ok_set} | 가드 위반 없음: {not bad}")
    out(f"[J3/J4] |A| < 2M: {abs(st['A']) < 2}")
    out(f"판정 v2: {raw} → 최종 (CAP 적용): {final}. 운영 모델은 바꾸지 않음 ([P11-LB]를 따름)")
    rem = remaining_submissions()
    thr = sub_threshold(rem)
    sg = sub_gate(raw, bad, st["A"], rem)
    out(f"[P11-SUB]·[SUB-1106] (A는 로컬 기준 P8+DG) 판정 시점 남은 제출 {rem}회 → A 기준 {('새 후보에 쓰지 않음' if thr is None else f'≤ {thr}M')} | 가드 위반 없음 {not bad}, "
        f"기각 아님 {raw != '기각'}, A {st['A']:+.3f}M → " + ("생성 조건 충족 → 생성 여부는 사용자가 정함 (이번 실행에서는 만들지 않음)" if sg else "생성 조건 불충족 → 제출 파일을 만들지 않음"))
    ref, ndays = {}, 0
    for s in RUN_SETS:
        x = D[("cand", s, "fold3")] - D[("base", s, "fold3")]
        sel = [REF_FROM <= d <= REF_TO for d in x.index]
        ref[s] = float(x[sel].sum())
        ndays = int(np.sum(sel))
    ref_mean = float(np.mean(list(ref.values())))
    out(f"\n=== (참고) fold3 대상일 {REF_FROM}~{REF_TO} ΔW ({ndays}일) ===")
    out(f"S1 {ref['S1'] / M_:+.3f}, S2 {ref['S2'] / M_:+.3f}, 두 세트 평균 {ref_mean / M_:+.3f} 백만 원")
    brows = []
    for lab, _ in BANDS:
        row = {"시간대(ts 시)": lab}
        for f in JUDGE:
            for s in RUN_SETS:
                row[f"{f} {s}"] = f"{BD[(s, f)][lab] / M_:+.3f}"
        row["4개 평균"] = f"{np.mean([BD[(s, f)][lab] for s in RUN_SETS for f in JUDGE]) / M_:+.3f}"
        brows.append(row)
    out("\n=== (참고) 시간대별 ΔW (백만 원) ===\n" + pd.DataFrame(brows).to_string(index=False))
    orows = [{"세트": s, "fold": f, "N+DG W": f"{NW[(s, f)]:,.0f}", "N − G2 (M)": f"{(NW[(s, f)] - G2W[(s, f)]) / M_:+.3f}",
              "N − 학생 (M)": f"{(NW[(s, f)] - STW[(s, f)]) / M_:+.3f}", **{f"한낮 상관 {k}": f"{v:.4f}" for k, v in CORR[(s, f)].items()},
              "분산 효과 (M)": f"{SPREAD[(s, f)] / M_:+.3f}"} for f in JUDGE for s in RUN_SETS]
    out("\n=== (참고) 신경망 단독 + DG, 한낮 오차 상관, 분산 효과 (4칸) ===\n" + pd.DataFrame(orows).to_string(index=False))
    ng = {f: float(np.mean([NW[(s, f)] - G2W[(s, f)] for s in RUN_SETS])) / M_ for f in JUDGE}
    ns = {f: float(np.mean([NW[(s, f)] - STW[(s, f)] for s in RUN_SETS])) / M_ for f in JUDGE}
    out("신경망 단독+DG ΔW (두 세트 평균, 백만 원): G2 대비 " + ", ".join(f"{f} {v:+.3f}" for f, v in ng.items()) + f" | 평균 {np.mean(list(ng.values())):+.3f}; "
        "학생 대비 " + ", ".join(f"{f} {v:+.3f}" for f, v in ns.items()) + f" | 평균 {np.mean(list(ns.values())):+.3f}")
    corr_m = {k: float(np.mean([CORR[c][k] for c in CORR])) for k in next(iter(CORR.values()))}
    out("한낮 오차 상관 평균: " + ", ".join(f"{k} {v:.3f}" for k, v in corr_m.items()))
    spread_v = float(np.mean(list(SPREAD.values()))) / M_
    out(f"분산 효과 (W_S + W_C + W_N) ÷ 3 − W_P11 평균 {spread_v:+.3f}M (P8 0.5 × (W_S + W_C) − W_P8 평균 +2.853M)")
    s1 = screen_numbers(par, mirror, cap, smp, smp_df, log)
    out(f"1단계 예상(1/3 공식, S1·fold3) {s1['pred_dw'] / M_:+.3f}M, 1단계 실제 {s1['dw_p8'] / M_:+.3f}M, 4칸 A {st['A']:+.3f}M")
    tm_txt = ""
    if os.path.exists(TIMES):
        tm = pd.read_csv(TIMES, encoding="utf-8-sig")
        out("\n=== (참고) 학습 시간·에폭 ===\n" + tm.to_string(index=False))
        tm_txt = f"학습+예측 합 {fmt(pd.to_numeric(tm.t_sec, errors='coerce').sum())}"
        out(tm_txt)
    with open(REPORT_OUT, "a", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n\n")
    print(f"\n보고: {REPORT_OUT}", flush=True)
    if not write_log:
        print("(experiment_log 기록 안 함)", flush=True)
        return
    names = [f"cv3p11:P11:{s}:{f}" for s in RUN_SETS for f in JUDGE]
    if log.experiment.isin(names + [MEMO]).any():
        sys.exit("[중단] experiment_log에 cv3p11 또는 memo:신경망 P11 판정 행이 이미 있음 → 추가 안 함")
    text0 = (f"[P11] (학생 E4csF1G2ds + CatBoost E4csF1G2cb + 신경망 N) ÷ 3, 결합 뒤 DG. N = torch {TORCH_VER} CPU MLP(G2 163열, cs 목표, 256·256·128 ReLU 드롭아웃 0.1, "
             "61일 홀드아웃으로 E* → 학습 행 전체로 E*에폭 다시 학습, 세트 시드 3개 중앙값)")
    log_experiment([(f"cv3p11:P11:{s}:{f}", f"3구간 {f} | {text0}, 시드세트 {s} {SETS[s]} × (1 + s(t − t̄)), "
                     f"s {par[f][0] * 100:+.3f}%/년, t̄ {par[f][1]:.3f}년 | 구성 mirror", RES[(s, f)]["S"], RES[(s, f)]["W"], RES[(s, f)]["R"], RES[(s, f)]["AE"])
                    for s in RUN_SETS for f in JUDGE])
    memo = (f"{text0}, src/cv3_p11.py: 기준 P8+DG(cv3_p8 저장 예측), 판정 v2 fold2·3 → {raw}, 최종 {final}. A {st['A']:+.3f}M, R {st['R'] * 100:+.3f}%, "
            f"R 80번째 {st['R_q80'] * 100:+.3f}%, R 95번째 {st['R_q95'] * 100:+.3f}%, R_S1 {st['R_set']['S1'] * 100:+.3f}%, R_S2 {st['R_set']['S2'] * 100:+.3f}%, "
            f"가드 위반 {','.join(bad) if bad else '없음'}. ΔW(fold2/fold3) S1 " + "/".join(f"{dws['S1'][f] / M_:+.3f}" for f in JUDGE)
            + ", S2 " + "/".join(f"{dws['S2'][f] / M_:+.3f}" for f in JUDGE)
            + f". 1단계 [P11-SCREEN] S1·fold3 ΔW {dws['S1']['fold3'] / M_:+.3f}M로 통과(문턱 < −0.3M, 1/3 공식 예상 {s1['pred_dw'] / M_:+.3f}M), 2단계는 사용자 사전 승인. "
            f"참고(판정에 안 씀) fold3 2025-01~05 두 세트 평균 {ref_mean / M_:+.3f}M, N 단독+DG ΔW G2 대비 " + "/".join(f"{ng[f]:+.3f}" for f in JUDGE)
            + ", 학생 대비 " + "/".join(f"{ns[f]:+.3f}" for f in JUDGE) + ", 한낮 오차 상관 평균 " + ", ".join(f"{k} {v:.3f}" for k, v in corr_m.items())
            + f", 분산 효과 평균 {spread_v:+.3f}M" + (f", {tm_txt}" if tm_txt else "") + f", {s1['repro'] or ''}. "
            f"[P11-SUB]·[SUB-1106](A는 로컬 기준 P8+DG) 남은 제출 {rem}회 → 기준 {('없음' if thr is None else f'A ≤ {thr}M')}, 생성 조건 {'충족' if sg else '불충족'}, "
            f"제출 파일은 만들지 않음. 규칙 CLAUDE.md [P11-SCREEN]·[P11] 2026-11-07 12:25 실행 전 고정(커밋 {RULE_COMMIT}). 운영 모델 변경 없음.")
    log_experiment([(MEMO, memo, "NA", "NA", "NA", "NA")])
    print(f"\nexperiment_log에 cv3p11 행 {len(names)}개와 {MEMO} 추가", flush=True)


# ---------------------------------------------------------------- 실행
def run(a) -> None:
    if a.synthetic:
        res = synthetic_check()
        txt = f"===== [P11] 합성 시험 ⓪ {datetime.datetime.now():%Y-%m-%d %H:%M:%S} =====\n" + "\n".join(res) + "\n결과: 통과\n"
        print(txt, flush=True)
        with open(SYN_OUT, "a", encoding="utf-8") as fh:
            fh.write(txt + "\n")
        return
    sites = pd.read_csv(f"{P.RAW}/sites.csv")
    cap = sites.set_index("site_id").capacity_kw
    mirror = pd.read_csv(f"{P.PROC}/composition_mirror.csv").set_index("site_id").group
    smp = P.load_smp_train()
    smp_df = smp.rename("smp").reset_index()
    log = pd.read_csv(f"{OUTD}/experiment_log.csv")
    if a.check_only:
        check_rule()
        print(f"남은 제출 {remaining_submissions()}회 → [SUB-1106] A 기준 {sub_threshold(remaining_submissions())}M")
        return
    par = dg_params(sites, cap)
    if a.screen_report:
        screen_report(par, mirror, cap, smp, smp_df, log, a.log)
        return
    if a.report_only:
        report2(par, mirror, cap, smp, smp_df, log, a.log)
        return
    if not a.no_other_training:
        sys.exit("[사전 확인 실패] --no-other-training 없음: 다른 세션의 학습이 없음을 먼저 확인한다")
    res = synthetic_check()                          # 구현 첫 단계 시험을 학습 전에 다시 한다
    done("합성 시험 ⓪ 통과: " + " / ".join(x.split(":")[0] for x in res))
    F, gen_raw, cfg = precheck(sites, cap, mirror, smp, smp_df, log, par)
    stop = start_watchdog(check=power_ok, note=False)
    train_cell(cfg, F, gen_raw, smp, SCREEN_SET, SCREEN_FOLD, a.resume)
    done("1단계 학습")
    ok = screen_report(par, mirror, cap, smp, smp_df, log, False)
    done("1단계 선별 보고")
    if not ok:
        stop.set()
        print("\n1단계 미달 → P11을 닫는다. 기록은 --screen-report --log", flush=True)
        return
    with open(os.path.join(P.ROOT, "CLAUDE.md"), encoding="utf-8") as fh:
        if STAGE2_TEXT not in fh.read():
            stop.set()
            sys.exit("[중단] CLAUDE.md [P11]에 2단계 사전 승인 표시가 없음 → 2단계 학습 안 함")
    done("2단계 시작 조건: 1단계 통과, 사용자 사전 승인 표시 있음")
    for s, f in STAGE2_CELLS:
        train_cell(cfg, F, gen_raw, smp, s, f, a.resume)
    stop.set()
    del F
    gc.collect()
    done("2단계 학습")
    report2(par, mirror, cap, smp, smp_df, log, False)
    done("판정 v2 보고")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--synthetic", action="store_true", help="합성 시험 ⓪ (자료 없음)")
    ap.add_argument("--run", action="store_true", help="사전 확인 → 1단계 → (통과 + 사전 승인이면) 2단계 → 보고 (기록 없음)")
    ap.add_argument("--screen-report", action="store_true", help="저장본으로 선별 보고")
    ap.add_argument("--report-only", action="store_true", help="저장본으로 판정 v2 보고")
    ap.add_argument("--log", action="store_true", help="--screen-report·--report-only와 함께: experiment_log 기록")
    ap.add_argument("--no-other-training", action="store_true", help="다른 세션의 학습이 없음을 확인했다는 표시 (학습할 때 필수)")
    ap.add_argument("--resume", action="store_true", help="저장된 시드는 읽어서 쓰고 남은 것만 학습")
    ap.add_argument("--check-only", action="store_true", help="규칙 문구·고정값·버전만 확인 (학습 없음)")
    a = ap.parse_args()
    if sum([a.synthetic, a.run, a.screen_report, a.report_only, a.check_only]) != 1:
        ap.error("--synthetic, --run, --screen-report, --report-only, --check-only 중 하나만")
    if a.log and not (a.screen_report or a.report_only):
        ap.error("--log는 --screen-report·--report-only와 함께만")
    if a.check_only or a.synthetic:
        run(a)
        print("검사 통과")
        return
    sys.stdout = Tee(sys.__stdout__, open(RUNLOG, "a", encoding="utf-8"))
    print(f"\n===== cv3_p11 시작 {datetime.datetime.now():%Y-%m-%d %H:%M:%S} | 인자 {vars(a)} =====", flush=True)
    status("시작 (" + ("학습" if a.run else "보고") + (", 이어서" if a.resume else "") + (", 기록" if a.log else "") + ")")
    try:
        run(a)
    except SystemExit as e:
        if e.code not in (None, 0):
            status(f"중단: {e.code}")
        print(f"\n종료: {e.code}", flush=True)
        raise
    except BaseException as e:
        status(f"오류로 중단: {type(e).__name__}: {e}")
        with open(STATUS, "a", encoding="utf-8") as fh:
            fh.write(traceback.format_exc() + "\n")
        raise
    status("완료")


if __name__ == "__main__":
    main()

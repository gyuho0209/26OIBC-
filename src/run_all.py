"""처음부터 제출 파일 2종 재현: 설정 배치 → preprocess → train_final → make_dg_submission → 검증기 2종. Python만 사용.

    python src/run_all.py                                   # 기본 이름 e4ens5_mirror, e4ens5_mirror_dg (새 PC용)
    python src/run_all.py --name <E4 이름> --dg-name <DG 이름> [--skip-preprocess]   # 이미 있는 PC에서 다시 확인
    python src/run_all.py --dry-run                         # 실행할 명령만 출력

절차·소요 시간·기대 SHA256: docs/REPRODUCE.md. 데이터는 data/raw/ 에 배포 파일 그대로 둔다 (읽기만).
0) 입력 확인: data/raw 배포 파일, config/ 설정 사본 원본 SHA256 (.gitattributes로 바이트 보존).
   data/processed/{best_stage1_cfg.json, composition_mirror.csv}가 없으면 config/ 사본을 복사, 있으면 원본 SHA256이 같은지 확인.
1) python src/preprocess.py                    (data/raw → data/processed, --skip-preprocess면 건너뜀)
2) python src/train_final.py --name <E4 이름> --cfg data/processed/best_stage1_cfg.json
       --composition data/processed/composition_mirror.csv --seeds 7,42,123,2024,31337
   (같은 이름의 출력이 이미 있으면 train_final이 학습 전에 멈춘다 → 이 스크립트도 멈춤)
3) python src/make_dg_submission.py --src <E4 이름> --name <DG 이름>   (끝에 check_submission·selftest 포함)
4) 두 제출 폴더마다 python src/check_submission.py <폴더>,
   python tools/official_validator.py --composition … --forecast … --data data/raw
5) SHA256 비교: 기대 해시는 Windows에서 만든 파일 기준 (pandas가 운영체제 줄바꿈으로 CSV를 씀).
   실행 OS가 Windows면 원본 바이트 해시가 같아야 통과 (LF 해시만 같으면 실패).
   OS가 다를 때만 줄바꿈을 LF로 맞춘 해시로 비교하고 "[주의] OS가 달라 줄바꿈 맞춘 해시로 비교"를 출력.
단계가 실패하면(종료 코드 ≠ 0) 그 자리에서 멈춘다. 종료 코드: 0 = 모두 통과·해시 일치, 1 = 단계 실패, 3 = 해시 다름.
"""
from __future__ import annotations
import argparse, hashlib, os, platform, shutil, subprocess, sys, time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW, PROC, CONF = (os.path.join(ROOT, *p) for p in (("data", "raw"), ("data", "processed"), ("config",)))
SUB = os.path.join(ROOT, "outputs", "submissions")
SEEDS = "7,42,123,2024,31337"
RAW_FILES = ["sites.csv", "smp.csv", "train/generation.parquet", "train/smp.csv", "train/forecast_wa.parquet",
             "train/forecast_wb.parquet", "train/observed_wa.parquet", "train/observed_wb.parquet",
             "test/forecast_wa.parquet", "test/forecast_wb.parquet"]
# config/ 사본 (원본 바이트 SHA256, LF로 맞춘 SHA256)
CONFIG = {"best_stage1_cfg.json": ("7E35B68695EF7C15509531670E097465E7A8687D03E0BA10A3F1431E8F712F07",
                                   "20F269508667AE005B83EDFD85E359CDDF2E71150722E6AB72FD8BA9A132D11F"),
          "composition_mirror.csv": ("CE8A2F446EFE936ADD72A3896F4F3EC41831BDFBD667830641DFB552EBBC90EE",
                                     "89F59DB99920A30D4244684118D8966405E8008D240483D0BD1DD22ACC2283FA")}
# 2026-10-05·10-11 생성한 제출 파일 (e4ens5_mirror, e4ens5_mirror_dg). Windows 11, docs/REPRODUCE.md
EXPECTED_OS = "Windows"                              # 기대 해시를 만든 OS (platform.system() 값)
EXPECTED = {("E4", "forecast"): ("E962C6AD12658E4BE6B27DC58481D42EC02A68B982AE3D83573851421788ED1D",
                                 "031DEA44DC7AD02C5197A243BD32E3ECF15C13FEF05436778C69134543B47160"),
            ("E4", "composition"): CONFIG["composition_mirror.csv"],
            ("DG", "forecast"): ("0DE387AB975ECBF49B366F9C2D838F5D28A76E3AB19D27ED96486345AAF977DA",
                                 "0148CDD3B5229A90E83146690CE52AB99CCADF7C92B15CB54D7EE0063EE4AEA0"),
            ("DG", "composition"): CONFIG["composition_mirror.csv"]}


def hashes(path: str) -> tuple[str, str]:
    b = open(path, "rb").read()
    return hashlib.sha256(b).hexdigest().upper(), hashlib.sha256(b.replace(b"\r\n", b"\n")).hexdigest().upper()


def same_os() -> bool:
    """실행 OS가 기대 해시를 만든 OS와 같은지 (같으면 원본 해시로만 비교)."""
    return platform.system() == EXPECTED_OS


def fmt(sec: float) -> str:
    return f"{int(sec // 60)}분 {int(sec % 60):02d}초"


def check_inputs(dry: bool) -> None:
    miss = [f for f in RAW_FILES if not os.path.exists(os.path.join(RAW, f))]
    if miss:
        sys.exit(f"[중단] data/raw 배포 파일 없음: {miss}")
    for name, want in CONFIG.items():
        src, dst = os.path.join(CONF, name), os.path.join(PROC, name)
        if hashes(src)[0] != want[0]:                # config/는 .gitattributes(-text)로 바이트 보존 → 원본 해시
            sys.exit(f"[중단] config/{name} 원본 SHA256이 기대와 다름 ({hashes(src)[0]})")
        if os.path.exists(dst):
            if hashes(dst)[0] != want[0]:            # config/에서 바이트 그대로 복사한 파일 → 원본 해시
                sys.exit(f"[중단] data/processed/{name}가 config/ 사본과 바이트가 다름 → 확인 필요 (덮어쓰지 않음)")
            print(f"  data/processed/{name}: config/ 사본과 같음")
        elif dry:
            print(f"  (dry-run) config/{name} → data/processed/{name} 복사 예정")
        else:
            os.makedirs(PROC, exist_ok=True)
            shutil.copyfile(src, dst)
            print(f"  config/{name} → data/processed/{name} 복사")
    print(f"  data/raw 배포 파일 {len(RAW_FILES)}개 있음, config/ 사본 2개 원본 SHA256 일치", flush=True)


def run_step(label: str, args: list[str], dry: bool, times: list) -> None:
    cmd = [sys.executable] + args
    print(f"\n== {label} ==\n  $ python {' '.join(args)}", flush=True)
    if dry:
        return
    t0 = time.time()
    rc = subprocess.run(cmd, cwd=ROOT, env={**os.environ, "PYTHONIOENCODING": "utf-8"}).returncode
    times.append((label, time.time() - t0, rc))
    print(f"  → 종료 코드 {rc}, {fmt(time.time() - t0)}", flush=True)
    if rc != 0:
        summary(times)
        sys.exit(f"[중단] {label} 실패 (종료 코드 {rc})")


def summary(times: list) -> None:
    print("\n=== 단계별 소요 시간 ===")
    for label, sec, rc in times:
        print(f"  {label:<42} {fmt(sec):>9}  종료 코드 {rc}")
    print(f"  {'합계':<42} {fmt(sum(t[1] for t in times)):>9}", flush=True)


def compare(names: dict) -> bool:
    print(f"\n=== SHA256 비교 (기대값 = 2026-10-05·10-11 {EXPECTED_OS}에서 생성한 제출 파일) ===")
    raw_mode = same_os()
    if raw_mode:
        print(f"  실행 OS {platform.system()} = 기대 해시 OS → 원본 해시가 같아야 통과 (LF 해시만 같으면 실패)")
    else:
        print(f"  [주의] OS가 달라 줄바꿈 맞춘 해시로 비교 (기대 해시 OS {EXPECTED_OS}, 실행 OS {platform.system()})")
    ok = True
    for (role, kind), (w_raw, w_lf) in EXPECTED.items():
        got_raw, got_lf = hashes(os.path.join(SUB, names[role], f"{kind}.csv"))
        same = got_raw == w_raw if raw_mode else got_lf == w_lf
        ok &= same
        print(f"  {names[role]}/{kind}.csv  원본 {got_raw[:16]} (기대 {w_raw[:16]}) | LF {got_lf[:16]} (기대 {w_lf[:16]})"
              f" → {'일치' if same else '다름'} ({'원본' if raw_mode else 'LF'} 해시 기준)")
    if not ok:
        print("  해시가 다르면 docs/REPRODUCE.md '해시가 다를 때'를 따른다 (forecast_kwh 최대 절대 차이 확인).")
    return ok


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="e4ens5_mirror", help="E4 제출 폴더 이름")
    ap.add_argument("--dg-name", default="e4ens5_mirror_dg", help="DG 제출 폴더 이름")
    ap.add_argument("--skip-preprocess", action="store_true", help="data/processed가 이미 있으면 전처리 건너뜀")
    ap.add_argument("--dry-run", action="store_true", help="실행할 명령만 출력")
    a = ap.parse_args()
    names = {"E4": a.name, "DG": a.dg_name}
    print(f"재현 실행: E4 {a.name}, DG {a.dg_name}, 시드 {SEEDS} | Python {sys.version.split()[0]}", flush=True)
    for n in names.values():
        if os.path.exists(os.path.join(SUB, n)) and not a.dry_run:
            sys.exit(f"[중단] 출력 폴더가 이미 있음 (덮어쓰지 않음): outputs/submissions/{n} → 다른 이름을 --name·--dg-name으로")

    print("\n== 0) 입력 확인 ==", flush=True)
    check_inputs(a.dry_run)
    times: list = []
    if not a.skip_preprocess:
        run_step("1) 전처리 preprocess", ["src/preprocess.py"], a.dry_run, times)
    run_step("2) 전체 기간 재학습·평가 구간 예측 train_final",
             ["src/train_final.py", "--name", a.name, "--cfg", "data/processed/best_stage1_cfg.json",
              "--composition", "data/processed/composition_mirror.csv", "--seeds", SEEDS, "--local-s", "NA(run_all)"],
             a.dry_run, times)
    run_step("3) [DG] 후처리 make_dg_submission", ["src/make_dg_submission.py", "--src", a.name, "--name", a.dg_name],
             a.dry_run, times)
    for role in ("E4", "DG"):
        d = f"outputs/submissions/{names[role]}"
        run_step(f"4) 검사 check_submission ({names[role]})", ["src/check_submission.py", d], a.dry_run, times)
        run_step(f"4) 공식 검증기 official_validator ({names[role]})",
                 ["tools/official_validator.py", "--composition", f"{d}/composition.csv",
                  "--forecast", f"{d}/forecast.csv", "--data", "data/raw"], a.dry_run, times)
    if a.dry_run:
        return 0
    summary(times)
    return 0 if compare(names) else 3


if __name__ == "__main__":
    sys.exit(main())

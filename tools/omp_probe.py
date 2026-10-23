"""OMP_NUM_THREADS가 LightGBM(num_threads=0)에 적용되는지 짧은 시험 (Windows 전용). 합성 데이터만 사용 (원본 데이터 안 읽음).

    $env:OMP_NUM_THREADS="4"; python tools/omp_probe.py      # 환경변수 없이 / 4 / 1로 각각 실행해 비교

CPU 시간 ÷ 벽시계 시간 = 평균 동시 실행 스레드 수 근사. 학습 중 프로세스 OS 스레드 수도 셈 (Toolhelp32).
vcomp omp_get_max_threads = LightGBM Windows 빌드가 쓰는 MSVC OpenMP 런타임의 기본 스레드 수."""
import ctypes, ctypes.wintypes as wt, os, sys, threading, time
import numpy as np
import lightgbm as lgb

PARAMS = dict(learning_rate=0.06, num_leaves=127, min_data_in_leaf=200, bagging_fraction=0.8, bagging_freq=1,
              feature_fraction=0.8, verbose=-1, num_threads=0, seed=42, deterministic=True, force_row_wise=True,
              objective="l1")


class TE32(ctypes.Structure):
    _fields_ = [("dwSize", wt.DWORD), ("cntUsage", wt.DWORD), ("th32ThreadID", wt.DWORD),
                ("th32OwnerProcessID", wt.DWORD), ("tpBasePri", ctypes.c_long), ("tpDeltaPri", ctypes.c_long),
                ("dwFlags", wt.DWORD)]


def os_threads() -> int:
    k = ctypes.windll.kernel32
    snap = k.CreateToolhelp32Snapshot(0x4, 0)
    e = TE32(); e.dwSize = ctypes.sizeof(TE32)
    pid, n = os.getpid(), 0
    ok = k.Thread32First(snap, ctypes.byref(e))
    while ok:
        n += e.th32OwnerProcessID == pid
        ok = k.Thread32Next(snap, ctypes.byref(e))
    k.CloseHandle(snap)
    return n


def main():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(300_000, 60)).astype(np.float32)
    y = X[:, :5].sum(axis=1) + rng.normal(size=len(X))
    ds = lgb.Dataset(X, y, free_raw_data=False)
    peak = [os_threads()]
    stop = threading.Event()

    def watch():
        while not stop.is_set():
            peak[0] = max(peak[0], os_threads()); time.sleep(0.2)

    th = threading.Thread(target=watch, daemon=True); th.start()
    w0, c0 = time.perf_counter(), time.process_time()
    b = lgb.train(PARAMS, ds, num_boost_round=150)
    wall, cpu = time.perf_counter() - w0, time.process_time() - c0
    stop.set(); th.join()
    try:
        omp = ctypes.CDLL("vcomp140").omp_get_max_threads()
    except Exception as ex:
        omp = f"조회 실패 ({ex})"
    p = b.predict(X[:1000])
    print(f"OMP_NUM_THREADS={os.environ.get('OMP_NUM_THREADS', '(없음)')} | vcomp omp_get_max_threads={omp} | "
          f"벽시계 {wall:.1f}초, CPU {cpu:.1f}초, CPU/벽시계 {cpu / wall:.2f} | 학습 중 최대 OS 스레드 {peak[0]} | "
          f"예측 합 {p.sum():.10f}")


if __name__ == "__main__":
    main()

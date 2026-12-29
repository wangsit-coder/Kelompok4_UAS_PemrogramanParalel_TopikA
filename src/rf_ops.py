import numpy as np
import scipy.fft
import numba
from numba import njit, prange

def fft_sequential(x: np.ndarray) -> np.ndarray:
    return np.fft.fft(x)

def fft_parallel_cpu(x: np.ndarray, workers: int) -> np.ndarray:
    return scipy.fft.fft(x, workers=workers)

@njit(fastmath=False)
def correlate_sequential(x: np.ndarray, h: np.ndarray) -> np.ndarray:
    N, M = len(x), len(h)
    out_len = N - M + 1
    out = np.empty(out_len, dtype=np.complex64)
    for i in range(out_len):
        acc = np.complex64(0.0 + 0.0j)
        for j in range(M):
            acc += x[i + j] * np.conj(h[j])
        out[i] = acc
    return out

@njit(parallel=True, fastmath=False)
def correlate_parallel_cpu(x: np.ndarray, h: np.ndarray) -> np.ndarray:
    N, M = len(x), len(h)
    out_len = N - M + 1
    out = np.empty(out_len, dtype=np.complex64)
    for i in prange(out_len):
        acc = np.complex64(0.0 + 0.0j)
        for j in range(M):
            acc += x[i + j] * np.conj(h[j])
        out[i] = acc
    return out

def normalized_rel_error(ref: np.ndarray, target: np.ndarray) -> float:
    return float(np.linalg.norm(ref - target) / np.linalg.norm(ref))

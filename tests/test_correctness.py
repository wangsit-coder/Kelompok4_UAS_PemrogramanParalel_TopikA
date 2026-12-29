import unittest
import numpy as np
import numba
from src.rf_ops import (
    fft_sequential,
    fft_parallel_cpu,
    correlate_sequential,
    correlate_parallel_cpu,
    normalized_rel_error,
)

class TestRFCorrectness(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(123)
        self.x = (rng.standard_normal(5000) + 1j * rng.standard_normal(5000)).astype(np.complex64)
        self.h = self.x[:128].copy()

    def test_fft_parallel_accuracy(self):
        ref = fft_sequential(self.x)
        for p in [1, 2, 4, 8]:
            out = fft_parallel_cpu(self.x, workers=p)
            err = normalized_rel_error(ref, out)
            self.assertLess(err, 1e-4, f"FFT error terlalu besar pada p={p}: {err}")

    def test_correlation_parallel_accuracy(self):
        ref = correlate_sequential(self.x, self.h)
        for p in [1, 2, 4, 8]:
            numba.set_num_threads(p)
            out = correlate_parallel_cpu(self.x, self.h)
            err = normalized_rel_error(ref, out)
            self.assertLess(err, 1e-4, f"Correlation error terlalu besar pada p={p}: {err}")

if __name__ == "__main__":
    unittest.main()

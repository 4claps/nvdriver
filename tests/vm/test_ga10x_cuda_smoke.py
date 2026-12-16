"""Check the first GA10x smoke verdict with CPU-only CUDA replies."""

import contextlib
import ctypes
import io
import unittest
from unittest.mock import patch

from tools.vm import ga10x_cuda_smoke as smoke


class StopAfterVector(Exception):
    pass


class VectorCuda:
    def __init__(self, corrupt=None, elapsed=0.25):
        self.inputs = []
        self.corrupt = corrupt
        self.elapsed = elapsed

    def __getattr__(self, name):
        if name.startswith("cu"):
            return lambda *args: 0
        raise AttributeError(name)

    def cuMemAlloc_v2(self, address, size):
        if size == 4:  # The atomic test starts here.
            raise StopAfterVector
        return 0

    def cuMemcpyHtoDAsync_v2(self, device, host, size, stream):
        self.inputs.append(host)
        return 0

    def cuMemcpyDtoHAsync_v2(self, host, device, size, stream):
        a, b = self.inputs
        for i in range(len(host)):
            host[i] = a[i] + b[i]
        if self.corrupt is not None:
            index, value = self.corrupt
            host[index] = value
        return 0

    def cuEventElapsedTime(self, output, start, end):
        ctypes.cast(output, ctypes.POINTER(ctypes.c_float))[0] = self.elapsed
        return 0


class VectorSmokeTests(unittest.TestCase):
    def run_vector(self, **kwargs):
        output = io.StringIO()
        with patch.object(smoke, "load_cuda", return_value=VectorCuda(**kwargs)), contextlib.redirect_stdout(output):
            try:
                smoke.main()
            except StopAfterVector:
                return output.getvalue()

    def test_correct_readback_reaches_atomic_test(self):
        self.assertIn("VEC_ADD_D2D_EVENT: OK elapsed_ms=0.250", self.run_vector())
        self.assertIn("VEC_ADD_D2D_EVENT: OK elapsed_ms=0.000", self.run_vector(elapsed=0.0))

    def test_corruption_at_vector_endpoints_and_interior(self):
        for index, value in ((0, -1), (8192, float("nan")), (32768, -1), (65534, float("inf")), (65535, -1)):
            with self.subTest(index=index), self.assertRaisesRegex(RuntimeError, f"vec_add mismatch at {index}:"):
                self.run_vector(corrupt=(index, value))

    def test_invalid_event_time(self):
        for elapsed in (-1.0, float("inf"), float("nan")):
            with self.subTest(elapsed=elapsed), self.assertRaisesRegex(RuntimeError, "elapsed"):
                self.run_vector(elapsed=elapsed)

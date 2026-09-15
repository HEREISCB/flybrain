"""The numba CPU kernels (flybrain/cpu.py) against the torch path they replace, within float32 tolerance.

No MaleCNS data, cache or GPU needed. Bit-identity is not expected (different summation/contraction order,
as with the Metal and CUDA kernels); reference-hash tests pin the torch path instead.
"""
import unittest

import numpy as np
import scipy.sparse as sp
import torch

import flybrain.cpu as cpu
from flybrain.fly import FlyBrain

from test_control import graph


@unittest.skipUnless(cpu.AVAILABLE, "numba is not installed")
class NumbaKernelTests(unittest.TestCase):
    def setUp(self):
        self._saved = cpu.ENABLED

    def tearDown(self):
        cpu.ENABLED = self._saved

    def test_csr_matches_scipy_for_batches_and_vectors(self):
        rng = np.random.default_rng(0)
        M = sp.random(500, 300, density=0.03, format="csr", random_state=1, dtype=np.float32)
        M[3, :] = rng.standard_normal(300).astype(np.float32)          # one dense row: unbalanced chunks
        x = rng.standard_normal((4, 300)).astype(np.float32)
        A = cpu.NumbaCSR(M)
        np.testing.assert_allclose(A.matvec(torch.from_numpy(x)).numpy(), (M @ x.T).T, rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(A.matvec(torch.from_numpy(x[1])).numpy(), M @ x[1], rtol=1e-5, atol=1e-5)
        T = torch.sparse_csr_tensor(torch.from_numpy(M.indptr.astype(np.int64)), torch.from_numpy(M.indices.astype(np.int64)),
                                    torch.from_numpy(M.data), size=M.shape)
        np.testing.assert_allclose(cpu.NumbaCSR.from_torch(T).matvec(torch.from_numpy(x)).numpy(), (M @ x.T).T,
                                   rtol=1e-5, atol=1e-5)

    def test_ray_tracer_matches_torch(self):
        from flybrain.world import make_room
        w, info = make_room(0)
        w.device = torch.device("cpu"); w._pack()
        rng = np.random.default_rng(2)
        o = torch.tensor(np.tile([[-0.5, 0.05, info["table_top_z"] + 0.0012]], (3000, 1)), dtype=torch.float32)
        d = torch.from_numpy(rng.standard_normal((3000, 3)).astype(np.float32)); d = d / d.norm(dim=1, keepdim=True)
        err = (cpu.trace_rays(w, o, d) - w._trace(o, d)).abs().amax(dim=1)
        # float64 in numba vs float32 in torch: a ray landing on a pattern-cell edge can pick the other colour,
        # so compare per ray and allow a handful of edge flips (the Metal kernel has the same property).
        self.assertLess(float(err.median()), 1e-5)
        self.assertGreater(float((err < 1e-3).float().mean()), 0.995)

    def run_brain(self, numba: bool):
        cpu.ENABLED = numba
        fb = FlyBrain(graph(), device="cpu", seed=4)
        self.assertEqual(fb.brain.numba, numba)
        fb.brain.drive[0, 2] = 25.0                                    # deterministic input, no Poisson draws
        counts = []
        for _ in range(40):
            fb.step(1.0)
            counts.append(fb.brain.spike_counts.clone())
        return fb, torch.stack(counts)

    def test_lif_matches_torch_with_deterministic_drive(self):
        a, ca = self.run_brain(False)
        b, cb = self.run_brain(True)
        torch.testing.assert_close(cb, ca, rtol=0, atol=0)             # same spikes
        torch.testing.assert_close(b.brain.v, a.brain.v, rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(b.brain.rate, a.brain.rate, rtol=1e-4, atol=1e-3)
        self.assertGreater(float(cb[-1].sum()), 0)

    def test_numba_resume_is_bit_exact(self):
        cpu.ENABLED = True
        fb = FlyBrain(graph(), device="cpu", seed=4)
        fb.stimulate([2], 150, 20)                                     # Poisson forcing: the subset draws
        fb.step(1); state = fb.state_dict()
        fb.step(10); expected = fb.state_dict()
        fb.load_state_dict(state); fb.step(10); actual = fb.state_dict()
        for k in expected["brain"]:
            torch.testing.assert_close(actual["brain"][k], expected["brain"][k], rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()

"""GPU tests: the fused conv kernel matches Transformers' own path bit for bit.

Skipped without CUDA. The whole-model check is test_gpu_parity.py, which runs the fast forward
by default (set ROUTER_FAST_FORWARD=off for the stock one).
"""

import importlib.util
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parent
try:
    import torch

    CUDA = torch.cuda.is_available()
except ImportError:
    CUDA = False

KEY, VALUE = 2048, 2048  # router-1's q/k and v widths
CHANNELS = 2 * KEY + VALUE


@unittest.skipUnless(CUDA, "needs a CUDA GPU")
class FusedConvTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        spec = importlib.util.spec_from_file_location("router_service", ROOT / "service.py")
        service = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = service
        spec.loader.exec_module(service)  # puts the vendored packages on sys.path
        sys.path.insert(0, str(ROOT))
        import gdn_conv

        cls.gdn_conv = gdn_conv

    def test_bit_identical_on_random_inputs(self):
        generator = torch.Generator(device="cuda").manual_seed(0)
        weight = (torch.randn((CHANNELS, 1, 4), generator=generator, device="cuda") * 0.5).bfloat16()
        for batch, length in ((1, 1), (1, 3), (1, 4), (1, 63), (1, 1000), (2, 1024), (4, 333), (16, 4000)):
            with self.subTest(batch=batch, length=length):
                x = (torch.randn((batch, length, CHANNELS), generator=generator, device="cuda") * 2).bfloat16()
                want = self.gdn_conv.reference_conv_silu_split(x, weight, KEY, VALUE)
                got = self.gdn_conv.conv_silu_split(x, weight, KEY, VALUE)
                for g, w in zip(got, want):
                    self.assertTrue(torch.equal(g, w))

    def test_silu_matches_on_every_bf16_input(self):
        # Weights [0, 0, 0, 1] and one token per sequence make the conv output the input value
        # itself, so SiLU sees each of the 65,536 bf16 bit patterns once.
        rows = -(-65536 // CHANNELS)
        flat = torch.zeros(rows * CHANNELS, dtype=torch.int16)
        flat[:65536] = torch.arange(65536, dtype=torch.int32).to(torch.int16)
        every_bf16 = flat.view(torch.bfloat16).reshape(rows, 1, CHANNELS).cuda()
        identity = torch.zeros((CHANNELS, 1, 4), dtype=torch.bfloat16, device="cuda")
        identity[:, :, 3] = 1.0
        want = self.gdn_conv.reference_conv_silu_split(every_bf16, identity, KEY, VALUE)
        got = self.gdn_conv.conv_silu_split(every_bf16, identity, KEY, VALUE)
        for g, w in zip(got, want):
            self.assertTrue(torch.equal(g.view(torch.int16), w.view(torch.int16)))


if __name__ == "__main__":
    unittest.main()

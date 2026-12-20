"""CPU-only unit tests for the BCH(7,4)x9 payload codec.

Run from the repository root:
    python -m unittest discover -s tests -v
"""
import os
import sys
import unittest

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "src"))

from ecc import (MSG_BITS, CODE_BITS, BLOCKS, encode_36_to_64,
                 decode_64_to_36, compute_bch_ber)


class TestBCHCodec(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        self.msg = rng.integers(0, 2, MSG_BITS).astype(int)

    def test_shape_and_padding(self):
        cw = encode_36_to_64(self.msg)
        self.assertEqual(len(cw), CODE_BITS)
        self.assertEqual(int(cw[-1]), 0)

    def test_roundtrip_clean(self):
        cw = encode_36_to_64(self.msg)
        dec, ok, total = decode_64_to_36(cw.astype(int))
        self.assertEqual(total, BLOCKS)
        self.assertTrue(np.array_equal(dec, self.msg))
        bch_ber, raw_ber, _, _ = compute_bch_ber(self.msg, cw.astype(int))
        self.assertEqual(bch_ber, 0.0)
        self.assertEqual(raw_ber, 0.0)

    def test_single_error_per_block_is_corrected(self):
        cw = encode_36_to_64(self.msg).astype(int)
        for blk in range(BLOCKS):
            noisy = cw.copy()
            noisy[blk * 7] ^= 1
            dec, _, _ = decode_64_to_36(noisy)
            self.assertTrue(np.array_equal(dec, self.msg))

    def test_two_errors_in_one_block_cause_miscorrection(self):
        cw = encode_36_to_64(self.msg).astype(int)
        noisy = cw.copy()
        noisy[0] ^= 1
        noisy[1] ^= 1
        bch_ber, raw_ber, _, _ = compute_bch_ber(self.msg, noisy)
        self.assertGreater(raw_ber, 0.0)
        self.assertGreater(bch_ber, 0.0)


if __name__ == "__main__":
    unittest.main()

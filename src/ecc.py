"""BCH(7,4,1) end-to-end: 36-bit message -> BCH(7,4) x9 blocks = 63 bit + 1 pad = 64 bit.
Replaces the random 64-bit message in training/eval with BCH-encoded messages,
so the model learns to embed codewords that are error-correctable at decode time.
"""
import numpy as np
from galois import BCH as G_BCH, GF2

BCH7 = G_BCH(7, 4)
MSG_BITS = 36   # 9 blocks x 4 data bits
CODE_BITS = 64  # 9 blocks x 7 codeword bits + 1 pad
BLOCKS = 9

def encode_36_to_64(msg_36):
    """Encode 36-bit message → 64-bit BCH codeword for embedding."""
    assert len(msg_36) == MSG_BITS
    blocks = [msg_36[i*4:(i+1)*4] for i in range(BLOCKS)]
    bits = []
    for blk in blocks:
        enc = BCH7.encode(list(map(int, blk)))
        bits.extend(enc.tolist())
    return np.array(bits + [0], dtype=np.float32)  # 63 + 1 = 64

def decode_64_to_36(codeword_64):
    """BCH-decode 64-bit codeword → 36-bit message (9 blocks, corrects 1 error/block)."""
    blocks_ok = 0
    blocks_total = 0
    decoded_parts = []
    for i in range(BLOCKS):
        blk_bits = codeword_64[i*7:(i+1)*7]
        try:
            dec = BCH7.decode(GF2(list(map(int, blk_bits))))
            decoded_parts.extend(dec.tolist())
            blocks_ok += 1
        except Exception:
            decoded_parts.extend(blk_bits[:4].tolist())  # uncorrectable: take first 4 bits
        blocks_total += 1
    return np.array(decoded_parts, dtype=int), blocks_ok, blocks_total

def compute_bch_ber(msg_36, decoded_64):
    """Raw BER on the 36 message bits vs BCH-corrected BER."""
    raw_codeword_bits = [decoded_64[i*7:(i+1)*7] for i in range(BLOCKS)]
    raw_msg = np.concatenate([b[:4] for b in raw_codeword_bits])
    raw_ber = float(np.mean(np.array(msg_36) != raw_msg))
    corrected_msg, ok, total = decode_64_to_36(decoded_64)
    bch_ber = float(np.mean(np.array(msg_36) != corrected_msg))
    return bch_ber, raw_ber, ok, total

def generate_random_message():
    return np.random.randint(0, 2, MSG_BITS).astype(np.float32)

def generate_bch_codeword(msg_36=None):
    if msg_36 is None:
        msg_36 = generate_random_message()
    return encode_36_to_64(msg_36), msg_36

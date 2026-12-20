"""Independent numerical challenge for the frozen Devonn client. No ADB or adapter imports."""

import hashlib
import json

import numpy as np

CLIENT = "f3df99918b3c4fcb3c4809999ecf0dae22838a4c3a11981579fa82517999a3bd"
SOURCE = "2342fc8a4e971cbd01f52fbc7d6467491752462b9bfd1f26a34795a4b70ce429"
FACTORY = "ede8cfbb594ba349ad7ed4f500ce2c217f28fb76249c5a7814df04e2c84b119e"
MAP_BYTES = 90 * 120 * 16


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def cases(seed):
    """Use shuffled exhaustive ordered pairs; fill the spare sites with duplicates."""
    rng = np.random.PCG64(seed)
    order = np.argsort(rng.random_raw(128**2))
    pairs = np.concatenate([order, order[:2*90*120 - len(order)]]).reshape(2, 90, 120)
    ab, other = np.stack((pairs >> 7, pairs & 127), axis=-1)
    mix = np.array([[16, 0], [0, 16], [15, 11], [16, -9], [-7, 16], [-1, 13], [9, 8], [5, 7]])
    filters = np.zeros((16, 8, 3, 3), dtype=np.int64)
    # Direct witnesses of every hidden unit, a signed difference and a saturating sum.
    filters[:8, :, 1, 1] = 16*np.eye(8, dtype=np.int64)
    filters[8:10, :2, 1, 1] = [[-16, 16], [16, 16]]
    for c in range(10, 16):
        sites = np.argsort(rng.random_raw(72))[:30]
        filters[c].flat[sites] = [1]*21 + [-1]*9
    filters[12, 5, 2, 0] = 0
    tapped = filters.copy()
    tapped[12, 5, 2, 0] = 1
    flipped = ab.copy()
    flipped[43, 61, 0] ^= 64
    perm = [3, 5, 0, 7, 1, 6, 2, 4]
    return {
        "base": (ab, mix, filters),
        "one-tap": (ab, mix, tapped),
        "one-bit": (flipped, mix, filters),
        "permute": (ab, mix[perm], filters[:, perm]),
        "other-pairs": (other, mix, filters),
        "zero-mix": (ab, np.zeros_like(mix), filters),
        "repeat": (ab, mix, filters),
    }


def wire(x, m, w):
    require(x.shape == (90, 120, 2) and x.min() >= 0 and x.max() <= 127, "bad challenge samples")
    require(m.shape == (8, 2) and w.shape == (16, 8, 3, 3), "bad challenge weight shape")
    require(np.abs(m).max() <= 16 and np.abs(w).max() <= 16 and
            np.abs(w).sum(axis=(1, 2, 3)).max() <= 32, "bad challenge weights")
    return x.transpose(2, 0, 1).astype("u1").tobytes() + m.astype("i1").tobytes() + w.astype("i1").tobytes()


def coefficients(m, w):
    """Build native weights as arrays; split ports by a matrix transpose."""
    a = np.zeros((3, 16, 3, 3), dtype=np.int64)
    for channel in range(16):
        a[:, channel, 1 + channel//8, 1 + int(channel % 8 >= 6)] = [96, 96, 64]
    b = np.zeros((16, 16, 3, 3), dtype=np.int64)
    b[:, :, 1, 1] = np.kron(m.T, np.outer([6, 6, 6, 6, 4, 4, 4, 4], [1, 1]))
    c = 4*w.transpose(1, 0, 2, 3).repeat(2, axis=0)
    return b"".join(np.pad(layer.reshape(-1), (0, tail)).reshape(-1, 2, 16)
                    .transpose(1, 0, 2).astype("i1").tobytes()
                    for layer, tail in ((a, 48), (b, 32), (c, 32)))


def spatial(h, w):
    border = np.pad(h, ((1, 1), (1, 1), (0, 0)))
    windows = np.lib.stride_tricks.sliding_window_view(border, (3, 3), axis=(0, 1))
    return windows.reshape(90, 120, -1) @ w.reshape(16, -1).T


def quantize(acc):
    # Independent of the scalar (s+8)//16 implementation: handle ties explicitly.
    q, r = np.divmod(acc, 16)
    return np.clip(q + (r >= 8), 0, 127)


def predict(x, m, w):
    source = np.full((360, 480, 2), 128, dtype="u1")
    digits = np.stack((x >> 2, x & 3), axis=-1)
    for p in range(2):
        for d in range(2):
            source[p::4, d::4, 0] = 128 + 4*digits[:, :, p, d]
    pyramid = b"".join(source[::s, ::s, 0].tobytes()*3 for s in (1, 2, 4))
    encoded = np.zeros((180, 240, 16), dtype="u1")
    encoded[::2, ::2] = digits.reshape(90, 120, 4).repeat([6, 2, 6, 2], axis=2)
    hidden = quantize(x @ m.T)
    out = quantize(spatial(hidden, w))
    payload = pyramid + encoded.tobytes() + hidden.repeat(2, axis=2).astype("u1").tobytes() + out.astype("u1").tobytes()
    return source.tobytes(), payload


def predictions(seed, factory):
    require(sha(factory) == FACTORY, "wrong factory coefficients")
    plan = {"client_sha256": CLIENT, "seed": str(seed), "cases": {}}
    for name, args in cases(seed).items():
        message = wire(*args)
        frame, data = predict(*args)
        patch = coefficients(*args[1:])
        require(len(patch) == 5152, "wrong patch size")
        plan["cases"][name] = {
            "wire_sha256": sha(message), "yuyv_sha256": sha(frame), "packed_sha256": sha(patch),
            "native_kernel_sha256": sha(factory[:326400] + patch + factory[331552:]),
            "readback_sha256": sha(data), "loop65_sha256": sha(data[-2*MAP_BYTES:-MAP_BYTES]),
            "loop66_sha256": sha(data[-MAP_BYTES:]),
        }
    return json.dumps(plan, sort_keys=True, indent=2).encode() + b"\n"


def check_relations(results):
    """Only the measured bytes enter these checks. No arithmetic oracle needed."""
    def maps(name):
        v = np.frombuffer(results[name], "u1")
        return (v[:680400], v[680400:-2*MAP_BYTES].reshape(180, 240, 16),
                v[-2*MAP_BYTES:-MAP_BYTES].reshape(90, 120, 16), v[-MAP_BYTES:].reshape(90, 120, 16))

    p, e, h, o = maps("base")
    require(results["base"] == results["repeat"], "repeat differs")
    for name in ("base", "other-pairs"):
        _, _, hidden, out = maps(name)
        require(np.array_equal(hidden, out[:, :, :8].repeat(2, axis=2)), "hidden identity witnesses differ")
        a, b = out[:, :, 0].astype(int), out[:, :, 1].astype(int)
        require(np.array_equal(out[:, :, 8], np.maximum(b-a, 0)) and
                np.array_equal(out[:, :, 9], np.minimum(a+b, 127)), "difference or sum witness failed")
    tp, te, th, to = maps("one-tap")
    require(all(np.array_equal(a, b) for a, b in ((p, tp), (e, te), (h, th))), "tap affected an upstream tensor")
    changed = np.argwhere(to != o)
    require(len(changed) and np.all(changed[:, 2] == 12) and np.all(to >= o), "tap affected another channel")
    require(not np.any(to[-1] != o[-1]) and not np.any(to[:, 0] != o[:, 0]), "tap crossed padded boundary")
    # One added bottom-left tap can increase a value by at most ceil(H/16).
    # Away from clipping it must increase it by at least floor(H/16).
    neighbor = h[1:, :-1, 10].astype(int)
    old, new = o[:-1, 1:, 12], to[:-1, 1:, 12]
    delta = new.astype(int) - old
    interior = (old > 0) & (new < 127)
    require(np.all(delta <= (neighbor+15)//16) and np.all(delta[interior] >= neighbor[interior]//16),
            "tap response inconsistent with measured hidden neighbor")
    bp, be, bh, bo = maps("one-bit")
    # The high digit of A is aligned with all three pyramid sampling grids.
    changed_pyramid = bp ^ p
    require(np.count_nonzero(changed_pyramid) == 9 and np.count_nonzero(changed_pyramid == 64) == 9,
            "one bit should change that bit in each of nine planes")
    for before, after, y, x, radius in ((e, be, 86, 122, 0), (h, bh, 43, 61, 0), (o, bo, 43, 61, 1)):
        coords = np.argwhere(np.any(before != after, axis=2))
        require(len(coords) and np.max(abs(coords - [y, x])) <= radius, "nonlocal bit response")
    pp, pe, ph, po = maps("permute")
    require(np.array_equal(pp, p) and np.array_equal(pe, e) and np.array_equal(po, o), "permutation leaked")
    require(np.any(ph != h) and np.array_equal(ph, h[:, :, [6, 7, 10, 11, 0, 1, 14, 15, 2, 3, 12, 13, 4, 5, 8, 9]]),
            "hidden units did not move")
    zp, ze, zh, zo = maps("zero-mix")
    require(np.array_equal(zp, p) and np.array_equal(ze, e) and not zh.any() and not zo.any(), "zero control failed")
    # The two identity witnesses must jointly cover every possible ordered input pair.
    ab = np.vstack([o[:, :, :2], maps("other-pairs")[-1][:, :, :2]]).astype(np.int64)
    require(ab.max() <= 127 and len(np.unique(ab[:, :, 0]*128 + ab[:, :, 1])) == 16384,
            "incomplete pair coverage")
    return {"tap_changed_bytes": len(changed), "bit_changed_bytes": int(np.count_nonzero(bo != o)),
            "bit_changed_pixels": int(np.count_nonzero(np.any(bo != o, axis=2))),
            "permuted_hidden_bytes": int(np.count_nonzero(ph != h)), "ordered_pairs": 16384}


def alternatives(x, m, w, measured):
    """Count disagreements with plausible wrong models on the same recorded base job."""
    out = np.frombuffer(measured[-MAP_BYTES:], "u1").reshape(90, 120, 16)
    # For second-stage alternatives, use the measured hidden values directly.
    h = np.frombuffer(measured[-2*MAP_BYTES:-MAP_BYTES], "u1").reshape(90, 120, 16)[:, :, ::2].astype("i8")
    a = spatial(h, w)
    wrong = {
        "all_zero": np.zeros_like(out),
        "swap_inputs": quantize(spatial(quantize(x[:, :, ::-1] @ m.T), w)),
        "skip_hidden_rounding_and_clamp": np.clip((spatial(x @ m.T, w) + 128) // 256, 0, 127),
        "reverse_kernel": quantize(spatial(h, w[:, :, ::-1, ::-1])),
        "drop_negative_weights": quantize(spatial(h, np.maximum(w, 0))),
        "truncate_output": np.clip(a // 16, 0, 127),
        "output_ties_to_even": np.clip(np.rint(a / 16), 0, 127),
        "omit_upper_saturation": np.maximum(0, (a+8) // 16),
    }
    counts = {name: int(np.count_nonzero(out != model)) for name, model in wrong.items()}
    require(all(counts.values()), "base vector could not distinguish an alternative")
    return counts

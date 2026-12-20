"""Scalar reference for the full single-plane filter bank, including embedded tiles."""

WIDTH, HEIGHT, CHANNELS = 120, 90, 16


def reference(pixels, weights):
    """Scatter each sample into its neighbors; zero padding, division by 16, then ReLU."""
    out = bytearray(WIDTH * HEIGHT * CHANNELS)
    for c in range(CHANNELS):
        acc = [0] * (WIDTH * HEIGHT)
        for t, coefficient in enumerate(weights[9*c:9*c+9]):
            if not coefficient:
                continue
            dy, dx = divmod(t, 3)
            for i, sample in enumerate(pixels):
                y, x = divmod(i, WIDTH)
                oy, ox = y + 1 - dy, x + 1 - dx
                if 0 <= oy < HEIGHT and 0 <= ox < WIDTH:
                    acc[oy*WIDTH + ox] += coefficient * sample
        out[c::CHANNELS] = bytes(max(0, v // 16) for v in acc)
    return bytes(out)

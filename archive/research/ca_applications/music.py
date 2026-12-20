"""One tick apart: two preparations, one clock, six pitches. Stdlib only."""

import argparse
import math
import struct
import wave
from collections import Counter
from pathlib import Path

from events import Frame, Grid, require
from inspection import play, words

BOARD = Grid(3, 3)
PITCHES = (62, 65, 67, 69, 72, 74)  # MIDI numbers; D minor pentatonic
RATE = 16000


def prepare(bits, delay):
    # The west neighbor fires at 0. Its southern counterpart fires at 0 or 1.
    inputs = [8, 0, 0, 0, 0, 0]
    inputs[delay] |= 2
    return Frame(BOARD, tuple(inputs), ()).run(bits)


def score():
    code = words(3)
    diffs = Counter()
    for start in range(512):
        a, b = (prepare(start, d) for d in (0, 1))
        differences = sum(i != j for i, j in zip(code[a.state], code[b.state]))
        require(bool(differences) == bool(a.mergers) and not b.mergers, "unexpected timing effect")
        require(sorted(code[a.state]) == sorted(code[b.state]), "pitch counts differed")
        diffs[differences] += 1
    print("changed positions per pair across all initial fields:", dict(sorted(diffs.items())))
    parts = []
    for delay in (0, 1):
        initial = prepare(8, delay)
        state = initial.state
        notes = []
        for _ in range(16):
            state, port = play(BOARD, state)
            notes.append(port)
        require(state == initial.state and bytes(notes) == code[state], "failed loop")
        print("delay, mergers, state, ports:", delay, initial.mergers, state, "".join(map(str, notes)))
        parts.append(notes)
    return parts


def render(path, first, second):
    """Four seconds per phrase: A, B, then both with A one octave down."""
    samples = [0.0]*(12*RATE)

    def phrase(start, notes, transpose, gain):
        for step, port in enumerate(notes):
            offset = start*RATE+step*(RATE//5)
            frequency = 440.0*2**((PITCHES[port]+transpose-69)/12)
            velocity = gain * (1.0 if step % 4 == 0 else .83)
            for i in range(4*RATE//5):
                t = i/RATE
                angle = math.tau*frequency*t
                envelope = min(1.0, 250*t, 40*(.8-t))*math.exp(-6*t)
                tone = math.sin(angle)+.3*math.sin(2*angle)+.15*math.sin(3*angle)*math.exp(-12*t)
                samples[offset+i] += velocity*envelope*tone

    phrase(0, first, 0, 1.0)
    phrase(4, second, 0, 1.0)
    phrase(8, first, -12, .65)
    phrase(8, second, 0, .75)
    scale = 26000/max(map(abs, samples))
    pcm = struct.pack(f"<{len(samples)}h", *(round(x*scale) for x in samples))
    with path.open("xb") as dst, wave.open(dst, "wb") as wav:
        wav.setparams((1, 2, RATE, len(samples), "NONE", "not compressed"))
        wav.writeframes(pcm)
    with wave.open(str(path), "rb") as wav:
        require(wav.getnframes() == 12*RATE and wav.readframes(12*RATE) == pcm, "wave mismatch")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wav", type=Path, help="write a new WAV file, never overwrite")
    args = parser.parse_args()
    voices = score()
    if args.wav:
        render(args.wav, *voices)

// The shift distances and masks are fixed wires. A bit of a mask is
// one training row. All 64 rows in a block advance in parallel.
#include "cells.h"

inline Mask broadcast(Mask low) {
    for (unsigned d = 1; d < 64; d <<= 1) low ^= low << d;
    return low;
}

inline Word any_lane(Mask lanes) {
    for (unsigned d = 1; d < 64; d <<= 1) lanes = join_bit(lanes, lanes >> d);
    return Word(lanes & 1);
}

inline Word first_lane(Mask live) {
    // Fill every wire after the first high wire, then retain only the
    // rising edge. Read the six bits of that wire's address.
    for (unsigned d = 1; d < 64; d <<= 1) live = join_bit(live, live << d);
    Mask first = live ^ (live << 1);
    constexpr Mask column[] = {0xaaaaaaaaaaaaaaaaULL, 0xccccccccccccccccULL,
                               0xf0f0f0f0f0f0f0f0ULL, 0xff00ff00ff00ff00ULL,
                               0xffff0000ffff0000ULL, 0xffffffff00000000ULL};
    Word result = 0;
    for (unsigned i = 0; i < 6; ++i) result |= any_lane(first & column[i]) << i;
    return result;
}

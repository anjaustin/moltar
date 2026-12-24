// Exhaust the nonzero draw stream, including the wrap. Count consecutive
// two-way passes before a take. Zero and three are rejected by ticket().
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <iostream>

int main() {
    uint32_t s = 1;
    uint64_t length = 0, take = 0, pass = 0, longest = 0, streak = 0;
    // Begin just after the known take at state 1 and include it last.
    do {
        s ^= s << 13;
        s ^= s >> 17;
        s ^= s << 5;
        ++length;
        if ((s & 3) == 1) {
            ++take;
            longest = std::max(streak, longest);
            streak = 0;
        } else if ((s & 3) == 2) {
            ++pass;
            ++streak;
        }
    } while (s != 1);
    assert(!streak && length == UINT32_MAX && take == pass && pass == (1u << 30));
    std::cout << "{\"states\":" << length << ",\"take\":" << take
              << ",\"pass\":" << pass << ",\"max_passes\":" << longest << "}\n";
}

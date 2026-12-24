// Called only by the diagnostic recorder of the original all-suffix GEN.
// See ONE.md. PERIOD_PASSES is measured by period.cpp before compilation.
namespace gen {
Word forced_period(const History &h, Word depth) {
    if (h.matches.size() <= size_t(depth)+1+PERIOD_PASSES) return 0;
    const size_t n = h.h.size()-1;
    const auto &positions = h.positions.at(h.h.back());
    for (auto it = positions.rbegin()+1; it != positions.rend(); ++it) {
        const size_t p = n-*it;
        if (p*2 > n) break;
        size_t m = n-p;
        while (m && h.h[m] == h.h[m+p]) --m;
        const size_t low = max(size_t(depth)+1, m+p);
        if (n-m-p >= low+PERIOD_PASSES) return Word(p);
    }
    return 0;
}
} // namespace gen

/* This test executable runs on the host and as the Android preflight. */
#define main unit_tests
#include "../../../memory/test_facts.c"
#undef main
#define main partial_counts
#include "../partial.c"
#undef main

int main(int argc, char **argv) {
    assert(argc == 1);
    assert(!unit_tests());
    return partial_counts(argc, argv);
}

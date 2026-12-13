/* Host-side regression test for the bounded prompt builder.
 *
 * The bug this guards against: `pos += snprintf(buf + pos, max - pos, ...)`
 * makes `max - pos` negative once the buffer is full, which converts to a
 * huge size_t and writes out of bounds.
 *
 * Build:
 *   cc -O1 -g -fsanitize=address,undefined -o test_prompt_builder \
 *      test_prompt_builder.c
 */

#include <assert.h>
#include <stdio.h>
#include <string.h>

#include "prompt_builder.h"

static void test_normal(void) {
    char buf[128];
    prompt_builder_t pb;
    pb_init(&pb, buf, sizeof(buf));
    pb_appendf(&pb, "%s", "hello");
    pb_appendf(&pb, " %s", "world");
    assert(!pb.overflow);
    assert(pb.pos == 11);
    assert(strcmp(buf, "hello world") == 0);
}

static void test_exact_fit(void) {
    char buf[6];
    prompt_builder_t pb;
    pb_init(&pb, buf, sizeof(buf));
    pb_appendf(&pb, "%s", "hello");   /* 5 chars + NUL = exactly 6 */
    assert(!pb.overflow);
    assert(strcmp(buf, "hello") == 0);
    pb_appendf(&pb, "%s", "");
    assert(!pb.overflow);
    pb_appendf(&pb, "!");
    assert(pb.overflow && strcmp(buf, "hello") == 0);
}

static void test_overflow(void) {
    char buf[16];
    prompt_builder_t pb;
    pb_init(&pb, buf, sizeof(buf));

    /* A long append into a 16-byte buffer. The old idiom would compute a
     * negative remaining size and overflow; the bounded builder must stop. */
    pb_appendf(&pb, "%s", "0123456789012345678901234567890123456789"
                           "0123456789012345678901234567890123456789");
    assert(pb.overflow);
    assert(pb.pos == (int)sizeof(buf) - 1);
    assert(buf[sizeof(buf) - 1] == '\0');
    assert(strlen(buf) == sizeof(buf) - 1);

    /* Further appends are ignored. */
    int before = pb.pos;
    pb_appendf(&pb, "%s", "more");
    assert(pb.pos == before);
}

static void test_many_small(void) {
    char buf[64];
    prompt_builder_t pb;
    pb_init(&pb, buf, sizeof(buf));
    for (int i = 0; i < 100; i++) pb_appendf(&pb, "%d", i);
    assert(pb.overflow);
    assert(pb.pos <= (int)sizeof(buf) - 1);
    assert(buf[sizeof(buf) - 1] == '\0');
}

int main(void) {
    prompt_builder_t empty;
    pb_init(&empty, NULL, 0);
    pb_appendf(&empty, "ignored");
    assert(empty.overflow && empty.pos == 0);
    test_normal();
    test_exact_fit();
    test_overflow();
    test_many_small();
    printf("test_prompt_builder: all tests passed\n");
    return 0;
}

/* ==========================================================================
 * Bounded prompt builder helpers
 * ==========================================================================
 * snprintf() returns the length that *would* have been written, not the
 * number of bytes stored. The common `pos += snprintf(buf + pos,
 * max - pos, ...)` idiom therefore makes `max - pos` negative once the
 * buffer fills, and the negative int is converted to a huge size_t.
 *
 * prompt_builder_t tracks overflow explicitly. Once the buffer is full it
 * stops appending and records the condition so callers can reject the input
 * instead of tokenizing a truncated or out-of-bounds buffer.
 * ========================================================================== */

#ifndef MOLTAR_PROMPT_BUILDER_H
#define MOLTAR_PROMPT_BUILDER_H

#include <stdarg.h>
#include <stdio.h>

typedef struct {
    char *buf;
    int   max;
    int   pos;
    int   overflow;
} prompt_builder_t;

static void pb_init(prompt_builder_t *pb, char *buf, int max) {
    pb->buf = buf;
    pb->max = max;
    pb->pos = 0;
    pb->overflow = max <= 0;
    if (max > 0) buf[0] = '\0';
}

static void pb_appendf(prompt_builder_t *pb, const char *fmt, ...) {
    if (pb->overflow) return;
    int rem = pb->max - pb->pos;
    va_list ap;
    va_start(ap, fmt);
    int n = vsnprintf(pb->buf + pb->pos, (size_t)rem, fmt, ap);
    va_end(ap);

    if (n < 0) {
        pb->overflow = 1;
        pb->buf[pb->pos] = '\0';
        return;
    }
    if (n >= rem) {
        pb->overflow = 1;
        pb->pos = pb->max - 1;
        pb->buf[pb->pos] = '\0';
        return;
    }
    pb->pos += n;
}

#endif /* MOLTAR_PROMPT_BUILDER_H */

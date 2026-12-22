/* Test server: bracket the actual chat call and its streaming writes.
 * Write timing records to stderr only, once per serial request. */
#if defined(__linux__) && !defined(_GNU_SOURCE)
#define _GNU_SOURCE
#endif
#include "../memory/chat.h"
#include "../memory/utf8.h"
#include <assert.h>
#include <inttypes.h>
#include <time.h>

static uint64_t now_ns(void) {
    struct timespec ts;
    int result = clock_gettime(CLOCK_MONOTONIC, &ts);
    assert(!result);
    return (uint64_t)ts.tv_sec * 1000000000 + ts.tv_nsec;
}

typedef struct {
    chat_progress_fn progress;
    void *context;
    uint64_t first, writes;
} clock_data;

static int delta_clock(void *user, const char *text, size_t length) {
    clock_data *c = user;
    uint64_t begin = now_ns();
    if (!c->first && length && utf8_length((const unsigned char *)text)) c->first = begin;
    int rc = c->progress(c->context, text, length);
    c->writes += now_ns() - begin;
    return rc;
}

static int timed_stream(chat_t *c, const char *q, chat_reply *reply, chat_progress_fn fn, void *arg) {
    clock_data timer = {.progress = fn, .context = arg};
    uint64_t start = now_ns();
    int rc = chat_stream(c, q, reply, delta_clock, &timer);
    uint64_t end = now_ns();
    fprintf(stderr, "COG %" PRIu64 " %" PRIu64 " %" PRIu64 "\n",
            end-start, timer.first ? timer.first-start : 0, timer.writes);
    return rc;
}

static int timed_turn(chat_t *c, const char *q, chat_reply *reply, FILE *output) {
    uint64_t start = now_ns();
    int rc = chat_turn(c, q, reply, output);
    fprintf(stderr, "COG %" PRIu64 " 0 0\n", now_ns()-start);
    return rc;
}

#define chat_stream timed_stream
#define chat_turn timed_turn
#include "../memory/moltar-server.c"

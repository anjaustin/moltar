#ifndef MOLTAR_HTTP_STREAM_H
#define MOLTAR_HTTP_STREAM_H

#include <errno.h>
#include <fcntl.h>
#include <poll.h>
#include <sys/socket.h>
#include <time.h>
#include "api_json.h"

/* One owner per response. Reuse the final JSON allocation for each delta.
 * Reserve space on both sides for HTTP/1.1 chunk framing. */
#define STREAM_HEADROOM 24
#define STREAM_OVERHEAD (STREAM_HEADROOM + 128)
typedef struct {
    int fd, keep, started, broken;
    char *line;
    size_t sent;
    int stalled_ms;
} http_stream;

static inline int64_t monotonic_ms(void) {
    struct timespec t;
    if (clock_gettime(CLOCK_MONOTONIC, &t) != 0) return -1;
    return (int64_t)t.tv_sec * 1000 + t.tv_nsec / 1000000;
}

/* Never wait for a slow reader for a fresh timeout on every token. Limit
 * cumulative backpressure while the caller owns the inference mutex. */
static inline int stream_write(http_stream *s, const char *data, size_t bytes) {
    while (bytes) {
        ssize_t n = send(s->fd, data, bytes, MSG_NOSIGNAL);
        if (n > 0) {
            data += n;
            bytes -= (size_t)n;
            continue;
        }
        if (n < 0 && errno == EINTR) continue;
        if (n >= 0 || (errno != EAGAIN && errno != EWOULDBLOCK)) break;
        int left = 1000 - s->stalled_ms;
        int64_t start = monotonic_ms();
        struct pollfd p = {s->fd, POLLOUT, 0};
        if (left <= 0 || start < 0 || poll(&p, 1, left) <= 0 || !(p.revents & POLLOUT)) break;
        int64_t end = monotonic_ms();
        if (end < start || end - start >= left) break;
        s->stalled_ms += (int)(end - start) + 1;
    }
    if (bytes) s->broken = 1;
    return s->broken;
}

/* Delay HTTP 200 until the first complete character. Earlier failures
 * retain the normal HTTP error and JSON body. Every record ends in LF. */
static inline int stream_line(http_stream *s, int final) {
    if (s->broken) return -1;
    if (!s->started) {
        const char *header = "HTTP/1.1 200 OK\r\n"
            "Content-Type: application/x-ndjson; charset=utf-8\r\n"
            "Cache-Control: no-store, no-transform\r\n"
            "X-Content-Type-Options: nosniff\r\n";
        const char *framing = s->keep ?
            "Transfer-Encoding: chunked\r\nConnection: keep-alive\r\n\r\n" :
            "Connection: close\r\n\r\n";
        s->started = 1;
        /* The server starts each request in blocking mode. MSG_DONTWAIT
         * alone can block on a full socket on Darwin. */
        if (fcntl(s->fd, F_SETFL, O_NONBLOCK) < 0) {
            s->broken = 1;
            return -1;
        }
        if (stream_write(s, header, strlen(header)) || stream_write(s, framing, strlen(framing)))
            return -1;
    }
    char *data = s->line;
    size_t len = strlen(data);
    data[len++] = '\n';
    if (s->keep) {
        char size[STREAM_HEADROOM];
        int n = snprintf(size, sizeof(size), "%zx\r\n", len);
        if (n < 0 || n >= (int)sizeof(size)) return -1;
        memcpy(data - n, size, n);
        memcpy(data + len, "\r\n0\r\n\r\n", final ? 7 : 2);
        data -= n;
        len += n + (final ? 7 : 2);
    }
    if (stream_write(s, data, len)) return -1;
    return final && s->keep ? fcntl(s->fd, F_SETFL, 0) : 0;
}

static inline int stream_delta(void *context, const char *text, size_t used) {
    http_stream *s = context;
    size_t end = s->sent;
    /* Token boundaries can split a UTF-8 character. Revisit only the
     * unfinished suffix on the next decode. chat.c validates the final text. */
    while (end < used) {
        size_t n = utf8_length((const unsigned char *)text + end);
        if (!n) {
            if (used - end >= 4) return -1;
            break;
        }
        end += n;
    }
    if (end == s->sent) return 0;
    static const char prefix[] = "{\"type\":\"delta\",\"text\":\"";
    memcpy(s->line, prefix, sizeof(prefix) - 1);
    api_json_escape_n(text + s->sent, end - s->sent, s->line + sizeof(prefix) - 1);
    strcat(s->line, "\"}");
    s->sent = end;
    return stream_line(s, 0);
}

#endif

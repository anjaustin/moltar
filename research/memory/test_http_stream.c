#include "http_stream.h"
#include "http_ticket.h"
#include <assert.h>
#include <stdlib.h>
#include <unistd.h>

static void roundtrip(int keep) {
    int fd[2];
    assert(!socketpair(AF_UNIX, SOCK_STREAM, 0, fd));
    char buffer[512], text[64] = "";
    http_stream s = {.fd = fd[0], .keep = keep, .line = buffer + STREAM_HEADROOM};
    const char sample[] = "🌲\n\"\\\t木é\r\001";
    for (size_t i = 0; i < sizeof(sample)-1; ++i) {
        text[i] = sample[i];
        assert(!stream_delta(&s, text, i + 1));
        if (i < 3) assert(!s.started);
    }
    assert(s.started && s.sent == strlen(sample));
    strcpy(s.line, "{\"type\":\"done\"}");
    assert(!stream_line(&s, 1));
    if (keep) assert(!(fcntl(fd[0], F_GETFL) & O_NONBLOCK));
    close(fd[0]);

    FILE *in = fdopen(fd[1], "r");
    assert(in && fgets(buffer, sizeof(buffer), in) && !strcmp(buffer, "HTTP/1.1 200 OK\r\n"));
    int chunked = 0;
    do {
        assert(fgets(buffer, sizeof(buffer), in));
        chunked += !strcmp(buffer, "Transfer-Encoding: chunked\r\n");
    } while (strcmp(buffer, "\r\n"));
    assert(chunked == keep);
    size_t used = 0;
    for (;;) {
        size_t n = 0;
        if (keep) {
            assert(fgets(buffer, sizeof(buffer), in));
            n = strtoul(buffer, NULL, 16);
        }
        assert(fgets(buffer, sizeof(buffer), in));
        assert(!keep || n == strlen(buffer));
        assert(buffer[strlen(buffer)-1] == '\n' && utf8_valid(buffer));
        char type[8], piece[8];
        api_json_field fields[] = {
            {.name="type", .text=type, .capacity=sizeof(type)},
            {.name="text", .text=piece, .capacity=sizeof(piece)}
        };
        assert(!api_json_read(buffer, fields, 2) && fields[0].present);
        if (keep) assert(fgets(buffer, sizeof(buffer), in) && !strcmp(buffer, "\r\n"));
        if (!strcmp(type, "done")) break;
        assert(!strcmp(type, "delta") && fields[1].present && *piece);
        assert(strlen(piece) == utf8_length((const unsigned char *)piece));
        assert(!strncmp(sample + used, piece, strlen(piece)));
        used += strlen(piece);
    }
    assert(used == strlen(sample));
    if (keep) {
        assert(fgets(buffer, sizeof(buffer), in) && !strcmp(buffer, "0\r\n"));
        assert(fgets(buffer, sizeof(buffer), in) && !strcmp(buffer, "\r\n"));
    }
    assert(fgetc(in) == EOF && feof(in));
    fclose(in);
}

static void tickets(void) {
    chat_tickets pool = {0};
    char ids[CHAT_TICKETS + 1][CHAT_TICKET_LEN + 1];
    char value[CHAT_TICKET_LEN + 1];
    const char *bodies[] = {
        "{\"ticket\":\"0123456789abcdef0123456789abcde\"}",
        "{\"ticket\":\"0123456789abcdef0123456789abcdef0\"}",
        "{\"ticket\":\"0123456789abcdef0123456789abcde\\u0066\"}"
    };
    for (int i = 0; i < 3; ++i) {
        api_json_field field = {.name="ticket", .text=value, .capacity=sizeof(value), .fixed=1};
        assert(api_json_read(bodies[i], &field, 1) == (i == 2 ? 0 : 400));
    }
    assert(take_ticket(&pool, value) == 409);
    assert(take_ticket(&pool, "") == 400);
    for (int i = 0; i <= CHAT_TICKETS; ++i) {
        const char *id = issue_ticket(&pool);
        assert(id && strlen(id) == CHAT_TICKET_LEN);
        strcpy(ids[i], id);
    }
    assert(take_ticket(&pool, ids[0]) == 409);
    for (int i = CHAT_TICKETS; i > 0; --i) {
        assert(!take_ticket(&pool, ids[i]));
        assert(take_ticket(&pool, ids[i]) == 409);
    }
}

int main(void) {
    tickets();
    roundtrip(0);
    roundtrip(1);
    int fd[2], size = 4096;
    char buffer[8192] = {0};
    assert(!socketpair(AF_UNIX, SOCK_STREAM, 0, fd));
    http_stream s = {.fd = fd[0], .line = buffer + STREAM_HEADROOM};
    assert(stream_delta(&s, "\xf4\x90\x80\x80", 4) && !s.started);
    assert(!setsockopt(fd[0], SOL_SOCKET, SO_SNDBUF, &size, sizeof(size)));
    assert(!fcntl(fd[0], F_SETFL, O_NONBLOCK));
    while (send(fd[0], buffer, sizeof(buffer), 0) > 0) {}
    assert(errno == EAGAIN || errno == EWOULDBLOCK);
    s.stalled_ms = 999;
    assert(stream_write(&s, buffer, sizeof(buffer)) && s.broken);
    close(fd[1]);
    s.broken = 0;
    assert(stream_delta(&s, "hello", 5) && s.broken);
    close(fd[0]);
    puts("PASS: single-use tickets, incremental UTF-8, escaped NDJSON, HTTP chunks, stalled and closed sockets");
    return 0;
}

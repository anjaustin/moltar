/* The worker owns the llama encoder. No query text or listener is exposed
 * outside this socket pair. Each reply still passes the snapshot parser. */
#include "rag_client.h"
#include <poll.h>
#include <signal.h>
#include <sys/socket.h>
#include <time.h>

#ifndef RAG_TIMEOUT_MS
#define RAG_TIMEOUT_MS 60000
#endif

struct rag_worker {
    pid_t pid;
    int fd, limit;
    uint32_t seq;
    struct stat model, tool;
};

static int same_file(const char *path, const struct stat *old) {
    struct stat st;
#ifdef __APPLE__
#define ST_MTIME st_mtimespec
#define ST_CTIME st_ctimespec
#else
#define ST_MTIME st_mtim
#define ST_CTIME st_ctim
#endif
    return !stat(path, &st) && st.st_dev == old->st_dev && st.st_ino == old->st_ino &&
        st.st_size == old->st_size &&
        st.ST_MTIME.tv_sec == old->ST_MTIME.tv_sec && st.ST_MTIME.tv_nsec == old->ST_MTIME.tv_nsec &&
        st.ST_CTIME.tv_sec == old->ST_CTIME.tv_sec && st.ST_CTIME.tv_nsec == old->ST_CTIME.tv_nsec;
#undef ST_MTIME
#undef ST_CTIME
}

static int current(const rag_config_t *cfg) {
    return cfg->worker->limit == rag_snapshot_limit(cfg) &&
           same_file(cfg->colbert_model, &cfg->worker->model) &&
           same_file(cfg->search_bin, &cfg->worker->tool);
}

void rag_stop(rag_config_t *cfg) {
    struct rag_worker *w = cfg->worker;
    if (!w) return;
    cfg->worker = NULL;
    close(w->fd);  /* EOF lets the idle worker release the encoder and exit. */
    pid_t pid = w->pid;
    free(w);
    for (int i = 0; i < 200; ++i) {
        pid_t rc = waitpid(pid, NULL, WNOHANG);
        if (rc == pid || (rc < 0 && errno != EINTR)) return;
        struct timespec pause = {0, 10000000};
        nanosleep(&pause, NULL);
    }
    /* Bound shutdown even for a stuck backend or a stopped child. */
    kill(pid, SIGKILL);
    while (waitpid(pid, NULL, 0) < 0 && errno == EINTR) {}
}

static int start(rag_config_t *cfg) {
    struct rag_worker *w = calloc(1, sizeof(*w));
    if (!w) return -1;
    int pair[2];
    int type = SOCK_STREAM;
#ifdef SOCK_CLOEXEC
    type |= SOCK_CLOEXEC;
#endif
    if (stat(cfg->colbert_model, &w->model) || !S_ISREG(w->model.st_mode) ||
        stat(cfg->search_bin, &w->tool) || !S_ISREG(w->tool.st_mode) ||
        socketpair(AF_UNIX, type, 0, pair)) {
        free(w);
        return -1;
    }
    /* Keep the channel out of the standard streams, even if the frontend
     * was launched with one or more of them closed. */
    for (int i = 0; i < 2; ++i) {
        if (pair[i] > STDERR_FILENO) continue;
        int high = fcntl(pair[i], F_DUPFD_CLOEXEC, STDERR_FILENO + 1);
        close(pair[i]);
        if (high < 0) {
            close(pair[1-i]);
            free(w);
            return -1;
        }
        pair[i] = high;
    }
    char top_k[16];
    w->limit = rag_snapshot_limit(cfg);
    snprintf(top_k, sizeof(top_k), "%d", w->limit);
    char *args[] = { MOLTAR_RAG_AFFINITY cfg->search_bin, "worker",
        cfg->evidence ? "evidence" : "query", cfg->index_dir, cfg->colbert_model, top_k, NULL };
    w->fd = pair[0];
    if (fcntl(pair[0], F_SETFD, FD_CLOEXEC) == 0 &&
        fcntl(pair[1], F_SETFD, FD_CLOEXEC) == 0 &&
        fcntl(pair[0], F_SETFL, O_NONBLOCK) == 0)
        w->pid = moltar_start(args, NULL, 0, pair[1]);
    close(pair[1]);
    if (w->pid <= 0) {
        close(w->fd);
        free(w);
        return -1;
    }
    cfg->worker = w;
    return 0;
}

static int64_t now_ms(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (int64_t)t.tv_sec * 1000 + t.tv_nsec / 1000000;
}

/* A single deadline covers partial transfers, retries and encoder startup. */
static int transfer(int fd, void *data, size_t size, short events, int64_t deadline) {
    char *p = data;
    while (size) {
        int64_t left = deadline - now_ms();
        if (left <= 0) return -1;
        struct pollfd f = {fd, events, 0};
        int ready = poll(&f, 1, (int)left);
        if (ready < 0 && errno == EINTR) continue;
        if (ready <= 0 || !(f.revents & events)) return -1;
        ssize_t n = events == POLLOUT ? send(fd, p, size, MSG_NOSIGNAL) : recv(fd, p, size, 0);
        if (n < 0 && (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK)) continue;
        if (n <= 0) return -1;
        size -= (size_t)n;
        p += n;
    }
    return 0;
}

int rag_worker_query(rag_config_t *cfg, const char *query, rag_hits_t *out) {
    out->count = out->total = out->inspected = 0;
    size_t len = strlen(query);
    if (!len || len > RAG_MAX_QUERY_BYTES) return -1;
    if (cfg->worker) {
        /* EOF before sending anything means an idle worker died. A queued
         * reply when no request is pending is a protocol error. */
        char byte;
        ssize_t n = recv(cfg->worker->fd, &byte, 1, MSG_PEEK);
        if (n > 0) goto fail;
        if (n == 0 || !current(cfg)) rag_stop(cfg);
    }
    if (!cfg->worker && start(cfg)) return -1;
    struct rag_worker *w = cfg->worker;
    int64_t deadline = now_ms() + RAG_TIMEOUT_MS;
    rag_frame frame = {++w->seq, (uint32_t)len};
    char data[RAG_SNAPSHOT_MAX];
    if (transfer(w->fd, &frame, sizeof(frame), POLLOUT, deadline) ||
        transfer(w->fd, (void *)query, frame.bytes, POLLOUT, deadline) ||
        transfer(w->fd, &frame, sizeof(frame), POLLIN, deadline) ||
        frame.seq != w->seq || !frame.bytes || frame.bytes > sizeof(data) ||
        transfer(w->fd, data, frame.bytes, POLLIN, deadline) || !current(cfg)) goto fail;
    FILE *hits = fmemopen(data, frame.bytes, "r");
    if (!hits) goto fail;
    int rc = rag_read_hits(hits, cfg, out);
    if (!fclose(hits) && !rc) return 0;
fail:
    /* Never retry in flight: the index could have changed. */
    out->count = out->total = out->inspected = 0;
    rag_stop(cfg);
    return -1;
}

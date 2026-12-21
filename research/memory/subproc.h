#ifndef MOLTAR_SUBPROC_H
#define MOLTAR_SUBPROC_H

#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <spawn.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>
#include <unistd.h>

#ifndef MOLTAR_RAG_BASE
#define MOLTAR_RAG_BASE "/data/local/tmp"
#endif

/* The big cores on the target phone are CPUs 6 and 7. */
#if defined(__ANDROID__)
#define MOLTAR_RAG_AFFINITY "taskset", "c0",
#else
#define MOLTAR_RAG_AFFINITY
#endif

extern char **environ;

static inline const char *rag_base(void) {
    const char *env = getenv("MOLTAR_RAG_BASE");
    return env && *env ? env : MOLTAR_RAG_BASE;
}

static inline const char *rag_tmp_root(void) {
    const char *tmp = getenv("TMPDIR");
    if (tmp && *tmp) return tmp;
#ifdef __ANDROID__
    return rag_base();
#else
    return "/tmp";
#endif
}

/* Launch from either frontend without forking the multithreaded server.
 * A private socket, when supplied, replaces both stdin and stdout. */
static inline pid_t moltar_start(char *const argv[], const char *output, int quiet, int channel) {
    char library_path[PATH_MAX + 32];
    if (snprintf(library_path, sizeof(library_path), "LD_LIBRARY_PATH=%s", rag_base()) >=
        (int)sizeof(library_path)) return -1;
    const char *configured_path = getenv("LD_LIBRARY_PATH");
    size_t count = 0;
    while (environ[count]) count++;
    char **env = malloc((count + 2) * sizeof(*env));
    if (!env) return -1;

    size_t used = 0;
    for (size_t i = 0; i < count; i++) {
        if (strncmp(environ[i], "MOLTAR_TOKEN=", 13) != 0 &&
            (strncmp(environ[i], "LD_LIBRARY_PATH=", 16) != 0 || (configured_path && *configured_path)))
            env[used++] = environ[i];
    }
    if (!configured_path || !*configured_path)
        env[used++] = (char *)library_path;
    env[used] = NULL;

    posix_spawn_file_actions_t actions;
    int err = posix_spawn_file_actions_init(&actions);
    pid_t child;
    if (!err) {
        if (channel >= 0) {
            err = posix_spawn_file_actions_adddup2(&actions, channel, STDIN_FILENO);
            if (!err) err = posix_spawn_file_actions_adddup2(&actions, channel, STDOUT_FILENO);
        } else if (output) {
            err = posix_spawn_file_actions_addopen(&actions, STDOUT_FILENO, output,
                O_WRONLY | O_CREAT | O_TRUNC | O_NOFOLLOW, 0600);
        }
        if (!err && quiet) {
            err = posix_spawn_file_actions_addopen(&actions, STDERR_FILENO,
                                                  "/dev/null", O_WRONLY, 0);
        }
#ifdef __APPLE__
        /* accept() and setting FD_CLOEXEC are separate operations here. */
        posix_spawnattr_t attr;
        if (!err && !(err = posix_spawnattr_init(&attr))) {
            err = posix_spawnattr_setflags(&attr, POSIX_SPAWN_CLOEXEC_DEFAULT);
            for (int fd = 0; !err && fd <= STDERR_FILENO; ++fd) {
                if ((fd == STDIN_FILENO && channel >= 0) ||
                    (fd == STDOUT_FILENO && (output || channel >= 0)) ||
                    (fd == STDERR_FILENO && quiet)) continue;
                int flags = fcntl(fd, F_GETFD);
                if (flags >= 0 && !(flags & FD_CLOEXEC))
                    err = posix_spawn_file_actions_addinherit_np(&actions, fd);
            }
            if (!err) err = posix_spawnp(&child, argv[0], &actions, &attr, argv, env);
            posix_spawnattr_destroy(&attr);
        }
#else
        if (!err) err = posix_spawnp(&child, argv[0], &actions, NULL, argv, env);
#endif
        posix_spawn_file_actions_destroy(&actions);
    }
    free(env);
    if (err) {
        fprintf(stderr, "[rag] cannot start %s: %s\n", argv[0], strerror(err));
        return -1;
    }

    return child;
}

static inline int moltar_spawn(char *const argv[], const char *output, int quiet) {
    pid_t child = moltar_start(argv, output, quiet, -1);
    if (child < 0) return -1;
    int status;
    while (waitpid(child, &status, 0) < 0) {
        if (errno != EINTR) return -1;
    }
    return WIFEXITED(status) ? WEXITSTATUS(status) : -1;
}

#endif

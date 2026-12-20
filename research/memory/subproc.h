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

/* Run a configured tool directly, with each argument in its own argv slot.
 * Set up redirections in posix_spawn so this can also run from an HTTP worker. */
static inline int moltar_spawn(char *const argv[], const char *output, int quiet) {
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
        if (output) {
            err = posix_spawn_file_actions_addopen(&actions, STDOUT_FILENO, output,
                O_WRONLY | O_CREAT | O_TRUNC | O_NOFOLLOW, 0600);
        }
        if (!err && quiet) {
            err = posix_spawn_file_actions_addopen(&actions, STDERR_FILENO,
                                                  "/dev/null", O_WRONLY, 0);
        }
        if (!err) err = posix_spawnp(&child, argv[0], &actions, NULL, argv, env);
        posix_spawn_file_actions_destroy(&actions);
    }
    free(env);
    if (err) {
        fprintf(stderr, "[rag] cannot start %s: %s\n", argv[0], strerror(err));
        return -1;
    }

    int status;
    while (waitpid(child, &status, 0) < 0) {
        if (errno != EINTR) return -1;
    }
    return WIFEXITED(status) ? WEXITSTATUS(status) : -1;
}

#endif

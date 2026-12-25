// One child per invocation. Keep timing and resource use out of the reader.
#include <cerrno>
#include <cstdio>
#include <ctime>
#include <stdexcept>
#include <sys/resource.h>
#include <sys/wait.h>
#include <unistd.h>

static long long now() {
    timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts)) throw std::runtime_error("clock_gettime");
    return ts.tv_sec * 1000000000LL + ts.tv_nsec;
}

int main(int argc, char **argv) {
    if (argc < 2) return 1;
    auto start = now();
    pid_t pid = fork();
    if (pid < 0) return 2;
    if (!pid) {
        execv(argv[1], argv+1);
        _exit(127);
    }
    int status = 0;
    rusage usage{};
    while (wait4(pid, &status, 0, &usage) < 0)
        if (errno != EINTR) return 3;
    auto ns = now()-start;
    if (!WIFEXITED(status) || WEXITSTATUS(status)) return 4;
    std::printf("%lld %ld\n", ns, usage.ru_maxrss);
}

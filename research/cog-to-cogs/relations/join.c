/* Study 23: four independent questions. Only the first two go into the
 * component. Never send its result to a shared session or network client. */
#define main manifold_main
#include "../manifold.c"
#undef main
#include <sys/stat.h>

static const char *questions[] = {
    "What time does bus K leave?",
    "What time does bus M leave?",
    "What is the destination of the bus leaving first?",
    "What is the destination of the bus leaving last?",
};

static int digit(char c) {
    return c >= '0' && c <= '9';
}

static int clock_value(const char *p) {
    if (!digit(p[0]) || !digit(p[1]) || p[2] != ':' || !digit(p[3]) || !digit(p[4])) return -1;
    int h = 10*(p[0]-'0') + (p[1]-'0'), m = 10*(p[3]-'0') + (p[4]-'0');
    return h < 24 && m < 60 ? h * 60 + m : -1;
}

static int field(const char *answer, char bus) {
    const char *p = !strncmp(answer, "Bus ", 4) ? answer + 4 : answer;
    const char prefix[] = " leaves at ";
    if (*p != bus || strncmp(p+1, prefix, sizeof(prefix)-1)) return -1;
    p += sizeof(prefix);
    if (strlen(p) != 6 || p[5] != '.') return -1;
    return clock_value(p);
}

/* Return K's destination as an index into {Knoll, Moss}. */
static int routes(const char *text) {
    if (!strcmp(text, "Bus K goes to Knoll, and bus M goes to Moss.") ||
        !strcmp(text, "Bus M goes to Moss, and bus K goes to Knoll.")) return 0;
    if (!strcmp(text, "Bus K goes to Moss, and bus M goes to Knoll.") ||
        !strcmp(text, "Bus M goes to Knoll, and bus K goes to Moss.")) return 1;
    return -1;
}

/* The only input from the timetable is an unordered inventory of times.
 * This deliberately cannot validate which bus the source associates with each. */
static int select_first(const char *route, const char *schedule, int k, int m) {
    int a = routes(route), nk = 0, nm = 0;
    if (a < 0 || k < 0 || m < 0 || k == m) return -1;
    for (const char *s = schedule; *s; s++) {
        if (!digit(*s)) continue;
        int t = clock_value(s);
        if (t < 0 || digit(s[5])) return -1;
        if (t == k) nk++;
        else if (t == m) nm++;
        else return -1;
        s += 4;
    }
    return nk == 1 && nm == 1 ? a ^ (k > m) : -1;
}

static void combine(const char *route, const char *schedule, const char *ka, const char *ma) {
    uint64_t start = tick();
    int k = field(ka, 'K'), m = field(ma, 'M');
    int first = select_first(route, schedule, k, m);
    int last = first < 0 ? -1 : 1 - first;
    uint64_t ns = tick() - start;
    int swapped = select_first(route, schedule, m, k);
    assert(swapped == last);
    printf("{\"first\":%d,\"last\":%d,\"swapped\":%d,\"ns\":%" PRIu64 "}\n", first, last, swapped, ns);
}

int main(int argc, char **argv) {
    if (argc == 6 && !strcmp(argv[1], "--fields")) {
        combine(argv[2], argv[3], argv[4], argv[5]);
        return fflush(stdout) != 0;
    }
    if (argc != 6 || strlen(argv[5]) != 1 || !strchr("01", argv[5][0])) return 2;
    rag_config_t rag = {.enabled = 1, .top_k = RAG_TOP_K, .n_chunks = 2};
    retrieved.count = retrieved.total = 2;
    for (int i = 0; i < 2; i++) {
        assert(*argv[2+i] && strlen(argv[2+i]) <= RAG_MAX_CHUNK_BYTES);
        retrieved.ids[i] = 1-i;
        strcpy(retrieved.text[i], argv[2+i]);
    }
    chat_t chat = {.model_path = argv[1], .rag = &rag};
    assert(!chat_init(&chat, 3072, 2, 0, 40, .9f));
    capacity = chat.context;
    steps = calloc(capacity, sizeof(*steps));
    assert(steps);
    char *answer[2] = {NULL, NULL};
    for (int task = 0; task < 4; task++) {
        char dir[PATH_MAX], path[PATH_MAX];
        int n = snprintf(dir, sizeof(dir), "%s/%d", argv[4], task);
        assert(n > 0 && n < (int)sizeof(dir) && !mkdir(dir, 0700));
        for (int rep = 0; rep < 2; rep++) {
            inspect = rep ^ (task & 1) ^ (argv[5][0] - '0');
            run(&chat, questions[task], dir, 0);
        }
        if (task < 2) {
            n = snprintf(path, sizeof(path), "%s/0.v3", dir);
            assert(n > 0 && n < (int)sizeof(path));
            session_init(&memory, path);
            assert(!session_load(&memory) && memory.db.node_count == 1);
            assert(!strcmp(memory.turns[0].user, questions[task]));
            answer[task] = strdup(memory.turns[0].answer);
            assert(answer[task] && !session_finish(&memory));
        }
        if (task == 1) combine(argv[2], argv[3], answer[0], answer[1]);
    }
    free(answer[0]);
    free(answer[1]);
    free(steps);
    chat_close(&chat);
    return ferror(stdout) != 0;
}

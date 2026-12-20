#include "recall.h"
#include "utf8.h"
#include <assert.h>
#include <dirent.h>
#include <fcntl.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static session_t a, b;
static char user[MAX_USER_BYTES+1], answer[MAX_ANSWER_BYTES+1];

static void legacy(const char *path, unsigned version) {
    /* Construct both original layouts independently from the v3 writer. */
    uint32_t header[] = {0x4d4f4c54, version, 1, 1, 256, 1234, 16u<<24, 0};
    uint32_t graph[] = {1, 16u<<24, 0, 0, 0, 0, 256, 1234};
    char pair[2048] = "User: Snowfall\nAssistant: 12 cm";
    char arrays[128] = {0};
    uint32_t valid = 1;
    FILE *f = fopen(path, "wb");
    assert(f);
    assert(fwrite(header, 4, version == 1 ? 3 : 8, f) == (version == 1 ? 3 : 8));
    if (version == 1) assert(fwrite(graph, sizeof(graph), 1, f) == 1);
    assert(fwrite(arrays, sizeof(arrays), 1, f) == 1);
    assert(fwrite(pair, sizeof(pair), 1, f) == 1);
    assert(fwrite(&valid, 4, 1, f) == 1);
    assert(!fclose(f));
}

static void migration(void) {
    session_init(&a, "legacy");
    for (int version = 1; version <= 2; ++version) {
        legacy(a.path, version);
        assert(!session_load(&a));
        assert(!strcmp(a.turns[0].user, "Snowfall"));
        assert(!strcmp(a.turns[0].answer, "12 cm"));
        assert(!session_add_turn(&a, "any frost?", "no"));
        assert(!session_save(&a) && !session_load(&a));
        assert(a.db.node_count == 2 && !strcmp(a.turns[1].answer, "no"));
    }
    assert(!session_finish(&a));
    unlink("legacy");
    unlink("legacy.lock");
}

static void conflicts(void) {
    session_init(&a, "state");
    session_init(&b, "state");
    assert(session_load(&a) == SESSION_MISSING && session_load(&b) == SESSION_MISSING);
    assert(!session_add_turn(&a, "bike", "blue") && !session_save(&a));
    assert(!session_add_turn(&b, "tree", "pine") && session_save(&b) == SESSION_CONFLICT);
    assert(!session_load(&b) && !strcmp(b.turns[0].user, "bike"));
    assert(!session_add_turn(&a, "coat", "blue"));
    assert(!session_add_turn(&b, "coat", "pink"));
    assert(!session_save(&b));
    assert(session_save(&a) == SESSION_CONFLICT && a.dirty);
    assert(session_finish(&a) == SESSION_CONFLICT);
    DIR *dir = opendir(".");
    struct dirent *e;
    assert(dir);
    while ((e = readdir(dir)) && strncmp(e->d_name, "state.conflict.", 15)) {}
    assert(e);
    session_init(&a, e->d_name);
    assert(!session_load(&a) && !strcmp(a.turns[1].answer, "blue"));
    assert(!session_finish(&a));
    unlink(e->d_name);
    closedir(dir);
    assert(!session_load(&b) && !strcmp(b.turns[1].answer, "pink"));
    session_init(&a, "state");
    assert(!session_load(&a));
    assert(!session_add_turn(&b, "new", "turn") && !session_save(&b));
    assert(!session_finish(&a)); /* idle shutdown */
    assert(!session_load(&b) && b.db.node_count == 3);
    assert(!session_finish(&b));
    unlink("state");
    unlink("state.lock");
}

static void boundaries(void) {
    session_init(&a, "state");
    memset(user, 'u', MAX_USER_BYTES);
    memset(answer, 'r', MAX_ANSWER_BYTES);
    strcpy(user + MAX_USER_BYTES - strlen("🌲"), "🌲");
    memcpy(user, "\nAssistant: ", 12);
    assert(!session_add_turn(&a, user, answer));
    assert(session_add_turn(&a, "malformed\xed\xa0\x80", "") < 0);
    assert(session_add_turn(&a, "cut\xf0\x9f", "") < 0);
    assert(session_add_turn(&a, answer, "") < 0);
    assert(!session_save(&a) && !session_load(&a));
    assert(!strcmp(a.turns[0].user, user) && !strcmp(a.turns[0].answer, answer));
    assert(!session_add_turn(&a, "unsaved", "remains"));
    FILE *f = fopen("state", "ab");
    assert(f && fputc('X', f) != EOF && !fclose(f));
    assert(session_load(&a) == SESSION_INVALID && a.dirty && a.db.node_count == 2);
    assert(!truncate("state", 173));
    assert(session_load(&a) == SESSION_INVALID && !strcmp(a.turns[1].answer, "remains"));
    assert(session_save(&a) == SESSION_CONFLICT);
    session_destroy(&a);
    unlink("state");
    unlink("state.lock");
}

static void selection(void) {
    session_init(&a, "selection");
    assert(!session_add_turn(&a, "Morgan lives in Cork.", "ok"));
    assert(!session_add_turn(&a, "Where did Morgan park?", "Dublin"));
    assert(!session_add_turn(&a, "Morgan flies home Friday.", "ok"));
    assert(!session_save(&a) && !session_load(&a));
    int ids[MAX_HISTORY];
    assert(recall_turns(&a, "Where does Morgan live?", ids) > 0 && ids[0] == 0);
    assert(recall_turns(&a, "When will Morgan fly home?", ids) > 0 && ids[0] == 2);
    assert(recall_turns(&a, "Dublin?", ids) == 1 && ids[0] == 2); /* answers not indexed */
    assert(recall_turns(&a, "Where does Morgan live?", ids) == 1 && ids[0] == 0);
    assert(recall_turns(&a, "Morgan?", ids) == 1 && ids[0] == 2); /* common to all */
    assert(!session_add_turn(&a, "Morgan flies home Monday.", "ok"));
    assert(recall_turns(&a, "When does Morgan fly?", ids) == 2);
    assert((ids[0] == 2 && ids[1] == 3) || (ids[0] == 3 && ids[1] == 2));
    assert(recall_bytes(&a) > 0 && !session_finish(&a));
    unlink("selection");
    unlink("selection.lock");
    session_init(&a, NULL);
    for (int i = 0; i < MAX_TURNS; ++i) {
        char text[64];
        snprintf(text, sizeof(text), "Project %d has milestone %d", i, i+1000);
        assert(!session_add_turn(&a, text, "ok"));
    }
    assert(session_add_turn(&a, "extra", "no") < 0);
    for (int i = 0; i < MAX_TURNS; ++i) {
        char q[64];
        snprintf(q, sizeof(q), "What milestone for PROJECT %d?", i);
        assert(recall_turns(&a, q, ids) == 1 && ids[0] == i);
    }
    assert(recall_turns(&a, "and then?", ids) == 1 && ids[0] == MAX_TURNS-1);
    assert(!session_finish(&a));
}

int main(void) {
    const char *base = getenv("TMPDIR");
    char path[PATH_MAX];
    if (!base || !*base) base = ".";
    assert(snprintf(path, sizeof(path), "%s/session-test-XXXXXX", base) < PATH_MAX);
    assert(mkdtemp(path));
    int original = open(".", O_RDONLY | O_DIRECTORY);
    assert(original >= 0 && !chdir(path));
    migration();
    conflicts();
    boundaries();
    selection();
    assert(!fchdir(original) && !close(original) && !rmdir(path));
    printf("Session: PASS; %zu fixed bytes plus strings and term table; 256/256 question matches\n", sizeof(a));
    return 0;
}

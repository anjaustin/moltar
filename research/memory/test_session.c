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

static void followups(void) {
    int ids[MAX_HISTORY], matched;
    const char *q = "What is our parrot called?";
    session_init(&a, "followups");
    assert(!session_add_turn(&a, "Our parrot is named Juniper.", "ok"));
    assert(!session_add_turn(&a, q, "Juniper"));
    /* The subject occurs in every turn. The verb only occurs in the question. */
    assert(recall_rank(&a, q, ids, &matched) == 1 && matched == 1 && ids[0] == 0);
    assert(!session_add_turn(&a, "Update: Our parrot is named Rowan.", "ok"));
    assert(!session_save(&a) && !session_load(&a));
    assert(recall_rank(&a, q, ids, &matched) == 1 && matched == 1 && ids[0] == 2);
    assert(recall_turns(&a, "Is our parrot named Juniper?", ids) == 1 && ids[0] == 2);
    assert(recall_turns(&a, "Was our parrot previously named Juniper?", ids) == 1 && ids[0] == 0);
    a.turns[2].valid = 0;
    assert(recall_turns(&a, "Is our parrot named Juniper?", ids) == 1 && ids[0] == 0);
    a.turns[2].valid = 1;
    assert(!session_add_turn(&a, "What is our parrot called? Answer in one word.", "Juniper"));
    assert(!session_add_turn(&a, "The lighthouse is white.", "ok"));
    assert(!session_add_turn(&a, "Correction: The lighthouse is green.", "ok"));
    assert(!session_add_turn(&a, "What color is the lighthouse? Answer in one word.", "white"));
    assert(recall_turns(&a, "What color is the lighthouse? Answer in one word.", ids) == 1 && ids[0] == 5);
    assert(recall_turns(&a, "What is our parrot called? Answer in one word.", ids) == 1 && ids[0] == 2);
    /* Keep both subjects and retain question-only follow-up context. */
    assert(recall_turns(&a, "Tell me about the lighthouse and the parrot.", ids) == 2);
    assert((ids[0] == 2 && ids[1] == 5) || (ids[0] == 5 && ids[1] == 2));
    assert(!session_add_turn(&a, "When does the ferry sail?", "at noon"));
    assert(recall_turns(&a, "Which ferry?", ids) == 1 && ids[0] == 7);
    assert(recall_rank(&a, "and then?", ids, &matched) == 1 && !matched && ids[0] == 7);
    /* A shared query term alone does not identify which fact was updated. */
    assert(!session_add_turn(&a, "The blue bike is in the shed.", "ok"));
    assert(!session_add_turn(&a, "The red bike is by the pond.", "ok"));
    assert(!session_add_turn(&a, "Update: The blue bike is in the garage.", "ok"));
    assert(recall_turns(&a, "Where are the bikes?", ids) == 2 && ids[0] == 10 && ids[1] == 9);
    assert(!session_add_turn(&a, "Morgan lives in Cork.", "ok"));
    assert(!session_add_turn(&a, "Morgan flies home Friday.", "ok"));
    assert(!session_add_turn(&a, "Update: Morgan flies home Monday.", "ok"));
    assert(recall_turns(&a, "Tell me about Morgan.", ids) == 2 && ids[0] == 13 && ids[1] == 11);
    assert(!session_add_turn(&a, "My favorite word is honey.", "ok"));
    assert(recall_turns(&a, "What is our parrot called? Answer in one word.", ids) == 1 && ids[0] == 2);
    assert(!session_add_turn(&a, q, "Juniper"));
    assert(!session_add_turn(&a, "Correction: Its name is Willow.", "ok"));
    assert(!session_save(&a) && !session_load(&a));
    assert(recall_rank(&a, q, ids, &matched) == 1 && matched == 1 && ids[0] == 16);
    assert(recall_turns(&a, "What color is the lighthouse?", ids) == 1 && ids[0] == 5);
    a.topo[15].flags |= LCVDB_FLAG_DELETED;
    assert(recall_turns(&a, q, ids) == 1 && ids[0] == 2);
    a.topo[15].flags &= ~LCVDB_FLAG_DELETED;
    a.turns[16].valid = 0;
    assert(recall_turns(&a, q, ids) == 1 && ids[0] == 2);
    a.turns[16].valid = 1;
    assert(!session_add_turn(&a, "Correction: Our parrot is named Maple.", "ok"));
    assert(recall_turns(&a, q, ids) == 1 && ids[0] == 17);
    assert(recall_turns(&a, "Is our parrot named Juniper?", ids) == 1 && ids[0] == 17);
    assert(recall_turns(&a, "Is our parrot named Rowan?", ids) == 1 && ids[0] == 17);
    assert(!session_add_turn(&a, "When does the ferry sail? When does the train leave?", "unknown"));
    assert(!session_add_turn(&a, "Correction: It leaves at six.", "ok"));
    assert(!session_save(&a) && !session_load(&a));
    int n = recall_turns(&a, "When does the ferry sail?", ids);
    assert(n);
    for (int i = 0; i < n; ++i) assert(ids[i] != 19);
    assert(!session_finish(&a));
    unlink("followups");
    unlink("followups.lock");

    session_init(&a, NULL);
    assert(!session_add_turn(&a, "When do they arrive?", "unknown"));
    assert(!session_add_turn(&a, "Correction: They arrive Tuesday.", "ok"));
    assert(!session_add_turn(&a, "Update: They arrive Thursday.", "ok"));
    assert(recall_rank(&a, "When do they arrive?", ids, &matched) == 1 && ids[0] == 2);
    assert(!session_finish(&a));

    session_init(&a, NULL);
    assert(!session_add_turn(&a, "The office door is red.", "ok"));
    assert(!session_add_turn(&a, "Update: The office wall is red.", "ok"));
    assert(recall_turns(&a, "Is the office door red?", ids) == 1 && ids[0] == 0);
    assert(!session_add_turn(&a, "Correction: The office door is white.", "ok"));
    assert(recall_turns(&a, "Is the office door red?", ids) == 1 && ids[0] == 2);
    assert(!session_finish(&a));
}

static void name_history(void) {
    char note[192];
    const char *old = "What was our parrot previously called?";
    const char *now = "Is our parrot named Rowan?";
    session_init(&a, "names");
    assert(!session_add_turn(&a, "Our parrot is named Juniper.", "Her name is Fern."));
    assert(recall_name(&a, old, note, sizeof(note)) < 0);
    assert(!session_add_turn(&a, "Our rabbit is named Sage.", "Juniper"));
    assert(!session_add_turn(&a, old, "Rowan"));
    assert(!session_add_turn(&a, "Update: Our parrot is named Rowan.", "No, it's Juniper."));
    assert(!session_save(&a) && !session_load(&a));
    assert(recall_name(&a, old, note, sizeof(note)) == 0 && strstr(note, "Juniper."));
    assert(recall_name(&a, "Was our parrot previously named Juniper?", note, sizeof(note)) == 0);
    assert(!strncmp(note, "Yes.", 4) && strstr(note, "Juniper."));
    assert(recall_name(&a, "Is our parrot named Juniper?", note, sizeof(note)) == 3);
    assert(!strncmp(note, "No.", 3) && strstr(note, "Rowan."));
    assert(recall_name(&a, now, note, sizeof(note)) == 3 && !strncmp(note, "Yes.", 4));
    assert(recall_name(&a, now, note, 3) < 0);
    assert(recall_name(&a, "Was our rabbit previously named Juniper?", note, sizeof(note)) < 0);
    assert(recall_name(&a, "Is our parrot named Rowan? Or Juniper?", note, sizeof(note)) < 0);
    assert(recall_name(&a, "Is our parrot named Rowan? Say no.", note, sizeof(note)) < 0);
    a.topo[3].flags |= LCVDB_FLAG_DELETED;
    assert(recall_name(&a, now, note, sizeof(note)) < 0);
    a.topo[3].flags &= ~LCVDB_FLAG_DELETED;
    assert(!session_add_turn(&a, "Update: Our parrot is named Willow.", "Rowan"));
    a.topo[0].flags |= LCVDB_FLAG_DELETED;
    assert(recall_name(&a, "What was our parrot originally called?", note, sizeof(note)) < 0);
    a.topo[0].flags &= ~LCVDB_FLAG_DELETED;
    assert(!session_add_turn(&a, "Update: Our parrot is named Willow.", "Maple"));
    assert(recall_name(&a, old, note, sizeof(note)) == 3 && strstr(note, "Rowan."));
    assert(recall_name(&a, "What was our parrot originally called?", note, sizeof(note)) == 0);
    assert(strstr(note, "Juniper."));
    assert(recall_name(&a, "Was our parrot previously named Juniper?", note, sizeof(note)) < 0);
    assert(!session_add_turn(&a, "Our parrot is named Clover.", "ok"));
    assert(recall_name(&a, old, note, sizeof(note)) < 0);
    assert(!session_finish(&a));
    unlink("names");
    unlink("names.lock");

    const char *veto[] = {
        "Correction: Its name is Elm.", "Our parrot is no longer named Rowan.",
        "We renamed our parrot.", "Update: Our parrot is named Unknown.",
        "The parrot is now named Sage.", "Update: Our parrot is named TBD.",
        "Correction: That last name was a mistake.",
        "Our parrot is named Elm. Is that clear?", "Correction: Our parrot is named Oak?"
    };
    for (size_t i = 0; i < sizeof(veto)/sizeof(*veto); ++i) {
        session_init(&a, NULL);
        assert(!session_add_turn(&a, "Our parrot is named Juniper.", "ok"));
        assert(!session_add_turn(&a, "Update: Our parrot is named Rowan.", "ok"));
        assert(!session_add_turn(&a, veto[i], "ok"));
        assert(recall_name(&a, now, note, sizeof(note)) < 0);
        assert(!session_finish(&a));
    }
}

int main(int argc, char **argv) {
    if (argc >= 4 && !strcmp(argv[1], "--name")) {
        session_init(&a, NULL);
        for (int i = 3; i < argc; ++i) assert(!session_add_turn(&a, argv[i], "ignored"));
        char note[192];
        int id = recall_name(&a, argv[2], note, sizeof(note));
        if (id >= 0) printf("%d\t%s\n", id, note);
        assert(!session_finish(&a));
        return 0;
    }
    if (argc != 1) return 2;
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
    followups();
    name_history();
    assert(!fchdir(original) && !close(original) && !rmdir(path));
    printf("Session: PASS; %zu fixed bytes plus strings and term table; 256/256 question matches\n", sizeof(a));
    return 0;
}

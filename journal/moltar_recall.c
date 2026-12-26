/* Probe Moltar's real session and recall code with an archived question/reply. */
#include "recall.h"
#include <stdio.h>
#include <string.h>

int main(int argc, char **argv) {
    if (argc != 4) return 2;  /* new session path, question, reply */
    session_t s;
    session_init(&s, argv[1]);
    if (session_load(&s) != SESSION_MISSING ||
        session_add_turn(&s, argv[2], argv[3]) ||
        session_add_turn(&s, "The spare engine weighs 174 kg.", "OK") ||
        session_save(&s)) {
        session_destroy(&s);
        return 1;
    }
    session_destroy(&s);

    session_init(&s, argv[1]);
    int ids[MAX_HISTORY], matched;
    const char *followup = "Who teaches the bicycle repair workshop at North Park?";
    int ok = session_load(&s) == 0 && s.db.node_count == 2 &&
             recall_rank(&s, followup, ids, &matched) == 1 && matched == 1 && ids[0] == 0 &&
             !strcmp(s.turns[0].user, argv[2]) && !strcmp(s.turns[0].answer, argv[3]);
    if (ok) printf("%d\n%s", ids[0], s.turns[ids[0]].answer);
    session_destroy(&s);
    return ok ? 0 : 1;
}

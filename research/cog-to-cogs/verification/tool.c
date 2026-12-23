/* Seed actual V3 sessions or check a complete set of evidence without a model. */
#include "../../memory/session.h"
#include "../../memory/facts.h"
#include <assert.h>
#include <stdio.h>
#include <string.h>

int main(int argc, char **argv) {
    assert(argc >= 3);
    if (!strcmp(argv[1], "seed")) {
        static session_t s;
        assert(argc % 2 == 1);
        session_init(&s, argv[2]);
        assert(session_load(&s) == SESSION_MISSING);
        for (int i = 3; i < argc; i += 2) assert(!session_add_turn(&s, argv[i], argv[i+1]));
        return session_finish(&s);
    }
    fact_source src[16];
    assert(argc <= 19);
    for (int i = 3; i < argc; ++i) {
        assert(argv[i][0] == 'd' || argv[i][0] == 'u');
        src[i-3] = (fact_source){argv[i]+1, argv[i][0] == 'u'};
    }
    fact_result r;
    fact_check(argv[1], src, argc-3, 1, &r);
    printf("%s\t%s\t%u\t%s\n", fact_reason_name(r.reason), fact_decision(&r, argv[2]), r.sources, r.text);
    return 0;
}

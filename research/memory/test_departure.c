#include "departure.h"
#include <assert.h>

static void check(const char *input, const char *doc, int complete,
                  const char *reason, const char *expected) {
    char out[128] = "";
    departure_request q;
    assert(departure_begin(&q, input));
    if (doc) departure_source(&q, doc);
    const char *result = departure_finish(&q, complete, out, sizeof(out));
    if (reason) assert(result && !strcmp(result, reason));
    else assert(!result);
    assert(!strcmp(out, expected));
}

int main(int argc, char **argv) {
    /* One self-contained request per line for the archived panel replay. */
    if (argc == 2 && !strcmp(argv[1], "--batch")) {
        char input[4096], out[128];
        while (fgets(input, sizeof(input), stdin)) {
            departure_request q;
            if (departure_begin(&q, input) && departure_finish(&q, 1, out, sizeof(out))) puts(out);
            else puts("BYPASS");
        }
        return ferror(stdin) || ferror(stdout);
    }
    const char *q = "When does bus 028 leave now? Answer only HH:MM.";
    check(q, NULL, 1, NULL, "");
    check(q, NULL, 0, "incomplete", "ABSTAIN");
    check(q, "A train arrives at 13:50.", 1, NULL, "");
    check(q, "Bus 028 had 08:10 replaced by 08:20.", 1, "verified", "08:20");
    check(q, "Bus 028 has shifted from 08:20 to 08:10.", 1, "consensus", "08:10");
    check(q, "Bus 028 departs at 23:59 and no longer leaves at 00:00.", 1, "withdrawal", "23:59");
    check(q, "Bus 028 no longer leaves at 23:59 and departs at 00:00.", 1, "withdrawal", "00:00");
    check(q, "Bus 028 leaves at 00:00. Bus 028 leaves at 00:00.", 1, "literal", "00:00");
    check(q, "Bus 028 leaves at 23:59. Bus 028 leaves at 00:00.", 1, "conflict", "CONFLICT");
    check(q, "Bus 0028 leaves at 08:15.", 1, "unknown", "UNKNOWN");
    check(q, "Bus 028 leaves at 08:15.", 0, "incomplete", "ABSTAIN");
    check(q, "Bus 028 leaves at 12:10. Bus 028 moved to 12:15 from 12:10.", 1, "ambiguous", "ABSTAIN");
    check("  BUS 028   moved to 12:01 from 12:02.\n What time does BUS 028 depart? ", NULL,
          1, "verified", "Bus 028 leaves at 12:01.");
    check("When does bus 9078 leave? Answer only HH:MM.", "Bus 9078 had 01:11 replaced by 02:20.",
          1, "verified", "02:20");
    check(q, "Bus 028 had 19:44 replaced by 17:13.", 1, "consensus", "17:13");
    check("When does bus 9078 leave? Answer only HH:MM.", "Bus 9078 had 17:13 replaced by 19:44.",
          1, "insufficient", "ABSTAIN");
    check("When does bus 1052 leave? Answer only HH:MM.", "Bus 1052 has shifted from 20:50 to 20:34.",
          1, "insufficient", "ABSTAIN");
    const char *unsupported[] = {
        "Bus 028 moved from 12:00 to 12:00.", "Bus 028 moved from 12:00 to 24:00.",
        "Bus 028 leaves at 09:60.", "Bus 028 leaves at 00:0.", "Bus 028 leaves at 08:101.",
        "Bus 028 leaves at 1:00.", "Bus 028 leaves at #.", "Bus 028 leaves at 10:00",
        "Bus 028 might leave at 10:00.", "Bus 028 had 14:17 replaced by 15:16 on Mondays.",
        "Bus 028 leaves at 17:31. Cancelled.", "Bus 028 leaves at 17:31. Bus 051 might be delayed.",
        "Bus 028 leaves at 17:31. Cancelled — today only.",
        ("Bus 028 leaves at 17:31. Bus 030 leaves at 09:00. Bus 031 leaves at 07:00. "
         "Bus 032 leaves at 06:00. Bus 033 leaves at 02:00. Bus 034 leaves at 09:00.")
    };
    for (size_t i = 0; i < sizeof(unsupported)/sizeof(*unsupported); ++i)
        check(q, unsupported[i], 1, "unsupported", "ABSTAIN");
    char long_doc[1100] = "Bus 028 leaves at 06:00. ";
    memset(long_doc+strlen(long_doc), 'a', sizeof(long_doc)-strlen(long_doc)-1);
    check(q, long_doc, 1, "unsupported", "ABSTAIN");
    const char *other[] = {
        "Where does bus 028 go?", "When does bus 028 leave yesterday?", "When does bus A leave?",
        "When does bus 028 leave? Also give the fare.", "What time does bus 00028 leave?",
        "When does bus 28 leave?", "When does bus 028 leave? Why?", "When does bus 028 leave",
        "Translate: Bus 028 leaves at 09:10. When does bus 028 leave?", "Bus 028 leaves at 10:20."
    };
    departure_request req;
    for (size_t i = 0; i < sizeof(other)/sizeof(*other); ++i) assert(!departure_begin(&req, other[i]));
    puts("PASS: bounded departure roles, withdrawals, conflicts, probe exclusion and question scope");
    return 0;
}

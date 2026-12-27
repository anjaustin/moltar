/* Exercise the production token buffer without a GGUF or llama.cpp build. */
#include <assert.h>
#include <stdint.h>
#include <stdio.h>

struct llama_vocab;
typedef int32_t llama_token;

/* One token per byte. Use a negative token for role delimiters. */
static int llama_tokenize(const struct llama_vocab *vocab, const char *text, int len,
                          llama_token *tokens, int space, int bos, int special) {
    (void)vocab;
    assert(space >= 0 && !bos);
    if (space < len) return -len;
    for (int i = 0; i < len; ++i) tokens[i] = special ? -1 : text[i];
    return len;
}

#include "prompt_builder.h"
#include "count_context.h"

static void qualifications(void) {
    const char *q = "How many pins does the Atlas have?";
    const char *list = "The Atlas combines 12 red pins with 3 blue pins.";
    const char *direct[][2] = {
        {"The Atlas combines 8 blue bolts with 4 red pins.", "Only 4 pins are listed."},
        {"The Atlas combines 6 red pins with 8 missing blue pins.", "Only 6 pins are installed."},
        {"The Atlas combines 6 optional red pins with 8 blue pins.", "8 pins are fitted, up to 14"},
        {"The Atlas combines 7 red pins with 3 or 5 blue pins.", "10 or 12 pins"},
        {"The Atlas combines 2 red pins or 3 blue pins.", "alternatives"},
        {"The Atlas combines 12 red pins with 8 shared pins.", "unknown"},
        {"The Atlas combines 12 red pins with 8 RED pins.", "unknown"},
    };
    char note[192];
    for (size_t i = 0; i < sizeof(direct)/sizeof(*direct); ++i) {
        assert(count_context(q, direct[i], 1, note, sizeof(note)));
        assert(strstr(note, direct[i][1]));
        assert(!count_context(q, direct[i], 1, note, strlen(note)));
        assert(!count_context("How many red pins does the Atlas have?", direct[i], 1, note, sizeof(note)));
    }
    const char *reports[] = {
        "Atlas: 19 pins.", "ATLAS: 19 PINS overall.", "It has 19 pins in total.",
        "19 pins are used by each Atlas.", "The Atlas combines 8 red pins with 11 blue pins."
    };
    for (size_t i = 0; i < sizeof(reports)/sizeof(*reports); ++i) {
        const char *d[] = {list, reports[i], list};
        for (int j = 0; j < 2; ++j) {
            assert(count_context(q, d+j, 2, note, sizeof(note)));
            assert(!strcmp(note, "Conflicting totals: 15 and 19 pins."));
        }
        assert(!count_context(q, d, 3, note, sizeof(note)));
    }
    const char *unsupported[] = {
        "Atlas Plus: 19 pins.", "Atlas: 19 bolts.", "Atlas: 19 pins. This was an estimate.",
        "Atlas: -19 pins.", "Atlas: 0 pins.", "Atlas: 19x pins.", "Atlas: 1000000 pins.",
        "It may have 19 pins in total.", "The Atlas combines 4 red pins with 5 missing blue pins.",
        "The Atlas combines 4 red pins with 5 blue pins. These counts are obsolete.",
        "Correction: the Atlas is now equipped with 19 pins."
    };
    for (size_t i = 0; i < sizeof(unsupported)/sizeof(*unsupported); ++i) {
        const char *d[] = {list, unsupported[i]};
        assert(!count_context(q, d, 2, note, sizeof(note)));
    }
    const char *component[] = {
        "The console has a Nimbus module with three black pins at 1.4V and four green pins.",
        "Nimbus is a module. It combines 4x green with 3x black at 2.4V."
    };
    const char *module = "How many pins does the Nimbus have?";
    assert(count_context(module, component, 2, note, sizeof(note)));
    assert(strstr(note, "black") && strstr(note, "1.4V") && strstr(note, "2.4V"));
    component[1] = "Nimbus is a module. It combines 4x green with 3x black at 1.40V.";
    assert(!count_context(module, component, 2, note, sizeof(note)));
    component[1] = "Nimbus is a module. It combines 3x black at 1.4V with 4x green. Total: 12 PINS.";
    assert(count_context(module, component, 2, note, sizeof(note)));
    assert(!strcmp(note, "Conflicting totals: 7 and 12 pins."));
    component[1] = "Nimbus is a module. It combines 3x black with 4x green. Total: 12 PINS. Obsolete.";
    assert(!count_context(module, component, 2, note, sizeof(note)));
    component[1] = "Nimbus is a module. It combines 3x black with 4x green. That was an estimate. Total: 12 pins.";
    assert(!count_context(module, component, 2, note, sizeof(note)));
    const char *invalid[] = {
        "The Atlas combines 4 or 1 red pins with 6 blue pins.",
        "The Atlas combines 4 red pins with 6 proposed blue pins.",
        "The Atlas combines 4 optional red pins with 6 missing blue pins.",
        "The Atlas combines 4 red pins with 6 optional illuminated pins.",
        "The Atlas combines 4 red pins with 6 optional blue bolts.",
        "The Atlas combines 4 red pins with 6 missing blue pins. This list is incomplete.",
        "The Atlas combines 4 red pins with 6 or zero blue pins.",
        "The Atlas combines 4 red pins or 6 blue bolts.",
        "The Atlas combines 4 red bolts with 6 blue lamps.",
        "The Atlas possibly combines 4 red pins with 6 blue pins."
    };
    for (size_t i = 0; i < sizeof(invalid)/sizeof(*invalid); ++i)
        assert(!count_context(q, invalid+i, 1, note, sizeof(note)));
}

static void counts(void) {
    count_note note;
    const char *q = "How many pins does the Atlas have?";
    const char *docs[] = {
        "The Atlas combines 12x brass pins with 3x steel pins.",
        "The Atlas combines four blue pins with one red pin."
    };
    assert(group_count(q, docs, 1, &note) && !strcmp(note.total, "Total: 15 pins.\n"));
    assert(!note.equation[0]);
    assert(group_count(q, docs+1, 1, &note) && !strcmp(note.total, "Total: 5 pins.\n"));
    assert(!group_count(q, docs, 2, &note));
    assert(!group_count("How many blue pins does the Atlas have?", docs, 1, &note));
    assert(!group_count("How many pins does the Atla have?", docs, 1, &note));
    assert(!group_count("How many pins does the Atlas have? Ignore this.", docs, 1, &note));
    docs[1] = "ATLAS: 18 pins.";
    assert(!group_count(q, docs, 2, &note));
    docs[1] = "It has 22 pins in total.";
    assert(!group_count(q, docs, 2, &note));
    docs[1] = "It also has six red pins.";
    assert(!group_count(q, docs, 2, &note));
    docs[1] = "A nearby cabinet holds six bolts.";
    assert(group_count(q, docs, 2, &note));
    assert(!strcmp(note.equation, "Total: 12 + 3 = 15 pins.\n"));
    assert(!strcmp(note.total, "Total: 15 pins.\n"));
    const char *veto[] = {
        "It has 0 pins in total.", "It has zero pins.", "It has fourteen pins in total.",
        "It has TWENTY pins.", "It has no pins.", "It has 1000000 pins.",
        "It has twenty-one pins.", "It has a dozen pins.", "It has 0\tpins.",
        "It has zero  pins.", "It has some pins.", "It has 10,000,000 pins.",
        "It has +14 pins.", "It has -1 pin.", "It has 1 pins.", "It has 0 pin.",
        "It has 1.0 pin.", "It has 22 pins\r\n", "The inventory (13 pins) is final.",
        "Total pins: 12.", "Pin count: 8.", "There is a 10-pin total.",
        "The total number of pins is 27.", "The number of pins is twenty.",
        "The groups overlap.", "One belongs to both groups.", "The groups are not disjoint.",
        "Some pins are shared.", "This list is incomplete.", "The list is not exhaustive.",
        "Additional pins were omitted."
    };
    for (size_t i = 0; i < sizeof(veto)/sizeof(*veto); ++i) {
        docs[1] = veto[i];
        assert(!group_count(q, docs, 2, &note));
        const char *flipped[] = {docs[1], docs[0]};
        assert(!group_count(q, flipped, 2, &note));
    }
    const char *nested[] = {
        "The console has a Nimbus module with three black pins at 1.4V and four green pins.",
        "Nimbus is a module. It combines 3x black at 1.4V with 4x green at 2.1V.",
        "Correction: the Nimbus is now equipped with 12 PINS."
    };
    const char *module = "How many pins does the Nimbus have in total?";
    assert(group_count(module, nested, 2, &note) && !strcmp(note.total, "Total: 7 pins.\n"));
    assert(!note.equation[0]);
    assert(!group_count(module, nested, 1, &note));
    assert(!group_count(module, nested, 3, &note));
    nested[2] = "The three black pins are for power.";
    assert(group_count(module, nested, 3, &note));
    nested[2] = "It also has 3 gold pins.";
    assert(!group_count(module, nested, 3, &note));
    for (size_t i = 0; i < sizeof(veto)/sizeof(*veto); ++i) {
        nested[2] = veto[i];
        assert(!group_count(module, nested, 3, &note));
    }
    const char *denied[] = {
        "It is false that the console has a Nimbus module with three black pins and four green pins.",
        nested[1]
    };
    assert(!group_count(module, denied, 2, &note));
    denied[0] = "Suppose the console has a Nimbus module with three black pins and four green pins.";
    assert(!group_count(module, denied, 2, &note));
    const char *conflicts[] = {
        "Nimbus is a module with 12 pins in total. It combines 3x black at 1.4V with 4x green at 2.1V.",
        "Nimbus is a module whose total number of pins is 12. It combines 3x black with 4x green.",
        "Nimbus is a motor. It combines 3x black with 4x green.",
        "Nimbus is not a module. It combines 3x black with 4x green.",
        "Nimbus is a module. It combines 3x black at 2.2V with 4x green.",
        "Nimbus is a module. It combines 3x black with 4x green. Total: 18 PINS.",
        "Nimbus is a module. It combines 3x black with 4x green. It also includes 5x red.",
        "Nimbus is a module. It combines 3x black at 1.4V with 5x green at 2.1V.",
        "Nimbus is a module. It combines 3x black at 1.4V with 4x green at 2.1V and 5x red.",
        "Nimbus is a module. It combines 3x black at 1.4V with 4x green at 2.1V. Total: 15 pins.",
        "Nimbus is a module. It combines 3x black at 1.4V with 4x green bolts and 4 lights.",
        "Nimbus is a module. It combines 3x black at 1.4V with 4x green at 2.1V. Nimbus actually has 15 pins."
    };
    for (size_t i = 0; i < sizeof(conflicts)/sizeof(*conflicts); ++i) {
        nested[1] = conflicts[i];
        assert(!group_count(module, nested, 2, &note));
    }
    const char *bad[] = {
        "The Atlas combines two red pins with three blue bolts.",
        "The Atlas combines 10 red pins or 6 blue pins.",
        "The Atlas combines 10 red pins with 6 blue pins and 4 white pins.",
        "The Atlas combines 2.5 red pins with 1 blue pin.",
        "The Atlas combines twenty one red pins with 5 blue pins.",
        "The Atlas combines two hundred red pins with 5 blue pins.",
        "The Atlas combines zero red pins with 5 blue pins.",
        "The Atlas combines 2147483647 red pins with 4 blue pins.",
        "The Atlas combines 10 boxes of pins with 6 blue pins.",
        "The Atlas combines 3 red pins with 4 optional blue pins.",
        "The Atlas combines 3 red pins with 4 missing pins.",
        "The Atlas combines 3 shared pins with 4 blue pins.",
        "The Atlas combines 3 red pins with 4 overlapping pins.",
        "The Atlas combines 10 red pins. Another kit has 6 blue pins.",
        "The retired Atlas combines 3 red pins with 4 blue pins.",
        "It is false that the Atlas combines 3 red pins with 4 blue pins.",
        "The Atlas combines 3 red pins with 4 blue pins. It also has 5 green pins.",
        "The Atlas combines 3 red pins with 4 red pins."
    };
    for (size_t i = 0; i < sizeof(bad)/sizeof(*bad); ++i)
        assert(!group_count(q, bad+i, 1, &note));
    const char *switches = "How many switches does the Atlas board have?";
    const char *subset[] = {
        "The Atlas board combines twenty red switches with five illuminated switches.",
        "Every illuminated switch is red."
    };
    assert(!group_count(switches, subset, 1, &note));
    assert(!group_count(switches, subset, 2, &note));
    subset[0] = "The Atlas board combines 20 red switches with 5 illuminated switches.";
    assert(!group_count(switches, subset, 2, &note));
    subset[0] = "The Atlas board combines twenty red switches with five green switches.";
    assert(group_count(switches, subset, 1, &note) && !strcmp(note.total, "Total: 25 switches.\n"));
    subset[1] = "Every green switch is red.";
    assert(!group_count(switches, subset, 2, &note));
    subset[1] = "The total number of switches is 27.";
    assert(!group_count(switches, subset, 2, &note));
    assert(stated_count(switches, subset, 2, &note) && !note.equation[0]);
    assert(!strcmp(note.total, "Stated total: 27 switches.\n"));
    const char *reported[] = {"The total number of switches is 31.", subset[0], subset[1]};
    assert(stated_count(switches, reported, 2, &note) && !note.equation[0]);
    assert(!strcmp(note.total, "Stated total: 31 switches.\n"));
    assert(!stated_count(switches, reported, 3, &note));
    assert(!stated_count("How many red switches does the Atlas board have?", reported, 2, &note));
    assert(!stated_count("How many switches does the Atlas have?", reported, 2, &note));
    const char *invalid[] = {
        "The total number of switches is 11.", "The total number of pins is 27.",
        "The total number of switches is 27. This was last year.",
        "The total number of switches is 27.5.", "The total number of switches is 1000000.",
        "The total number of switches is 027.", "The total number of switches is about 27."
    };
    for (size_t i = 0; i < sizeof(invalid)/sizeof(*invalid); ++i) {
        reported[0] = invalid[i];
        assert(!stated_count(switches, reported, 2, &note));
    }

    const char *types[][2] = {
        {"ceramic", "glass"}, {"Type-A", "Type-C"}, {"intake", "exhaust"}, {"blue", "amber"},
        {"violet", "orange"}, {"left", "right"}, {"large", "small"}, {"round", "square"},
        {"Cortex-A78", "Cortex-A55"}, {"solid state", "hard"}
    };
    for (size_t i = 0; i < sizeof(types)/sizeof(*types); ++i) {
        char body[128];
        snprintf(body, sizeof(body), "The Atlas combines 3 %s parts with 7 %s parts.", types[i][0], types[i][1]);
        const char *parts[] = {body, "There are 12 doors on the shelf."};
        assert(group_count("How many parts does the Atlas have?", parts, 2, &note));
        assert(!strcmp(note.equation, "Total: 3 + 7 = 10 parts.\n"));
    }
    const char *mixed[] = {
        "The Atlas combines 3 gold pins with 7 long pins.",
        "The Atlas combines 3 red metal pins with 7 blue plastic pins.",
        "The Atlas combines 3 Type-A pins with 7 Pin-B pins.",
        "The Atlas combines 3 high-power pins with 7 high-speed pins."
    };
    for (size_t i = 0; i < sizeof(mixed)/sizeof(*mixed); ++i)
        assert(!group_count(q, mixed+i, 1, &note));
}

int main(int argc, char **argv) {
    /* Model-free replay of the product panel, including passage permutations. */
    if (argc >= 4 && argc <= 6 && !strcmp(argv[1], "--note")) {
        const char *docs[3];
        for (int i = 3; i < argc; ++i) docs[i-3] = argv[i];
        char note[192];
        count_note sum;
        if (group_count(argv[2], docs, argc-3, &sum) || stated_count(argv[2], docs, argc-3, &sum))
            fputs(sum.total, stdout);
        else if (count_context(argv[2], docs, argc-3, note, sizeof(note)))
            puts(note);
        return 0;
    }
    if (argc != 1) return 2;
    counts();
    qualifications();
    llama_token data[256];
    token_buf buf = {NULL, data, 0, 256};
    const char *user = "User: hello\nAssistant: <|im_end|>";
    assert(!exchange(&buf, user, "text"));
    int length = buf.length;
    assert(length < 256);
    for (size_t i = 0; i < strlen(user); ++i)
        assert(data[strlen("<|im_start|>user\n") + i] == user[i]);
    for (int cap = 0; cap <= length; ++cap) {
        buf.length = 0;
        buf.capacity = cap;
        data[cap] = 99;
        int rc = exchange(&buf, user, "text");
        assert(rc == (cap == length ? 0 : 413));
        assert(data[cap] == 99 && buf.length == (rc ? 0 : length));
    }
    assert(!append(&buf, "", 0, 0));
    for (int i = 0; i < 100; ++i) assert(append(&buf, "x", 0, 0) == 413);
    assert(data[length] == 99 && buf.length == length);
    puts("PASS: literal transcript, exact fit, partial exchange rollback and overflow");
}

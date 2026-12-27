#include "moltar_evidence.h"
#include <assert.h>
#include <float.h>
#include <inttypes.h>
#include <math.h>
#include <stdio.h>
#include <string.h>

/* Archived question/passage pair. MaxSim is deliberately excluded. */
static const char *q = "At what temperature is the Aster freezer kept?";
static const char *p = "The Aster freezer is kept at 13 °C.";
static const double vector[MEV_ALIGNED_DIM] = {
    1, 1, 1, 1, 1, 1, 1, 0, 0, 0,
    0.9394925534725189, 0.9184281826019287, 0.9621520638465881, 0.01618070857555785,
    0.8333333333333334, 1.041453874828161, 0.9394925534725189, 0.9394925534725189
};

static int cached(const char *question, const char *passage, const void *context, double *x) {
    if (strcmp(question, q) || strcmp(passage, p)) return MEV_BYPASS;
    if (!context) return MEV_ERROR;
    memcpy(x, context, sizeof(vector));
    return MEV_ALIGNED_DIM;
}

static int incomplete(const char *question, const char *passage, const void *context, double *x) {
    (void)question; (void)passage; (void)context;
    x[0] = 1;
    return MEV_LEXICAL_DIM;
}

static void providers(void) {
    int32_t m = 0;
    assert(mev_score(MEV_ALIGNED_V1, vector, 18, &m) == MEV_OK && m == 4068);
    m = 0;
    assert(mev_evaluate(MEV_ALIGNED_V1, cached, vector, q, p, &m) == MEV_OK && m == 4068);
    assert(mev_evaluate(MEV_LEXICAL_V1, mev_lexical, NULL, q, p, &m) == MEV_OK && m == 6089);
    assert(mev_evaluate(MEV_LEXICAL_V1, mev_lexical, NULL, q,
                        "The Aster freezer is available on Friday.", &m) == MEV_OK && m == -7534);
    assert(mev_evaluate(MEV_ALIGNED_V1, cached, vector, q, "Other", &m) == MEV_BYPASS);
    assert(mev_evaluate(MEV_ALIGNED_V1, cached, NULL, q, p, &m) == MEV_ERROR);
    assert(mev_evaluate(MEV_LEXICAL_V1, incomplete, NULL, q, p, &m) == MEV_ERROR);
    assert(mev_evaluate(MEV_LEXICAL_V1, cached, vector, q, p, &m) == MEV_ERROR);
    assert(mev_evaluate(MEV_ALIGNED_V1, mev_lexical, NULL, q, p, &m) == MEV_ERROR);
    assert(mev_evaluate(MEV_LEXICAL_V1, mev_lexical, NULL, "What color is it?", p, &m) == MEV_BYPASS);
    assert(mev_evaluate(MEV_LEXICAL_V1, mev_lexical, NULL, "How hot is it? Why?", p, &m) == MEV_BYPASS);
    assert(mev_evaluate(MEV_LEXICAL_V1, mev_lexical, NULL, q, "", &m) == MEV_ERROR);
    assert(mev_evaluate(MEV_LEXICAL_V1, NULL, NULL, q, p, &m) == MEV_ERROR);
    assert(mev_evaluate(0, cached, vector, q, p, &m) == MEV_ERROR);
    const char *bad[] = {" \n\t", "x\x80", "\xc0\x80", "\xe0\x9f\xbf", "\xed\xa0\x80",
                         "\xf0\x80\x80\x80", "\xf4\x90\x80\x80", "x\xf0\x9f", "\xff"};
    for (size_t i = 0; i < sizeof(bad)/sizeof(*bad); ++i) {
        double x[MEV_LEXICAL_DIM];
        assert(mev_lexical(q, bad[i], NULL, x) == MEV_ERROR);
        assert(mev_evaluate(MEV_ALIGNED_V1, cached, vector, bad[i], p, &m) == MEV_ERROR);
        assert(mev_evaluate(MEV_LEXICAL_V1, mev_lexical, NULL, "Who?", bad[i], &m) == MEV_ERROR);
    }
    assert(m == -7534);
}

static void alignment(void) {
    /* Real token matches from the two Aster freezer fixtures. Reconstruct
     * the full feature vector without a tokenizer or checkpoint. */
    const mev_match supported[] = {
        {.923891246f, 11}, {.954551935f, 11}, {.930510461f, 7},
        {.918428183f, 3}, {.947421432f, 4}, {.962152064f, 6}
    };
    const mev_match missing[] = {
        {.835707486f, 4}, {.915772676f, 7}, {.929588854f, 2},
        {.918428183f, 3}, {.947421432f, 4}, {.887876987f, 4}
    };
    mev_alignment input = {mev_encoder_id(), supported, 6};
    double x[MEV_ALIGNED_DIM];
    int32_t m, expected;
    assert(mev_aligned(q, p, &input, x) == MEV_ALIGNED_DIM);
    for (size_t i = 0; i < MEV_ALIGNED_DIM; ++i) assert(fabs(x[i]-vector[i]) < 1e-12);
    assert(mev_evaluate(MEV_ALIGNED_V1, mev_aligned, &input, q, p, &m) == MEV_OK && m == 4068);
    input.matches = missing;
    assert(mev_evaluate(MEV_ALIGNED_V1, mev_aligned, &input, q,
                        "The Aster freezer is available on Friday.", &m) == MEV_OK && m == -12680);
    assert(mev_evaluate(MEV_ALIGNED_V1, mev_aligned, &input,
                        "Which day is the lab open?", p, &m) == MEV_BYPASS && m == -12680);

    mev_match matches[MEV_MAX_MATCHES] = {{.75f, 3}, {.5f, 3}, {.25f, 4}};
    input = (mev_alignment){mev_encoder_id(), matches, 3};
    assert(input.encoder == UINT64_C(0xa39bcd6e1a98e506));
    assert(mev_aligned(q, p, &input, x) == 18);
    assert(!memcmp(x, vector, MEV_LEXICAL_DIM * sizeof(double)));
    assert(x[10] == .5 && x[11] == .25 && x[12] == .75 && x[14] == 2./3);
    assert(x[16] == .5 && x[17] == .5);
    assert(mev_score(MEV_ALIGNED_V1, x, 18, &expected) == MEV_OK);
    assert(mev_evaluate(MEV_ALIGNED_V1, mev_aligned, &input, q, p, &m) == MEV_OK && m == expected);
    assert(mev_aligned(q, p, NULL, x) == MEV_ERROR);
    input.encoder ^= 1;
    assert(mev_aligned(q, p, &input, x) == MEV_ERROR);
    input.encoder ^= 1;
    input.count = 0;
    assert(mev_aligned(q, p, &input, x) == MEV_ERROR);
    input.count = MEV_MAX_MATCHES+1;
    assert(mev_aligned(q, p, &input, x) == MEV_ERROR);
    input.count = MEV_MAX_MATCHES;
    matches[0].row = 511;
    assert(mev_evaluate(MEV_ALIGNED_V1, mev_aligned, &input, q, p, &m) == MEV_OK);
    matches[0].row = 512;
    assert(mev_aligned(q, p, &input, x) == MEV_ERROR);
    matches[0].row = -1;
    assert(mev_aligned(q, p, &input, x) == MEV_ERROR);
    matches[0] = (mev_match){NAN, 0};
    assert(mev_aligned(q, p, &input, x) == MEV_ERROR);
    matches[0].cosine = 1.1f;
    assert(mev_aligned(q, p, &input, x) == MEV_ERROR);
    input.matches = NULL;
    assert(mev_aligned(q, p, &input, x) == MEV_ERROR);

    /* Even a one-ULP normalization overshoot has equal extrema for n=1. */
    input = (mev_alignment){mev_encoder_id(), matches, 1};
    for (int sign = -1; sign <= 1; sign += 2) {
        matches[0] = (mev_match){sign * (1 + FLT_EPSILON), 0};
        assert(mev_aligned(q, p, &input, x) == 18);
        assert(x[10] == matches[0].cosine && x[11] == x[10] && x[12] == x[10] && x[13] == 0);
        assert(mev_score(MEV_ALIGNED_V1, x, 18, &m) == MEV_OK);
    }
    uint32_t state = 17;
    for (int trial = 0; trial < 4096; ++trial) {
        input.count = 1 + trial % MEV_MAX_MATCHES;
        int pattern = trial / MEV_MAX_MATCHES % 4;
        for (size_t i = 0; i < input.count; ++i) {
            state = state * 1664525u + 1013904223u;
            matches[i].row = pattern == 0 ? 511 : pattern == 1 ? (i % 2 ? 511 : 0) :
                             (int)((state >> 16) % MEV_MAX_DOC_ROWS);
            matches[i].cosine = pattern == 0 ? .99999f : pattern == 1 ? (i ? 1.f : -1.f) :
                                (float)(state >> 8) / 8388608.f - 1;
        }
        assert(mev_aligned(q, p, &input, x) == 18);
        assert(mev_score(MEV_ALIGNED_V1, x, 18, &m) == MEV_OK);
        assert(mev_evaluate(MEV_ALIGNED_V1, mev_aligned, &input, q, p, &expected) == MEV_OK);
        assert(m == expected);
    }
}

static void malformed(void) {
    int32_t m = 42;
    assert(mev_score(0, vector, 18, &m) == MEV_ERROR);
    assert(mev_score(MEV_ALIGNED_V1, NULL, 18, &m) == MEV_ERROR);
    assert(mev_score(MEV_ALIGNED_V1, vector, 18, NULL) == MEV_ERROR);
    assert(mev_score(MEV_ALIGNED_V1, vector, 17, &m) == MEV_ERROR);
    assert(mev_score(MEV_ALIGNED_V1, vector, SIZE_MAX, &m) == MEV_ERROR);
    assert(mev_score(MEV_LEXICAL_V1, vector, 18, &m) == MEV_ERROR);
    double bad[MEV_ALIGNED_DIM] = {0};
    memcpy(bad, vector, MEV_LEXICAL_DIM * sizeof(double));
    assert(mev_score(MEV_ALIGNED_V1, bad, 18, &m) == MEV_ERROR);
    bad[2] = 0; /* Typed sentence without a number. */
    assert(mev_score(MEV_LEXICAL_V1, bad, 10, &m) == MEV_ERROR);
    memcpy(bad, vector, sizeof(bad));
    bad[1] = .75; /* Compatible sentence exceeds global coverage. */
    assert(mev_score(MEV_ALIGNED_V1, bad, 18, &m) == MEV_ERROR);
    memcpy(bad, vector, sizeof(bad));
    bad[13] = .8; /* Deviation exceeds half the observed range. */
    assert(mev_score(MEV_ALIGNED_V1, bad, 18, &m) == MEV_ERROR);
    memcpy(bad, vector, sizeof(bad));
    bad[16] = 0; /* Missing interaction. */
    assert(mev_score(MEV_ALIGNED_V1, bad, 18, &m) == MEV_ERROR);
    memcpy(bad, vector, sizeof(bad));
    bad[5] = bad[6] = 0; /* Full coverage requires both endpoints. */
    assert(mev_score(MEV_LEXICAL_V1, bad, 10, &m) == MEV_ERROR);
    bad[4] = .01;
    assert(mev_score(MEV_LEXICAL_V1, bad, 10, &m) == MEV_ERROR);
    bad[1] = 1./17;
    bad[4] = 1./18; /* No common denominator <= 32. */
    assert(mev_score(MEV_LEXICAL_V1, bad, 10, &m) == MEV_ERROR);
    memcpy(bad, vector, sizeof(bad));
    bad[13] = 0;
    assert(mev_score(MEV_ALIGNED_V1, bad, 18, &m) == MEV_ERROR);
    memcpy(bad, vector, sizeof(bad));
    bad[14] = .999;
    assert(mev_score(MEV_ALIGNED_V1, bad, 18, &m) == MEV_ERROR);
    bad[14] = 1;
    bad[15] = 0;
    assert(mev_score(MEV_ALIGNED_V1, bad, 18, &m) == MEV_ERROR);
    bad[15] = 6.23;
    assert(mev_score(MEV_ALIGNED_V1, bad, 18, &m) == MEV_ERROR);
    memcpy(bad, vector, sizeof(bad));
    bad[10] = bad[16] = bad[17] = bad[11];
    assert(mev_score(MEV_ALIGNED_V1, bad, 18, &m) == MEV_ERROR);
    for (size_t i = 0; i < MEV_ALIGNED_DIM; ++i) {
        double x[MEV_ALIGNED_DIM];
        memcpy(x, vector, sizeof(x));
        x[i] = NAN;
        assert(mev_score(MEV_ALIGNED_V1, x, 18, &m) == MEV_ERROR);
        x[i] = INFINITY;
        assert(mev_score(MEV_ALIGNED_V1, x, 18, &m) == MEV_ERROR);
        x[i] = -100;
        assert(mev_score(MEV_ALIGNED_V1, x, 18, &m) == MEV_ERROR);
    }
    assert(m == 42);
}

static void policy(int profile, int32_t low, int32_t high) {
    size_t selected = SIZE_MAX;
    int32_t margins[] = {low-2, low-1, low, high, high+1, high+1};
    assert(mev_decide(profile, margins, 0, &selected) == MEV_ERROR);
    assert(mev_decide(profile, NULL, 1, &selected) == MEV_ERROR);
    assert(mev_decide(profile, margins, 1, NULL) == MEV_ERROR);
    assert(mev_decide(0, margins, 1, &selected) == MEV_ERROR);
    assert(mev_decide(profile, margins, 2, &selected) == MEV_ABSTAIN);
    assert(mev_decide(profile, margins, 3, &selected) == MEV_DEFER);
    assert(mev_decide(profile, margins, 4, &selected) == MEV_DEFER);
    assert(selected == SIZE_MAX);
    assert(mev_decide(profile, margins, 6, &selected) == MEV_SELECT && selected == 4);
    margins[0] = INT32_MIN;
    assert(mev_decide(profile, margins, 6, &selected) == MEV_ERROR);
    margins[0] = INT32_MAX;
    assert(mev_decide(profile, margins, 6, &selected) == MEV_ERROR);
}

static void guarded(int profile) {
    const char *question = "How much is the train ticket?";
    const char *direct = "The train ticket costs $12.50.";
    const char *docs[] = {direct, "The train ticket is valid all day."};
    int32_t scores[] = {4000, -4000};
    size_t index = SIZE_MAX;
    assert(mev_decide_guarded(profile, question, docs, scores, 2, &index) == MEV_SELECT && !index);
    docs[1] = direct;
    assert(mev_decide_guarded(profile, question, docs, scores, 2, &index) == MEV_SELECT);
    index = SIZE_MAX;
    docs[1] = "The train ticket costs $15.";
    assert(mev_decide_guarded(profile, question, docs, scores, 2, &index) == MEV_ABSTAIN);
    scores[1] = 4000;
    assert(mev_decide_guarded(profile, question, docs, scores, 2, &index) == MEV_ABSTAIN);
    docs[1] = NULL;
    assert(mev_decide_guarded(profile, question, docs, scores, 2, &index) == MEV_ERROR);
    assert(mev_decide_guarded(profile, question, NULL, scores, 1, &index) == MEV_ERROR);
    assert(mev_decide_guarded(profile, question, docs, scores, 1, NULL) == MEV_ERROR);
    assert(mev_decide_guarded(profile, "Who?", docs, scores, 1, &index) == MEV_BYPASS);
    assert(mev_decide_guarded(profile, question, docs, NULL, 1, &index) == MEV_ERROR);
    int32_t middle = 0;
    assert(mev_decide_guarded(profile, question, docs, &middle, 1, &index) == MEV_DEFER);
    const char *invalid[] = {
        "The train ticket costs $12.50. That statement is false.",
        "The train ticket costs $12.50. Correction: the ticket costs $15.",
        "A holder for the train ticket costs $15.", "Unconfirmed: the train ticket costs $15.",
        "The train ticket costs ≥$12.", "The train ticket costs ~$12.", "The train ticket costs $12½.",
        "The train ticket costs $12+.", "The train ticket costs $12%.",
        "The train ticket costs $12 or $15.", "The train ticket costs 12 pounds."
    };
    for (size_t i = 0; i < sizeof(invalid)/sizeof(*invalid); ++i)
        assert(mev_decide_guarded(profile, question, invalid+i, scores, 1, &index) == MEV_ABSTAIN);
    assert(index == SIZE_MAX);
    docs[0] = "The tank is at -3 °C.";
    assert(mev_decide_guarded(profile, "How cold is the tank?", docs, scores, 1, &index) == MEV_SELECT);
    docs[0] = "There are 9 doors in the hall.";
    assert(mev_decide_guarded(profile, "How many doors are in the hall?", docs, scores, 1, &index) == MEV_SELECT);
    docs[0] = "The hall has 9 windows near the doors.";
    assert(mev_decide_guarded(profile, "How many doors are in the hall?", docs, scores, 1, &index) == MEV_ABSTAIN);
    docs[0] = "The wall is 4 metres long.";
    assert(mev_decide_guarded(profile, "How tall is the wall?", docs, scores, 1, &index) == MEV_ABSTAIN);
    docs[0] = "The wall is 4 metres high.";
    assert(mev_decide_guarded(profile, "How tall is the wall?", docs, scores, 1, &index) == MEV_SELECT);
    assert(mev_decide_guarded(profile, "What is the length of the wall?", docs, scores, 1, &index) == MEV_ABSTAIN);

    const char *checks[][3] = {
        {"How many managers supervise engineers?", "4 managers supervise engineers.",
         "Engineers supervise 4 managers."},
        {"How many dogs chase cats?", "3 dogs chase cats.", "Cats chase 3 dogs."},
        {"How many nurses train doctors?", "5 nurses train doctors.", "Doctors train 5 nurses."},
        {"How many managers do engineers supervise?", "Engineers supervise 4 managers.",
         "4 managers supervise engineers."},
        {"How many dogs are chased by cats?", "3 dogs are chased by cats.", "3 dogs chased cats."},
        {"How many dogs chased cats?", "3 dogs chased cats.", "3 dogs are chased by cats."},
        {"How many dogs chased the cats?", "3 dogs chased the cats.", "3 dogs chase the cats."},
        {"How many new teachers train students?", "4 new teachers train students.",
         "4 teachers train new students."},
        {"How many valves are in the pump?", "There are 4 valves in the pump.", "The pump is in 4 valves."},
        {"How many seats does the bus have?", "The bus has 8 seats.", "8 seats have the bus."},
        {"How many seats does the bus have?", "The bus contains 8 seats.", "Seats contain 8 buses."},
        {"How many pins are on the box?", "There are 3 pins on the box.", "The box contains 3 pins."},
        {"How many pins were in the box?", "There were 3 pins in the box.",
         "Currently, there were 3 pins in the box."},
        {"How many seats are on the bus?", "8 seats are on the bus.", "8 seats are in the bus."},
        {"What is the number of doors in the hall?", "There are 9 doors in the hall.", "The hall is in 9 doors."},
        {"How heavy is the crate on the cart?", "The crate on the cart weighs 4 kg.",
         "The cart on the crate weighs 4 kg."},
        {"How heavy is the crate on the cart?", "The crate on the cart weighs 4 kg.",
         "The crate in the cart weighs 4 kg."},
        {"How heavy is the crate?", "The weight of the crate is 3 kg.",
         "The weight on the crate is 3 kg."},
        {"How heavy is the crate?", "The crate has a mass of 3 kg.",
         "The crate is on a 3 kg weight."},
        {"How heavy is the crate?", "The crate weighs 3.5 kg.",
         "The weight in the crate is 3.5 kg."},
        {"How heavy is the crate?", "The recorded mass of the crate is 3 kg.",
         "The crate is 3 kg in weight on the crate."},
        {"What is the weight on the crate?", "The weight on the crate is 3 kg.",
         "The crate weighs 3 kg."},
        {"What is the mass in the crate?", "The mass in the crate is 3 kg.",
         "The weight of the crate is 3 kg."},
        {"What is the weight of the crate on the cart?", "The crate on the cart weighs 3 kg.",
         "The weight on the crate on the cart is 3 kg."},
        {"How hot is the tank in the room?", "The tank in the room is 9 °C.",
         "The room in the tank is 9 °C."},
        {"How much is the ticket from Milan to Rome?", "The ticket from Milan to Rome costs $40.",
         "The ticket to Milan from Rome costs $40."},
        {"How much is the ticket from Milan to Rome?", "The ticket from Milan to Rome costs $40.",
         "The ticket from Rome to Milan costs $40."},
        {"What is the fare from Rome?", "The fare from Rome is $40.", "The fare to Rome is $40."},
        {"What is the fare to Rome?", "The fare to Rome is $40.", "The fare from Rome is $40."},
        {"How far is the silo from the dairy?", "The dairy is 650 metres from the silo.",
         "The silo is 650 metres from the silo."},
        {"What is the length of the cable from the station?", "The cable from the station measures 12 meters.",
         "The station is 12 meters from the cable."},
        {"How many doors are in the hall?", "The hall has 5 doors.", "The hall has -5 doors."},
        {"How cold is the tank in °C?", "The tank is -6 °C.", "The tank is 6 °F."},
        {"How hot is the tank? Answer in Celsius.", "The tank is 9 °C.", "The tank is 9 °F."},
        {"How hot is the tank? Answer in °F.", "The tank is 9 °F.", "The tank is 9 °C."},
        {"How cold is the tank? Use degrees Celsius.", "The tank is -6 °C.", "The tank is 6 °F."},
        {"How hot is tank C? Answer in Celsius.", "Tank C is 9 °C.", "Tank A is 9 °C."},
        {"How hot is tank C in °C?", "Tank C is 9 °C.", "The tank is 9 °C."},
        {"How hot is tank C in C?", "Tank C is 9 °C.", "Tank C is 9 °F."},
        {"How hot is the tank in °C?", "The tank is 9 °C.", "Tank C is 9 °C."},
        {"How hot is tank F in degrees F?", "Tank F is 9 °F.", "Tank F is 9 °C."},
        {"How hot is tank K in K?", "Tank K is 95 kelvin.", "Tank K is 95 °F."},
        {"How hot is tank F? Answer in °F.", "Tank F is 9 °F.", "The tank is 9 °F."},
        {"How hot is tank F? Answer in °C.", "Tank F is 9 °C.", "Tank F is 9 °F."},
        {"How hot is tank A? Answer in C.", "Tank A is 9 °C.", "A tank is 9 °C."},
        {"How hot is tank S? Answer in F.", "Tank S is 9 °F.", "The tank is 9 °F."},
        {"How long does the tour last? Answer in minutes.", "The tour lasts 4 min.", "The tour lasts 4 hours."},
        {"How long does the tour last? Answer in s.", "The tour lasts 4 seconds.", "The tour lasts 4 hours."},
        {"How long does the tour last in s?", "The tour lasts 4 seconds.", "The tour lasts 4 hours."},
        {"How heavy is parcel G in g?", "Parcel G weighs 5 grams.", "Parcel G weighs 5 kg."},
        {"How tall is tower M in m?", "Tower M is 5 meters tall.", "Tower M is 5 feet tall."},
        {"How heavy is the statue? In kilograms.", "The statue weighs 5 kg.", "The statue weighs 500 grams."},
        {"How heavy is the statue? In g.", "The statue weighs 5 grams.", "The statue weighs 5 kg."},
        {"How tall is the tower? Answer in feet.", "The tower is 20 feet tall.", "The tower is 20 meters tall."},
        {"How tall is the tower? Answer in ft.", "The tower is 20 feet tall.", "The tower is 20 meters tall."},
        {"How hot is the tank? Answer in K.", "The tank is 95 kelvin.", "The tank is 95 °F."},
        {"What is the temperature of the tank?", "The tank is 9 °F.", "The tank is 9 °F Celsius."},
        {"How heavy is the bag?", "The bag weighs 3 kg.", "The bag weighs -3 kg."},
        {"How many kilograms does the bag weigh?", "The bag weighs 3 kg.", "The bag weighs 3 grams."},
        {"How long does the tour last?", "The tour lasts 4 hours.", "The tour lasts 4 hours days."},
        {"How many hours does the climb take?", "The climb takes 2 hr.", "The climb takes 120 minutes."},
        {"How much is the pass?", "The pass is $18.", "The pass was $18."},
        {"How much was the pass?", "The pass was $18.", "The pass is $18."},
        {"How much is the day pass?", "The day pass costs €5.", "The pass costs €5."},
        {"How much is the pass in euros?", "The pass costs €5.", "The pass costs $5."},
        {"How much is the pass in €?", "The pass costs 5 euros.", "The pass costs $5."},
        {"How much is the pass in £?", "The pass costs £5.", "The pass costs $5."},
        {"How much is the pass in $?", "The pass costs 5 USD.", "The pass costs €5."},
        {"How much is the pass in GBP?", "The pass costs £5.", "The pass costs €5."},
        {"How much is the pass in pounds?", "The pass costs £5.", "The pass costs $5."},
        {"How much is the pass? Answer in €.", "The pass costs €5.", "The pass costs $5."},
        {"How much is the pass? Answer in pounds.", "The pass costs £5.", "The pass costs $5."},
        {"How much did the pass cost?", "The pass was $5.", "The pass costs $5."},
        {"How much is the pass?", "The pass costs $5.", "The pass costs $5 euros."}
    };
    for (size_t i = 0; i < sizeof(checks)/sizeof(*checks); ++i) {
        index = SIZE_MAX;
        assert(mev_decide_guarded(profile, checks[i][0], checks[i]+2, scores, 1, &index) == MEV_ABSTAIN);
        assert(index == SIZE_MAX);
        assert(mev_decide_guarded(profile, checks[i][0], checks[i]+1, scores, 1, &index) == MEV_SELECT);
        assert(index == 0);
    }
    const char *relation = "How many managers supervise engineers?";
    const char *invalid_counts[] = {
        "4 managers, engineers supervise.", "4 managers: supervise engineers.",
        "There are 4 managers supervise engineers.",
        "4managers supervise engineers.", "4 managers supervise engineers now and then.",
        "4 managers were supervised by engineers.", "Managers supervise 4 engineers.",
        "4 managers do not supervise engineers.", "4 managers supervise 2 engineers.",
        "4 managers supervise engineers. The report was withdrawn."
    };
    index = SIZE_MAX;
    for (size_t i = 0; i < sizeof(invalid_counts)/sizeof(*invalid_counts); ++i)
        assert(mev_decide_guarded(profile, relation, invalid_counts+i, scores, 1, &index) == MEV_ABSTAIN);
    docs[0] = "Engineers supervise 4 managers.";
    docs[1] = "4 managers supervise engineers.";
    assert(mev_decide_guarded(profile, relation, docs, scores, 2, &index) == MEV_ABSTAIN);
    docs[0] = "3 managers supervise engineers.";
    assert(mev_decide_guarded(profile, relation, docs, scores, 2, &index) == MEV_ABSTAIN);
    assert(index == SIZE_MAX);
    docs[0] = "The pass costs $12.";
    const char *ambiguous[] = {"How much is the pass in $€?", "How much is the pass in $ or £?",
                               "How much is the pass in € USD?", "How much is the pass in ¥?"};
    for (size_t i = 0; i < sizeof(ambiguous)/sizeof(*ambiguous); ++i)
        assert(mev_decide_guarded(profile, ambiguous[i], docs, scores, 1, &index) == MEV_ABSTAIN);
    docs[0] = "The jar costs $5.";
    assert(mev_decide_guarded(profile, "What is the price and weight of the jar?", docs,
                              scores, 1, &index) == MEV_ABSTAIN);
    docs[0] = "The tank is 9 °F.";
    const char *conflicting[] = {
        "How hot is the tank in Fahrenheit? Use Celsius.",
        "How hot is the tank? Answer in Fahrenheit or Celsius.",
        "How hot is the tank? Answer in Rankine.",
        "How hot is the tank? Answer in €.",
        "How hot is the tank? Answer in kilograms."
    };
    for (size_t i = 0; i < sizeof(conflicting)/sizeof(*conflicting); ++i)
        assert(mev_decide_guarded(profile, conflicting[i], docs, scores, 1, &index) == MEV_ABSTAIN);
    docs[0] = "The tower is 20 meters tall.";
    assert(mev_decide_guarded(profile, "How tall is the tower? Give it in yards.",
                              docs, scores, 1, &index) == MEV_ABSTAIN);
}

/* Feed the regression corpus through a native process. This also works when
 * the library requires a sanitizer runtime that Python hasn't loaded. */
static int pairs(void) {
    char line[8192];
    while (fgets(line, sizeof(line), stdin)) {
        char *passage = strchr(line, '\t');
        char *end = strchr(line, '\n');
        assert(passage && end);
        *passage++ = *end = '\0';
        int32_t m;
        assert(mev_evaluate(MEV_LEXICAL_V1, mev_lexical, NULL, line, passage, &m) == MEV_OK);
        printf("%" PRId32 "\n", m);
    }
    return ferror(stdin) || fflush(stdout) != 0;
}

int main(int argc, char **argv) {
    if (argc == 2 && !strcmp(argv[1], "--pairs")) return pairs();
    assert(argc == 1);
    providers();
    alignment();
    malformed();
    policy(MEV_ALIGNED_V1, -1726, 2069);
    policy(MEV_LEXICAL_V1, -1061, 1019);
    guarded(MEV_ALIGNED_V1);
    guarded(MEV_LEXICAL_V1);
    puts("PASS: evidence providers, margins, invalid input, thresholds and ties");
    return 0;
}

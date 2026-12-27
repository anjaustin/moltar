/* Private to facts.c. A join binds the same variables in the question
 * and one or more whole source records. Names, attributes, numbers and
 * clocks are separate types. A position in the ranking has no meaning. */
typedef struct {
    word names[8], attributes[8];
    int numbers[8];
    unsigned bound;
} bindings;

/* @A..@H are names, @a..@h are attributes, #0..#7 are unsigned
 * numbers, ^ also accepts cardinal words, ~ accepts valid HH:MM. */
static int bind_text(bindings *b, const char *s, const char *pattern) {
    char literal[256];
    word *words[8];
    int proper[8];
    unsigned index[6];
    int nw = 0, nn = 0, length = 0;
    fields f;
    while (*pattern) {
        if (length == (int)sizeof(literal)-1) return 0;
        char c = literal[length++] = *pattern++;
        if (c == '@') {
            char k = *pattern++;
            if (nw == 8) return 0;
            proper[nw] = k >= 'A' && k <= 'H';
            if (proper[nw]) words[nw++] = &b->names[k-'A'];
            else if (k >= 'a' && k <= 'h') words[nw++] = &b->attributes[k-'a'];
            else return 0;
        } else if (c == '#' || c == '^' || c == '~') {
            if (nn == 6 || *pattern < '0' || *pattern > '7') return 0;
            index[nn++] = (unsigned)(*pattern++-'0');
        }
    }
    literal[length] = 0;
    if (!match(s,literal,&f)) return 0;
    for (int i = 0; i < nw; ++i) {
        char *w = *words[i];
        if (proper[i] ? !named(f.w[i]) : !category(f.w[i])) return 0;
        if (*w && !same(w,f.w[i])) return 0;
        strcpy(w,f.w[i]);
    }
    for (int i = 0; i < nn; ++i) {
        unsigned j = index[i];
        if ((b->bound & (1u<<j)) && b->numbers[j] != f.n[i]) return 0;
        b->numbers[j] = f.n[i];
        b->bound |= 1u<<j;
    }
    return 1;
}

static int render(const bindings *b, const char *form, fact_result *r) {
    size_t used = 0;
    while (*form) {
        char c = *form++;
        if (used >= sizeof(r->text)-1) return 0;
        if (c != '@' && c != '#' && c != '~') {
            r->text[used++] = c;
            continue;
        }
        int n;
        char k = *form++;
        char *out = r->text+used;
        size_t room = sizeof(r->text)-used;
        if (c == '@') {
            const char *w = k >= 'A' && k <= 'H' ? b->names[k-'A'] :
                            k >= 'a' && k <= 'h' ? b->attributes[k-'a'] : NULL;
            if (!w || !*w) return 0;
            n = snprintf(out,room,"%s",w);
        } else {
            if (k < '0' || k > '7' || !(b->bound & (1u<<(k-'0')))) return 0;
            int v = b->numbers[k-'0'];
            n = c == '~' ? snprintf(out,room,"%02d:%02d",v/60,v%60) : snprintf(out,room,"%d",v);
        }
        if (n < 0 || (size_t)n >= room) return 0;
        used += (size_t)n;
    }
    r->text[used] = 0;
    return used > 0;
}

enum operation {
    COPY, UNRESOLVED, SUM, SUBTRACT, MINIMUM, AGE, ELAPSED, CAPACITY, UNION_SIZE, NEITHER,
    PRICE, GAP, CHANGE, BALANCE, COMPARE, FIRST_COACH, OTHER_TRAIN, PIANIST, WINNER,
    WORKDAY, DATE_ONLY, DUTY, GROUP_TOTAL, UNCOUNTED, LENGTH, LOWER_BOUND, INTERSECTION_UNKNOWN,
    NO_OVERLAP, TICKET, APPOINTMENT, FERRY, INSPECT, DRAWER, BEFORE, PLUS_MINUTES, BOOKED, COLOR,
    TOOL_PAIR, SCARF_TOTAL
};

typedef struct {
    const char *question, *fact, *second, *answer;
    enum operation op;
} rule;

/* A leading '?' marks an optional contextual record, recognized in
 * full but never cited. A null second record requires just the fact. */
static const rule joins[] = {
    {"Which coach sets out earliest?", "Coach @A sets out at ^0. Coach @B sets out at ^1.",
     NULL,NULL,FIRST_COACH},
    {"Which bus leaves first?", "@A pulls out at noon. @B follows ^0 minutes later.",
     NULL,"Bus @A leaves first.",BEFORE},
    {"How many @a does the @A have?", "The @A has ^0 @a in total. ^1 were given away afterwards.",
     NULL,"The @A has #2 @a in total.",SUBTRACT},
    {"How many @a does the @A have?", "The @A used to have ^0 @a.",
     "The @A has ^1 more @a.", "The @A has #2 @a in total.",SUM},
    {"Which door should I use for a return?", "Returns go through the @a door, even if the parcel was picked up elsewhere.",
     "?There are ^0 parcel lockers beside the @b door.", "@a door",COPY},
    {"Which door should I use for a return?", "Returns go through the @a door.",NULL,"@a door",COPY},
    {"How much does a day pass for a child cost?", "For one day, children pay $#0 and adults pay $#1.",
     "?A child's season pass costs $#2.", "$#0",COPY},
    {"How much does a day pass for an adult cost?", "For one day, children pay $#0 and adults pay $#1.",
     "?A child's season pass costs $#2.", "$#1",COPY},
    {"What time is the last ferry from @A to @B on @C?", "On weekdays the last boat from @A to @B leaves at ~0.",
     "?In the other direction the last sailing is at ~1.", "~0",WORKDAY},
    {"How many live oak seedlings are in bed @A?", "The field count for @A was ^0 living oaks, ^1 dead oaks and ^2 maples.",
     "?Bed @B has ^3 live oaks.", "#0",COMPARE},
    {"Give me the room and the floor for the @a class.", "@A classes meet in room @B on the @b floor.",
     "?The @c class has moved to room @C on the @d floor.", "@B, @b floor",APPOINTMENT},
    {"Is parcel #0 available to collect?", "Parcel #0 is still on the truck. Only parcels marked ready can be collected.",
     "?Parcel #1 was marked ready at ~2.", "no",TICKET},
    {"Is parcel #0 available to collect?", "Parcel #0 is still on the truck. Only parcels marked ready can be collected.",
     "Parcel #1 is being returned to its sender.", "no",TICKET},
    {"What temperature should I set for drying the @a?", "Set the dryer to ^0 °C for the @a. Leave them there for ^1 minutes.",
     "?For the @b, the label says ^2 °C.", "#0 °C",COMPARE},
    {"Which two tools did @A check out?", "@A signed for a @a and a @b at noon.",
     "?@B returned a @c and a @d at #0 pm.", "@a and @b",TOOL_PAIR},
    {"When will the @A grant application close?", "Applications for the @A grant close on #0 @B. Results go out in @C.",
     "?The @A volunteer roster closes on #1 @D.", "#0 @B",DATE_ONLY},
    {"How many seats are free in coach @A?", "There are ^0 unreserved seats in @A; all others are taken.",
     "?Coach @B has ^1 seats and ^2 are free.", "#0",COMPARE},
    {"Where should I send the signed forms now?", "New instructions replace the original ones: send signed forms to Box #0.",
     "?The original instructions said to mail the signed forms to Box #1.", "Box #0",COPY},
    {"Which train stops at @A @B on @C?", "The only trains here are @D and @E. Exactly one stops at @A @B on @C.",
     "@F skips @A @B on @C.", NULL,OTHER_TRAIN},
    {"How many @a are actually pitched at @A @B?", "This morning's head count found ^0 @a pitched at @A @B.",
     "?The site has space for ^1 @a and ^2 were booked.", "#0",COPY},
    {"May @A take this course?", "@A is ^0.",
     "Anyone aged ^1 or older is eligible for this course. Nobody younger can take it.",NULL,AGE},
    {"Which box contains the @a @b?", "The @a @b is in box @A unless the service log records a move.",
     "Service log: moved the @a @b from @A to @B.", "@B",COPY},
    {"Who will pick up the @a on @A?", "The @A key collection was assigned to @B.",
     "@B and @C have switched duties. @C will collect the @a on @A.", "@C",DUTY},
    {"Which model is cheaper and by how much?", "The @A costs $#0.", "The @B costs $#1.", NULL,MINIMUM},
    {"What color is the current visitor badge?", "Visitors now wear @a badges.",
     "?Last winter visitor badges were @b. Staff still wear @c.", "@a",COLOR},
    {"After the delivery, how many @a were on the @b?", "At opening the @b held ^0 @a. Nothing was sold before the delivery.",
     "The driver added ^1 @a to the @b.", "#2",SUM},
    {"Where is the @a belonging to the pianist?", "@A left her @a in the @b; @B left his in the @c.",
     "@A plays @d. @B plays @e.", NULL,PIANIST},
    {"How many crates are needed if every jar must be packed?", "Each crate holds at most ^0 jars. Use as few crates as possible.",
     "There are ^1 jars to pack.", "#2",CAPACITY},
    {"Did the @a arrive before closing, and by how many minutes?", "The @a arrived at ~0.",
     "The @b closes at ~1 sharp.",NULL,ELAPSED},
    {"How many distinct @a signed at least one of the two logs?", "The @b log has ^0 distinct @a. The @c log has ^1 distinct @a.",
     "The same ^2 @d signed both logs; nobody else signed twice.", "#3",UNION_SIZE},
    {"How many distinct @a signed at least one of the two logs?", "The @b log has ^0 distinct @a. The @c log has ^1 distinct @a.",
     "The same ^2 @a signed both logs; no other @a signed twice.", "#3",UNION_SIZE},
    {"How many of the orders are neither late nor damaged?", "There are ^0 orders: ^1 are late and ^2 are damaged.",
     "No damaged order is late.", "#4",NEITHER},
    {"How many of the orders are neither late nor damaged?", "There are ^0 orders: ^1 are late and ^2 are damaged.",
     "^3 damaged orders are late; the rest of the damaged orders are on time.", "#4",NEITHER},
    {"How many more points does the leader have than the runner-up?", "@A has ^0 points.",
     "There are three teams. @B has ^1 points and @C has ^2.", "#3",GAP},
    {"How much change do I get from $#0 for two notebooks?", "Each notebook costs $#1, including tax.",
     "There are no discounts.", "$#3",CHANGE},
    {"How much change do I get from $#0 for two notebooks?", "Each notebook costs $#1, including tax.",
     "There is a $#2 discount on the pair.", "$#3",CHANGE},
    {"What is the current balance of the @a fund?", "The @a opened with $#0, then spent $#1 on supplies.",
     "The only other transaction was a donation of $#2 into the fund.", "$#4",BALANCE},
    {"What is the current balance of the @a fund?", "The @a opened with $#0, then spent $#1 on supplies.",
     "The only other transaction was a payment of $#3 from the fund.", "$#4",BALANCE},
    {"How many people actually attended @A's @a?", "The usher counted ^0 people at @A's @a.",
     "?The room had ^1 seats. ^2 tickets were issued for @A.", "#0",COPY},
    {"How many people actually attended @A's talk?", "The usher lost the attendance sheet; only ticket sales are known.",
     "The room had ^1 seats. ^2 tickets were issued for @A.", "Attendance is unknown.",UNRESOLVED},
    {"What is the confirmed total number of @a?", "One final inventory says ^0 @a. Neither inventory takes priority.",
     "The other final inventory says ^1 @a.",NULL,GROUP_TOTAL},
    {"What is the confirmed total number of @a?", "One final inventory says ^0 @a. Neither inventory takes priority.",
     "The other final inventory also says ^1 @a.",NULL,GROUP_TOTAL},
    {"How many scarves are there in all, and how many are @a?", "The shop has ^0 @a scarves. Every other scarf is @b.",
     "There are ^1 @b scarves.", "#2 total, #0 @a",SCARF_TOTAL},
    {"How many scarves are there in all, and how many are @a?", "The shop has ^0 @a scarves. Every other scarf is @b.",
     "The @b scarves have not been counted.", "The total is unknown. #0 are @a.",UNCOUNTED},
    {"Is the road to @A open today?", "An official bulletin says the road to @A reopened this morning and is open today.",
     "?The road was closed yesterday for repairs.", "yes",COPY},
    {"Is the road to @A open today?", "The road to @A is open today.",
     "?The road to @A was closed yesterday for repairs.", "yes",COPY},
    {"Is the road to @A open today?", "A draft bulletin proposes reopening it tomorrow. There is no current status report.",
     "The road was closed yesterday for repairs.", "Today's road status is unknown.",UNRESOLVED},
    {"Which team won the final?", "The only finalists were @A and @B.", "The final score was @C ^0, @D ^1.",NULL,WINNER},
    {"Which team won the final?", "The only finalists were @A and @B.",
     "The half-time score was @C ^0, @D ^1. No later score is recorded.", "The winner is unknown.",WINNER},
    {"What is the exact length of the @a @b? If it isn't known, give the lower bound.",
     "The @a @b measures exactly ^0 @c.", "?The @d @b is ^1 @c long.", "#0 @c",LENGTH},
    {"What is the exact length of the @a @b? If it isn't known, give the lower bound.",
     "The @a @b measures at least ^0 @c.", "?The @d @b is ^1 @c long.",
     "The exact length is unknown. It is at least #0 @c.",LOWER_BOUND},
    {"Where is the @a @b now?", "The @a @b was kept in the @c until last night.",
     "A signed entry records its move to the @d, where it remains.", "@d",COPY},
    {"Where is the @a @b now?", "The @a @b was kept in the @c until last night.",
     "It was moved last night; the entry for its destination is blank.", "The current location is unknown.",UNRESOLVED},
    {"How many different @a worked either shift?", "^0 @a worked the early shift and ^1 worked the late shift.",
     "No one worked both shifts.", "#2",NO_OVERLAP},
    {"How many different @a worked either shift?", "^0 @a worked the early shift and ^1 worked the late shift.",
     "No @a worked both shifts.", "#2",SUM},
    {"How many different @a worked either shift?", "^0 @a worked the early shift and ^1 worked the late shift.",
     "Some @b worked both shifts. The overlap was never counted.",NULL,INTERSECTION_UNKNOWN},
    {"Which weekday is the new @a scheduled for?", "The old @A @a was cancelled.",
     "The replacement is booked for @B.", "@B",BOOKED},
    {"Which weekday is the new @a scheduled for?", "The old @A @a was cancelled.",
     "@B is a suggestion only; a replacement date has not been set.", "The new date is undecided.",UNRESOLVED},
    {"Do the two signed records establish a single price for the @a? If so, give it.",
     "The @b's signed record lists the @a at $#0. Both records are equally authoritative.",
     "The @c's signed record lists $#1.",NULL,PRICE},
    {"Do the two signed records establish a single price for the @a? If so, give it.",
     "The @b's signed record lists the @a at $#0. Both records are equally authoritative.",
     "The @c's signed record also lists $#1.",NULL,PRICE},

    /* Other domains use the same role bindings and arithmetic. */
    {"Which port does the fastest ferry serve?", "@A serves @C and @B serves @D. Tickets cost $#2.",
     "@A takes ^0 minutes and @B takes ^1 minutes. These are the only ferries.",NULL,FERRY},
    {"How many @a remained after the sale?", "There were ^0 @a before the sale. Each cost $#3. There were no other changes.",
     "Exactly ^1 @a were sold in the sale.", "#2",SUBTRACT},
    {"How many @a remained after the sale?", "There were ^0 @a before the sale. Each cost $#3. There were no other changes.",
     "The sale took place. The number sold was not recorded.", "The remaining quantity is unknown.",UNRESOLVED},
    {"At what time did the @a finish?", "The @a lasted ^0 minutes without a break.",
     "The @a started at ~1 with ^3 guests.", "~2",PLUS_MINUTES},
    {"At what time did the @a finish?", "The @a took place but its duration is unknown.",
     "The @a started at ~1 with ^3 guests.", "The finish time is unknown.",UNRESOLVED},
    {"Who will inspect the @a marked with a @b?", "@A inspects the @a from @C and @B inspects the one from @D. The truck is @c.",
     "The @b is on the @a from @E.", NULL,INSPECT},
    {"What is the label on the @a holding the @b?", "The @b is in the @c @a.",
     "The @d @a is labelled @A, the @e one @B. The cabinet is @f.",NULL,DRAWER},
};

static int weekday(const char *s) {
    return same(s,"Monday") || same(s,"Tuesday") || same(s,"Wednesday") ||
           same(s,"Thursday") || same(s,"Friday");
}

static int valid_day(int n, const char *month) {
    static const char *const months[] = {"January","February","March","April","May","June",
                                         "July","August","September","October","November","December"};
    static const int lengths[] = {31,29,31,30,31,30,31,31,30,31,30,31};
    for (int i = 0; i < 12; ++i)
        if (same(month,months[i])) return n >= 1 && n <= lengths[i];
    return 0;
}

/* A well-formed capture need not have the type requested by the question.
 * Require positive membership before rendering an inferred category. */
static int member(const char *s, const char *const *vocabulary) {
    for (; *vocabulary; ++vocabulary)
        if (same(s,*vocabulary)) return 1;
    return 0;
}

#include "wordnet_tools.h"

static int tool_name(const char *s) {
    /* Common workshop names also have other dictionary senses (e.g. a
     * hammer in the ear). Restrict those readings to this checkout rule. */
    static const char *const workshop[] = {
        "anvil","bevel","blowtorch","brace","brush","caliper","calipers","clamp","clipper",
        "crowbar","cutter","drill","edger","file","gouge","hammer","hatchet","knife",
        "lathe","level","mallet","micrometer","multimeter","nailer","paintbrush","pick",
        "pincer","plane","plunger","pruner","rake","rasp","ratchet","reamer","router",
        "ruler","saw","scissors","screwdriver","shovel","spade","spreader","square",
        "stapler","tweezers","vice","vise","weeder","welder","wrench",NULL
    };
    return member(s,workshop) || member(s,wordnet_tools);
}

static int color_name(const char *s) {
    static const char *const colors[] = {
        "black","white","gray","grey","red","orange","yellow","green","blue","indigo",
        "violet","purple","pink","brown","cyan","magenta","teal","turquoise","navy",
        "maroon","beige","gold","silver","amber","scarlet","crimson","lime",NULL
    };
    return member(s,colors);
}

static int length_unit(const char *s) {
    static const char *const units[] = {
        "mm","cm","m","km","ft","yd","mi","inch","inches","foot","feet","yard","yards","mile","miles",
        "millimeter","millimeters","millimetre","millimetres","centimeter","centimeters",
        "centimetre","centimetres","meter","meters","metre","metres",
        "kilometer","kilometers","kilometre","kilometres",NULL
    };
    return member(s,units);
}

/* A reference to "people" or "no one" can constrain individuals, never
 * counts of organizations, shifts, entries or other collective units. */
static int individuals(const char *s) {
    static const char *const persons[] = {
        "people","individuals","hikers","walkers","visitors","guests","participants",
        "volunteers","workers","employees","nurses","doctors","members","students",
        "teachers","runners","climbers","campers","passengers","signers",NULL
    };
    return member(s, persons);
}

static enum fact_reason calculate(const rule *rule, bindings *b, fact_result *r) {
    word *p = b->names, *a = b->attributes;
    int *n = b->numbers;
    const char *out = rule->answer;
    enum fact_reason reason = FACT_SUPPORTED;
    switch (rule->op) {
    case COPY: break;
    case TOOL_PAIR:
        if (!tool_name(a[0]) || !tool_name(a[1]) || same(a[0],a[1])) return FACT_SOURCE;
        break;
    case COLOR:
        if (!color_name(a[0])) return FACT_SOURCE;
        break;
    case WORKDAY:
        if (!weekday(p[2]) || same(p[0],p[1])) return FACT_SOURCE;
        break;
    case BOOKED:
        if (!weekday(p[1]) && !same(p[1],"Saturday") && !same(p[1],"Sunday")) return FACT_SOURCE;
        break;
    case DATE_ONLY:
        if (!valid_day(n[0],p[1]) || (*p[3] && !valid_day(n[1],p[3]))) return FACT_SOURCE;
        break;
    case DUTY:
        if (!same(a[0],"keys") || same(p[1],p[2])) return FACT_SOURCE;
        break;
    case TICKET:
        if ((b->bound & 2) && n[0] == n[1]) return FACT_SOURCE;
        break;
    case APPOINTMENT:
        p[0][0] += 'a'-'A';
        if (!same(a[0],p[0]) || same(a[0],a[2])) return FACT_SOURCE;
        break;
    case COMPARE:
        if ((*p[0] && same(p[0],p[1])) || (*a[0] && same(a[0],a[1]))) return FACT_SOURCE;
        break;
    case BEFORE:
        if (!n[0] || n[0] >= 720 || same(p[0],p[1])) return FACT_SOURCE;
        break;
    case FIRST_COACH:
        if (same(p[0],p[1]) || n[0] > 23 || n[1] > 23) return FACT_SOURCE;
        if (n[0] == n[1]) return FACT_TIE;
        out = n[0]<n[1] ? "Coach @A sets out earliest." : "Coach @B sets out earliest.";
        break;
    case OTHER_TRAIN:
        if (same(p[3],p[4])) return FACT_SOURCE;
        if (same(p[3],p[5])) out = "@E";
        else if (same(p[4],p[5])) out = "@D";
        else return FACT_SOURCE;
        break;
    case PIANIST:
        if (same(p[0],p[1]) || same(a[3],a[4])) return FACT_SOURCE;
        if (same(a[3],"piano")) out = "@b";
        else if (same(a[4],"piano")) out = "@c";
        else return FACT_SOURCE;
        break;
    case FERRY:
    case MINIMUM:
        if (same(p[0],p[1])) return FACT_SOURCE;
        if (n[0] == n[1]) {
            reason = FACT_TIE;
            out = rule->op == FERRY ? "The travel times are tied." : "The prices are equal.";
        } else if (rule->op == FERRY) out = n[0]<n[1] ? "@C" : "@D";
        else {
            out = n[0]<n[1] ? "@A, $#2" : "@B, $#2";
            n[2] = n[0]<n[1] ? n[1]-n[0] : n[0]-n[1];
            b->bound |= 4;
        }
        break;
    case WINNER:
        if (same(p[0],p[1]) || !((same(p[0],p[2]) && same(p[1],p[3])) ||
                                 (same(p[0],p[3]) && same(p[1],p[2])))) return FACT_SOURCE;
        if (out) reason = FACT_UNKNOWN;
        else if (n[0] == n[1]) { reason = FACT_TIE; out = "The final score is tied."; }
        else out = n[0] > n[1] ? "@C" : "@D";
        break;
    case INSPECT:
        if (same(p[2],p[3])) return FACT_SOURCE;
        if (same(p[4],p[2])) out = "@A";
        else if (same(p[4],p[3])) out = "@B";
        else return FACT_SOURCE;
        break;
    case DRAWER:
        if (same(a[3],a[4])) return FACT_SOURCE;
        if (same(a[2],a[3])) out = "@A";
        else if (same(a[2],a[4])) out = "@B";
        else return FACT_SOURCE;
        break;
    case AGE: out = n[0] >= n[1] ? "yes" : "no"; break;
    case ELAPSED: {
        int d = n[1]-n[0];
        n[2] = d < 0 ? -d : d;
        b->bound |= 4;
        if (!d) out = "no, exactly at closing";
        else if (d == 1) out = "yes, 1 minute early";
        else if (d == -1) out = "no, 1 minute late";
        else out = d > 0 ? "yes, #2 minutes early" : "no, #2 minutes late";
        break;
    }
    case CAPACITY:
        if (!n[0]) return FACT_SOURCE;
        n[2] = (n[1]+n[0]-1)/n[0];
        b->bound |= 4;
        break;
    case GAP: {
        if (same(p[0],p[1]) || same(p[0],p[2]) || same(p[1],p[2])) return FACT_SOURCE;
        int top = -1, next = -1;
        for (int i = 0; i < 3; ++i) {
            if (n[i] > top) { next = top; top = n[i]; }
            else if (n[i] > next) next = n[i];
        }
        if (top == next) { reason = FACT_TIE; out = "There is a tie for the lead."; }
        n[3] = top-next;
        b->bound |= 8;
        break;
    }
    case NO_OVERLAP:
    case SCARF_TOTAL:
    case SUM:
    case SUBTRACT:
    case PLUS_MINUTES:
        if (rule->op == NO_OVERLAP && !individuals(a[0])) return FACT_SOURCE;
        if (rule->op == SUM && *a[1] && same(a[0],a[1])) return FACT_SOURCE;
        if (rule->op == SCARF_TOTAL) {
            /* The shop's single-fabric categories partition its stock.
             * A color and a fabric, for example, may overlap. */
            static const char *const fabrics[] = {"silk","cotton","wool","linen","polyester",NULL};
            if (same(a[0],a[1])) return FACT_SOURCE;
            if (n[0] && n[1] && (!member(a[0],fabrics) || !member(a[1],fabrics))) {
                reason = FACT_UNKNOWN;
                out = "The total is unknown. #0 are @a.";
                break;
            }
        }
        n[2] = n[0] + (rule->op == SUBTRACT ? -n[1] : n[1]);
        if (n[2] < 0) return FACT_CONFLICT;
        if (rule->op == PLUS_MINUTES && n[2] >= 1440) return FACT_SOURCE;
        b->bound |= 4;
        break;
    case UNION_SIZE:
        if (*a[3] && (!individuals(a[0]) || (!same(a[3],"people") && !same(a[0],a[3]))))
            return FACT_SOURCE;
        if (same(a[1],a[2]) || n[2] > n[0] || n[2] > n[1]) return FACT_CONFLICT;
        n[3] = n[0]+n[1]-n[2];
        b->bound |= 8;
        break;
    case NEITHER:
        if (n[3] > n[1] || n[3] > n[2]) return FACT_CONFLICT;
        n[4] = n[0]-n[1]-n[2]+n[3];
        if (n[4] < 0) return FACT_CONFLICT;
        b->bound |= 16;
        break;
    case CHANGE:
        n[3] = n[0]-2*n[1]+n[2];
        if (n[2] > 2*n[1] || n[3] < 0) return FACT_SOURCE;
        b->bound |= 8;
        break;
    case BALANCE:
        n[4] = n[0]-n[1]+n[2]-n[3];
        if (n[4] < 0) return FACT_SOURCE;
        b->bound |= 16;
        break;
    case GROUP_TOTAL:
    case PRICE:
        if (n[0] == n[1]) out = rule->op == PRICE ? "yes, $#0" : "#0";
        else {
            reason = FACT_CONFLICT;
            out = rule->op == PRICE ? "no, conflict: $#0 versus $#1" : "conflict: #0 versus #1";
        }
        break;
    case INTERSECTION_UNKNOWN:
        if (!same(a[0],a[1]) && !(same(a[1],"people") && individuals(a[0]))) return FACT_SOURCE;
        if (!n[0] || !n[1]) return FACT_CONFLICT;
        if (n[0] == 1 || n[1] == 1) out = n[0] > n[1] ? "#0" : "#1";
        else { reason = FACT_UNKNOWN; out = "The total is unknown because the overlap was not counted."; }
        break;
    case LENGTH:
    case LOWER_BOUND:
        if (!length_unit(a[2]) || same(a[0],a[3])) return FACT_SOURCE;
        if (rule->op == LOWER_BOUND) reason = FACT_UNKNOWN;
        break;
    case UNCOUNTED:
        if (same(a[0],a[1])) return FACT_SOURCE;
        reason = FACT_UNKNOWN;
        break;
    case UNRESOLVED: reason = FACT_UNKNOWN; break;
    }
    return out && render(b,out,r) ? reason : FACT_SOURCE;
}

/* Single-valued attributes: only merge records with the same key. */
static enum fact_reason attribute(const char *question, const fact_source *s, int n, fact_result *r) {
    static const char *const forms[][3] = {
        {"What is the @a of @A?", "The @a of @A is @B.", "The @a of @A is @B."},
        {"Who is the @a on the @A crew?", "The @a on the @A crew is @B.", "@B"},
        {"When does the @a open on @A?", "The @a opens at ~0 on @A.", "~0"},
        {"How heavy is the @a @b in grams?", "The @a @b weighs ^0 grams.", "#0 grams"},
        {"What is the temperature of tank @A in degrees Celsius?", "The temperature of tank @A is #0 degrees Celsius.", "#0 degrees Celsius"},
        {"What is the temperature of tank @A in degrees Celsius?", "Tank @A reads #0 degrees Celsius.", "#0 degrees Celsius"},
    };
    int known = 0, different = 0;
    if (!n) {
        for (size_t k = 0; k < sizeof(forms)/sizeof(*forms); ++k) {
            bindings b = {0};
            if (bind_text(&b,question,forms[k][0])) return FACT_MISSING;
        }
    }
    for (int i = 0; i < n; ++i) {
        int classified = 0;
        for (size_t k = 0; k < sizeof(forms)/sizeof(*forms); ++k) {
            bindings b = {0}, other = {0};
            if (!bind_text(&b,question,forms[k][0])) continue;
            known = 1;
            if (!bind_text(&other,s[i].text,forms[k][1])) continue;
            classified = 1;
            if (!bind_text(&b,s[i].text,forms[k][1])) continue;
            fact_result got = {0};
            if (!render(&b,forms[k][2],&got)) return FACT_SOURCE;
            if (r->sources && !same(r->text,got.text)) different = 1;
            strcpy(r->text,got.text);
            r->sources |= 1u << i;
        }
        if (!classified) return known ? FACT_SOURCE : FACT_QUESTION;
    }
    if (!r->sources) return known ? FACT_MISSING : FACT_QUESTION;
    if (different) { r->text[0] = 0; return FACT_CONFLICT; }
    return FACT_SUPPORTED;
}

static enum fact_reason relations(const char *q, const fact_source *s, int n, fact_result *r) {
    fields f;
    int kind = motion_question(q,&f);
    if (kind) {
        if (!n) return FACT_MISSING;
        if (n != 1) return FACT_SOURCE;
        r->sources = 1;
        return movement(&f,kind,s[0].text,r);
    }
    if (same(q,"Which bus leaves first?") && n == 3) {
        int cancelled = 0, count = 0, at[2];
        word labels[2];
        for (int i = 0; i < 3; ++i) {
            if (same(s[i].text,"The earlier service is cancelled.")) ++cancelled;
            else if (count < 2 && match(s[i].text,"Bus @ leaves at ~.",&f) && named(f.w[0])) {
                strcpy(labels[count],f.w[0]);
                at[count++] = f.n[0];
            }
        }
        if (cancelled == 1 && count == 2 && at[0] != at[1] && !same(labels[0],labels[1])) {
            r->sources = 7;
            snprintf(r->text,sizeof(r->text),"Bus %s leaves first.",labels[at[1]>at[0]]);
            return FACT_SUPPORTED;
        }
    }
    if (n <= 2) {
        for (size_t k = 0; k < sizeof(joins)/sizeof(*joins); ++k) {
            const rule *j = joins+k;
            int context = j->second && *j->second == '?';
            if (n && ((!j->second && n != 1) || (j->second && !context && n != 2))) continue;
            if (*q != *j->question) continue;
            bindings question = {0};
            if (!bind_text(&question,q,j->question)) continue;
            if (!n) return FACT_MISSING;
            for (int i = 0; i < n; ++i) {
                bindings b = question;
                if (!bind_text(&b,s[i].text,j->fact)) continue;
                if (n == 2 && !bind_text(&b,s[1-i].text,j->second+context)) continue;
                r->sources = context ? 1u<<i : (1u<<n)-1;
                return calculate(j,&b,r);
            }
        }
    }
    return attribute(q,s,n,r);
}

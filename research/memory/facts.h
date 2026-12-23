#ifndef MOLTAR_FACTS_H
#define MOLTAR_FACTS_H

/* A closed English grammar for the opt-in checker. No tokenizer, scores,
 * generated answers or filesystem access in the source reader. */
enum verify_mode { VERIFY_OFF, VERIFY_SHADOW, VERIFY_STRICT };
enum fact_reason {
    FACT_SUPPORTED, FACT_UNKNOWN, FACT_MISSING, FACT_TIE, FACT_CONFLICT,
    FACT_QUESTION, FACT_SOURCE, FACT_INCOMPLETE
};

typedef struct {
    const char *text;
    int history; /* User statement, in chronological order after the passages. */
} fact_source;

typedef struct {
    enum fact_reason reason;
    unsigned sources; /* Bit i denotes input i, mapped to actual IDs by chat. */
    char text[512];
} fact_result;

int verify_parse(const char *name, enum verify_mode *mode);
const char *fact_reason_name(enum fact_reason reason);
const char *fact_decision(const fact_result *result, const char *draft);
void fact_check(const char *question, const fact_source *sources, int count,
                int complete, fact_result *result);

/* Text outside the prompt may veto verification, never supply an answer. */
int fact_irrelevant(const char *question, const char *passage);
int fact_repeatable(const char *question, const char *passage);
int fact_history_safe(const char *question, const char *omitted, const fact_source *sources, int count);

#endif

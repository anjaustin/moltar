include ../toolchain.mk

LCVDB_DIR = ../lcvdb
LCVDB_SRC = $(addprefix $(LCVDB_DIR)/,init_ref.c build_ref.c search_ref.c \
             $(if $(ARM64),distance.S,distance_ref.c))
LCVDB_HEADERS = $(addprefix $(LCVDB_DIR)/,lcvdb.h lcvdb_internal.h)
COMMON = project.c $(LCVDB_SRC)
FACT_HEADERS = facts.h movement.h relations.h count_words.h wordnet_tools.h
MEM_HEADERS = project.h prompt_builder.h group_count.h count_context.h departure.h departure_forms.h $(FACT_HEADERS) session.h recall.h utf8.h $(LCVDB_HEADERS)
SESSION_SRC = session.c recall.c $(LCVDB_SRC)
RAG_HEADERS = rag_client.h subproc.h ../colbert/rag_index.h ../colbert/colbert.h \
              ../evidence/text.h ../evidence/words.h \
              ../evidence/moltar_evidence.h ../evidence/evidence_weights.h ../evidence/lexical_weights.h
CHAT_SRC = $(SESSION_SRC) facts.c rag_worker.c ../evidence/policy.c ../evidence/guard.c

.PHONY: all agent server test check-model clean
TESTS = $(OUT)/test_project $(OUT)/test_prompt_builder $(OUT)/test_session $(OUT)/test_rag_client $(OUT)/test_http_stream $(OUT)/test_facts $(OUT)/test_partial $(OUT)/test_departure
all: agent server $(TESTS)
agent: $(OUT)/moltar-agent
server: $(OUT)/moltar-server

$(OUT):
	mkdir -p "$@"

$(OUT)/test_project: test_project.c $(COMMON) $(MEM_HEADERS) | $(OUT)
	$(CC) $(CPPFLAGS) $(CFLAGS) -I"$(LCVDB_DIR)" $(LDFLAGS) $(STATIC_LINK) \
		-o "$@" $(filter %.c %.S,$^) $(LDLIBS) -lm

$(OUT)/test_prompt_builder: test_prompt_builder.c prompt_builder.h group_count.h count_context.h count_words.h | $(OUT)
	$(CC) $(CPPFLAGS) $(CFLAGS) -UNDEBUG $(LDFLAGS) $(STATIC_LINK) -o "$@" $< $(LDLIBS)

$(OUT)/test_departure: test_departure.c departure.h departure_forms.h | $(OUT)
	$(CC) $(CPPFLAGS) $(CFLAGS) -UNDEBUG $(LDFLAGS) $(STATIC_LINK) -o "$@" $< $(LDLIBS)

$(OUT)/test_facts: test_facts.c facts.c $(FACT_HEADERS) | $(OUT)
	$(CC) $(CPPFLAGS) $(CFLAGS) -UNDEBUG $(LDFLAGS) $(STATIC_LINK) -o "$@" $(filter %.c,$^) $(LDLIBS)

$(OUT)/test_partial: ../cog-to-cogs/coverage/partial.c facts.c $(FACT_HEADERS) | $(OUT)
	$(CC) $(CPPFLAGS) $(CFLAGS) -UNDEBUG $(LDFLAGS) $(STATIC_LINK) -o "$@" $(filter %.c,$^) $(LDLIBS)

HTTP_HEADERS = http_stream.h http_ticket.h api_json.h
$(OUT)/test_http_stream: test_http_stream.c $(HTTP_HEADERS) utf8.h | $(OUT)
	$(CC) $(CPPFLAGS) $(CFLAGS) -UNDEBUG $(LDFLAGS) $(STATIC_LINK) -o "$@" $< $(LDLIBS)

$(OUT)/test_rag_client: test_rag_client.c rag_worker.c rag_client.h subproc.h utf8.h ../colbert/rag_index.h ../colbert/colbert.h | $(OUT)
	$(CC) $(CPPFLAGS) $(CFLAGS) -UNDEBUG -DRAG_TIMEOUT_MS=1500 $(LDFLAGS) $(STATIC_LINK) -o "$@" $(filter %.c,$^) $(LDLIBS)

$(OUT)/test_session: test_session.c $(SESSION_SRC) $(MEM_HEADERS) | $(OUT)
	$(CC) $(CPPFLAGS) $(CFLAGS) -UNDEBUG $(LDFLAGS) $(STATIC_LINK) \
		-o "$@" $(filter %.c %.S,$^) $(LDLIBS) -lm

$(OUT)/moltar-agent $(OUT)/moltar-server: $(OUT)/moltar-%: moltar-%.c chat.c chat.h $(CHAT_SRC) $(MEM_HEADERS) $(RAG_HEADERS) $(HTTP_HEADERS) | $(OUT)
	$(CC) $(CPPFLAGS) $(CFLAGS) $(LLAMA_INC) $(LDFLAGS) -pthread \
		-o "$@" $(filter %.c %.S,$^) $(LLAMA_LIBS) $(LDLIBS) -lm

$(OUT)/test_chat: test_chat.c chat.c chat.h $(CHAT_SRC) $(MEM_HEADERS) $(RAG_HEADERS) | $(OUT)
	$(CC) $(CPPFLAGS) $(CFLAGS) -UNDEBUG $(LLAMA_INC) $(LDFLAGS) -pthread \
		-o "$@" test_chat.c $(CHAT_SRC) $(LLAMA_LIBS) $(LDLIBS) -lm

$(OUT)/test_interrupted: test_chat.c moltar-server.c $(HTTP_HEADERS) chat.c chat.h $(CHAT_SRC) $(MEM_HEADERS) $(RAG_HEADERS) | $(OUT)
	$(CC) $(CPPFLAGS) $(CFLAGS) -DTEST_INTERRUPTED_SERVER $(LLAMA_INC) $(LDFLAGS) -pthread \
		-o "$@" test_chat.c $(CHAT_SRC) $(LLAMA_LIBS) $(LDLIBS) -lm

$(OUT)/test_interrupted_agent: test_chat.c moltar-agent.c chat.c chat.h $(CHAT_SRC) $(MEM_HEADERS) $(RAG_HEADERS) | $(OUT)
	$(CC) $(CPPFLAGS) $(CFLAGS) -DTEST_INTERRUPTED_AGENT $(LLAMA_INC) $(LDFLAGS) -pthread \
		-o "$@" test_chat.c $(CHAT_SRC) $(LLAMA_LIBS) $(LDLIBS) -lm

# Opt-in first-turn measurements. Historical builds use the original chat sources.
$(OUT)/cog-natural: ../cog-to-cogs/natural.c moltar-server.c chat.c chat.h $(HTTP_HEADERS) $(CHAT_SRC) $(MEM_HEADERS) $(RAG_HEADERS) | $(OUT)
	$(CC) $(CPPFLAGS) $(CFLAGS) -UNDEBUG $(LLAMA_INC) $(LDFLAGS) -pthread \
		-o "$@" $< $(CHAT_SRC) $(LLAMA_LIBS) $(LDLIBS) -lm

check-model: agent server $(OUT)/test_chat $(OUT)/test_interrupted $(OUT)/test_interrupted_agent
	python3 test_chat.py --bin "$(abspath $(OUT))" --model "$(MODEL)"

test: $(TESTS)
	$(RUN) "$(OUT)/test_project"
	$(RUN) "$(OUT)/test_prompt_builder"
	$(RUN) "$(OUT)/test_session"
	$(RUN) "$(OUT)/test_rag_client"
	$(RUN) "$(OUT)/test_http_stream"
	$(RUN) "$(OUT)/test_facts"
	$(RUN) "$(OUT)/test_partial"
	$(RUN) "$(OUT)/test_departure"

clean:
	rm -f $(foreach program,$(TESTS),"$(program)") "$(OUT)/test_chat" \
		"$(OUT)/test_interrupted" "$(OUT)/test_interrupted_agent" "$(OUT)/moltar-agent" "$(OUT)/moltar-server" \
		"$(OUT)/cog-natural"

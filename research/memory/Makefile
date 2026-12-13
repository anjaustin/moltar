include ../toolchain.mk

LCVDB_DIR = ../lcvdb
LCVDB_SRC = $(addprefix $(LCVDB_DIR)/,init_ref.c build_ref.c search_ref.c \
             $(if $(ARM64),distance.S,distance_ref.c))
LCVDB_HEADERS = $(addprefix $(LCVDB_DIR)/,lcvdb.h lcvdb_internal.h)
COMMON = project.c $(LCVDB_SRC)
MEM_HEADERS = project.h session.h chat_prompt.h prompt_builder.h $(LCVDB_HEADERS)
RAG_HEADERS = rag_client.h subproc.h ../colbert/rag_index.h ../colbert/colbert.h

LLAMA_DIR ?= ../llama.cpp
LLAMA_LIB_DIR ?= $(LLAMA_DIR)/$(if $(filter host,$(TARGET)),build,build-$(TARGET))/bin
LLAMA_INC = -I"$(LLAMA_DIR)/include" -I"$(LLAMA_DIR)/ggml/include"
LLAMA_LIBS = -L"$(LLAMA_LIB_DIR)" -lllama -lggml -lggml-base
ifeq ($(TARGET),android)
    LLAMA_LIBS += -Wl,-rpath,'$$ORIGIN' -Wl,-rpath,/data/local/tmp
else
    LLAMA_LIBS += -Wl,-rpath,"$(abspath $(LLAMA_LIB_DIR))"
endif

.PHONY: all agent server test clean
all: $(OUT)/test_project $(OUT)/test_prompt_builder
agent: $(OUT)/moltar-agent
server: $(OUT)/moltar-server

$(OUT):
	mkdir -p "$@"

$(OUT)/test_project: test_project.c $(COMMON) $(MEM_HEADERS) | $(OUT)
	$(CC) $(CPPFLAGS) $(CFLAGS) -I"$(LCVDB_DIR)" $(LDFLAGS) $(STATIC_LINK) \
		-o "$@" $(filter %.c %.S,$^) $(LDLIBS) -lm

$(OUT)/test_prompt_builder: test_prompt_builder.c prompt_builder.h | $(OUT)
	$(CC) $(CPPFLAGS) $(CFLAGS) -UNDEBUG $(LDFLAGS) $(STATIC_LINK) -o "$@" $< $(LDLIBS)

$(OUT)/moltar-agent $(OUT)/moltar-server: $(OUT)/moltar-%: moltar-%.c $(COMMON) $(MEM_HEADERS) $(RAG_HEADERS) api_json.h | $(OUT)
	$(CC) $(CPPFLAGS) $(CFLAGS) $(LLAMA_INC) $(LDFLAGS) -pthread \
		-o "$@" $(filter %.c %.S,$^) $(LLAMA_LIBS) $(LDLIBS) -lm

test: all
	$(RUN) "$(OUT)/test_project"
	$(RUN) "$(OUT)/test_prompt_builder"

clean:
	rm -f "$(OUT)/test_project" "$(OUT)/test_prompt_builder" "$(OUT)/moltar-agent" "$(OUT)/moltar-server"

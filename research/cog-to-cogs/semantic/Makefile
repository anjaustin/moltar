include ../../toolchain.mk
LLAMA_DIR = ../../llama.cpp
MEM = ../../memory
CFLAGS += -Werror
OUT := $(if $(filter .,$(OUT)),build/host,$(OUT))

.PHONY: all test model
all: $(OUT)/semantic
model: $(OUT)/semantic-model $(OUT)/pieces $(OUT)/structured

$(OUT):
	mkdir -p "$@"

$(OUT)/semantic: main.c store.c reader.c semantic.h $(MEM)/utf8.h $(MEM)/api_json.h | $(OUT)
	$(CC) $(CPPFLAGS) $(CFLAGS) -o "$@" main.c store.c reader.c $(LDFLAGS) -lz

$(OUT)/structured: structured.c reader.c semantic.h | $(OUT)
	$(CC) $(CPPFLAGS) $(CFLAGS) -UNDEBUG -o "$@" structured.c reader.c $(LDFLAGS)

$(OUT)/semantic-model: model.c semantic.h $(MEM)/prompt_builder.h $(MEM)/api_json.h $(MEM)/utf8.h | $(OUT)
	$(CC) $(CPPFLAGS) $(CFLAGS) -UNDEBUG $(LLAMA_INC) -o "$@" $< $(LDFLAGS) $(LLAMA_LIBS) -lm

$(OUT)/pieces: ../verification/pieces.c | $(OUT)
	$(CC) $(CPPFLAGS) $(CFLAGS) -UNDEBUG $(LLAMA_INC) -o "$@" $< $(LDFLAGS) $(LLAMA_LIBS)

test: all
	python3 -IB test_semantic.py "$(OUT)/semantic"

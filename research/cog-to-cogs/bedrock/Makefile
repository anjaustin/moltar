OUT ?= ../../../build/bedrock-tools
LLAMA := ../../llama.cpp
CFLAGS ?= -O2 -Wall -Wextra -Werror
all: $(OUT)/routes $(OUT)/projection

$(OUT):
	mkdir -p "$@"

$(OUT)/routes: routes.c | $(OUT)
	$(CC) $(CFLAGS) -UNDEBUG -I"$(LLAMA)/include" -I"$(LLAMA)/ggml/include" -o "$@" "$<" \
		-L"$(LLAMA_LIB_DIR)" -Wl,-rpath,"$(LLAMA_LIB_DIR)" -lllama -lggml -lggml-base -lm

$(OUT)/projection: projection.c | $(OUT)
	$(CC) $(CFLAGS) -UNDEBUG -ffp-contract=off -o "$@" "$<" -lm

.PHONY: all

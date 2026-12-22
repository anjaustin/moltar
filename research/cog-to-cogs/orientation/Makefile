OUT ?= ../../../build/bedrock-tools
LLAMA := ../../llama.cpp
CFLAGS ?= -O2 -Wall -Wextra -Werror

$(OUT)/first: first.c
	mkdir -p "$(OUT)"
	$(CC) $(CFLAGS) -UNDEBUG -I"$(LLAMA)/include" -I"$(LLAMA)/ggml/include" -o "$@" "$<" \
		-L"$(LLAMA_LIB_DIR)" -Wl,-rpath,"$(LLAMA_LIB_DIR)" -lllama -lggml -lggml-base -lm

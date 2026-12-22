$(OUT)/late: late.c residual.c | $(OUT)
	$(CC) $(CFLAGS) -UNDEBUG -ffp-contract=off -I"$(LLAMA)/include" -I"$(LLAMA)/ggml/include" -o "$@" "$<" \
		-L"$(LLAMA_LIB_DIR)" -Wl,-rpath,"$(LLAMA_LIB_DIR)" -lllama -lggml -lggml-base -lm

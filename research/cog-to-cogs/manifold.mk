# Opt-in, from research/memory. No production build or sampler changes.
$(OUT)/cog-manifold: ../cog-to-cogs/manifold.c chat.c chat.h $(CHAT_SRC) $(MEM_HEADERS) $(RAG_HEADERS) | $(OUT)
	$(CC) $(CPPFLAGS) $(CFLAGS) -UNDEBUG $(LLAMA_INC) $(LDFLAGS) -pthread \
		-o "$@" $< $(CHAT_SRC) $(LLAMA_LIBS) $(LDLIBS) -lm

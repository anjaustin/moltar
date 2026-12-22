$(OUT)/cog-distinction: ../cog-to-cogs/distinction.c ../cog-to-cogs/manifold.c chat.c chat.h $(CHAT_SRC) $(MEM_HEADERS) $(RAG_HEADERS) | $(OUT)
	$(CC) $(CPPFLAGS) $(CFLAGS) -UNDEBUG $(LLAMA_INC) $(LDFLAGS) -pthread \
		-o "$@" $< $(CHAT_SRC) $(LLAMA_LIBS) $(LDLIBS) -lm

$(OUT)/cog-layers: ../cog-to-cogs/distinction_layers.c ../cog-to-cogs/probe.c | $(OUT)
	$(CC) $(CPPFLAGS) $(CFLAGS) -UNDEBUG $(LLAMA_INC) $(LDFLAGS) -pthread \
		-o "$@" $< $(LLAMA_LIBS) $(LDLIBS) -lm

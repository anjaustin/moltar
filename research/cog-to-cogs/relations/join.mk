# Research only. Include alongside research/memory/Makefile.
JOIN := ../cog-to-cogs/relations/join.c
$(OUT)/rel-join: $(JOIN) ../cog-to-cogs/manifold.c chat.c chat.h $(CHAT_SRC) $(MEM_HEADERS) $(RAG_HEADERS) | $(OUT)
	$(CC) $(CPPFLAGS) $(CFLAGS) -UNDEBUG $(LLAMA_INC) $(LDFLAGS) -pthread \
		-o "$@" $< $(CHAT_SRC) $(LLAMA_LIBS) $(LDLIBS) -lm

# Opt-in, first-turn measurement only. Use after research/memory/Makefile.
$(OUT)/cog-remedy: ../cog-to-cogs/remedy.c moltar-server.c chat.c chat.h $(HTTP_HEADERS) $(CHAT_SRC) $(MEM_HEADERS) $(RAG_HEADERS) | $(OUT)
	$(CC) $(CPPFLAGS) $(CFLAGS) -UNDEBUG $(LLAMA_INC) $(LDFLAGS) -pthread \
		-o "$@" $< $(CHAT_SRC) $(LLAMA_LIBS) $(LDLIBS) -lm

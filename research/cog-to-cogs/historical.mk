# Append to the d92f57f memory Makefile in a disposable historical source tree.
$(OUT)/cog-trace: ../cog-to-cogs/trace.c chat.c chat.h $(CHAT_SRC) $(MEM_HEADERS) $(RAG_HEADERS) | $(OUT)
	$(CC) $(CPPFLAGS) $(CFLAGS) -UNDEBUG $(LLAMA_INC) $(LDFLAGS) -pthread \
		-o "$@" $< $(CHAT_SRC) $(LLAMA_LIBS) $(LDLIBS) -lm

$(OUT)/cog-probe: ../cog-to-cogs/probe.c | $(OUT)
	$(CC) $(CPPFLAGS) $(CFLAGS) -UNDEBUG $(LLAMA_INC) $(LDFLAGS) -pthread \
		-o "$@" $< $(LLAMA_LIBS) $(LDLIBS) -lm

$(OUT)/cog-server: ../cog-to-cogs/clock.c moltar-server.c chat.c chat.h $(HTTP_HEADERS) $(CHAT_SRC) $(MEM_HEADERS) $(RAG_HEADERS) | $(OUT)
	$(CC) $(CPPFLAGS) $(CFLAGS) -UNDEBUG $(LLAMA_INC) $(LDFLAGS) -pthread \
		-o "$@" $< chat.c $(CHAT_SRC) $(LLAMA_LIBS) $(LDLIBS) -lm

$(OUT)/cog-live: ../cog-to-cogs/live.c moltar-server.c chat.c chat.h $(HTTP_HEADERS) $(CHAT_SRC) $(MEM_HEADERS) $(RAG_HEADERS) | $(OUT)
	$(CC) $(CPPFLAGS) $(CFLAGS) -UNDEBUG $(LLAMA_INC) $(LDFLAGS) -pthread \
		-o "$@" $< $(CHAT_SRC) $(LLAMA_LIBS) $(LDLIBS) -lm

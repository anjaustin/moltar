# Use as a second makefile in research/memory.
V = ../cog-to-cogs/verification
$(OUT)/verified-server: $(V)/observer.c moltar-server.c chat.c chat.h $(CHAT_SRC) $(HTTP_HEADERS) $(MEM_HEADERS) $(RAG_HEADERS) | $(OUT)
	$(CC) $(CPPFLAGS) $(CFLAGS) -UNDEBUG $(LLAMA_INC) $(LDFLAGS) -pthread \
		-o "$@" $< $(CHAT_SRC) $(LLAMA_LIBS) $(LDLIBS) -lm
$(OUT)/fact-tool: $(V)/tool.c facts.c $(SESSION_SRC) $(MEM_HEADERS) | $(OUT)
	$(CC) $(CPPFLAGS) $(CFLAGS) -UNDEBUG $(LDFLAGS) -o "$@" $(filter %.c %.S,$^) $(LDLIBS) -lm

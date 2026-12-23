# Include from research/memory alongside its Makefile. No default targets.
REL := ../cog-to-cogs/relations
$(OUT)/splice: $(REL)/splice.c | $(OUT)
	$(CC) $(CPPFLAGS) $(CFLAGS) -UNDEBUG $(LLAMA_INC) $(LDFLAGS) -o "$@" $< $(LLAMA_LIBS) $(LDLIBS) -lm

$(OUT)/fixed: $(REL)/fixed.c $(REL)/../natural.c moltar-server.c chat.c chat.h $(HTTP_HEADERS) $(CHAT_SRC) $(MEM_HEADERS) $(RAG_HEADERS) | $(OUT)
	$(CC) $(CPPFLAGS) $(CFLAGS) -UNDEBUG $(LLAMA_INC) $(LDFLAGS) -pthread \
		-o "$@" $< $(CHAT_SRC) $(LLAMA_LIBS) $(LDLIBS) -lm

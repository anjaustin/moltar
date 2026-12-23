# Include after the memory Makefile. Only headers and libraries are needed.
$(OUT)/test_omissions: ../cog-to-cogs/coverage/omissions.c chat.c chat.h $(CHAT_SRC) $(MEM_HEADERS) $(RAG_HEADERS) | $(OUT)
	$(CC) $(CPPFLAGS) $(CFLAGS) -UNDEBUG $(LLAMA_INC) $(LDFLAGS) -pthread \
		-o "$@" $< $(CHAT_SRC) $(LLAMA_LIBS) $(LDLIBS) -lm

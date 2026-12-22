# Use from research/memory via make -f Makefile -f ../cog-to-cogs/cross.mk
$(OUT)/cog-cross: ../cog-to-cogs/cross.c ../cog-to-cogs/trace.c chat.c chat.h $(CHAT_SRC) $(MEM_HEADERS) $(RAG_HEADERS) | $(OUT)
	$(CC) $(CPPFLAGS) $(CFLAGS) -UNDEBUG $(LLAMA_INC) $(LDFLAGS) -pthread \
		-o "$@" $< $(CHAT_SRC) $(LLAMA_LIBS) $(LDLIBS) -lm

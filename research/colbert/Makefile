include ../toolchain.mk

KERNEL = $(if $(HAS_SDOT),maxsim_neon.S,maxsim_ref.c)
COMMON = colbert.c $(KERNEL)
PROGRAMS = $(addprefix $(OUT)/,test_colbert moltar_rag)

.PHONY: all test native clean
all: native $(PROGRAMS)
native: $(OUT)/moltar_rag_native

$(OUT):
	mkdir -p "$@"

$(OUT)/test_colbert: test_colbert.c $(COMMON) colbert.h | $(OUT)
	$(CC) $(CPPFLAGS) $(CFLAGS) $(LDFLAGS) $(STATIC_LINK) -o "$@" $(filter %.c %.S,$^) $(LDLIBS) -lm

RAG_SRC = moltar_rag.c $(COMMON) colbert.h rag_index.h embedding.h ../memory/subproc.h ../memory/utf8.h
$(OUT)/moltar_rag: $(RAG_SRC) | $(OUT)
	$(CC) $(CPPFLAGS) $(CFLAGS) $(LDFLAGS) $(STATIC_LINK) -o "$@" $(filter %.c %.S,$^) $(LDLIBS) -lm

$(OUT)/moltar_rag_native: $(RAG_SRC) native_encoder.h | $(OUT)
	$(CC) $(CPPFLAGS) $(CFLAGS) -DMOLTAR_LINK_LLAMA $(LLAMA_INC) $(LDFLAGS) \
		-o "$@" $(filter %.c %.S,$^) $(LLAMA_LIBS) $(LDLIBS) -lm

test: $(PROGRAMS)
	$(RUN) "$(OUT)/test_colbert"
ifeq ($(TARGET),host)
	python3 test_index.py "$(OUT)/moltar_rag"
endif

clean:
	rm -f $(PROGRAMS) "$(OUT)/moltar_rag_native"

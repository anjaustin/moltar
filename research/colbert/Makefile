include ../toolchain.mk

KERNEL = $(if $(HAS_SDOT),maxsim_neon.S,maxsim_ref.c)
COMMON = colbert.c $(KERNEL)
EVIDENCE = evidence.h ../evidence/features.c ../evidence/score.c ../evidence/moltar_evidence.h ../evidence/text.h \
           ../evidence/evidence_weights.h ../evidence/lexical_weights.h ../evidence/words.h
PROGRAMS = $(addprefix $(OUT)/,test_colbert moltar_rag)

.PHONY: all test native pairs clean
all: native $(PROGRAMS)
native: $(OUT)/moltar_rag_native
pairs: $(OUT)/build/evidence_pairs

$(OUT):
	mkdir -p "$@"

$(OUT)/test_colbert: test_colbert.c $(COMMON) colbert.h $(EVIDENCE) | $(OUT)
	$(CC) $(CPPFLAGS) $(CFLAGS) $(LDFLAGS) $(STATIC_LINK) -o "$@" $(filter %.c %.S,$^) $(LDLIBS) -lm

RAG_SRC = moltar_rag.c $(COMMON) colbert.h rag_index.h embedding.h ../memory/subproc.h ../memory/utf8.h
$(OUT)/moltar_rag: $(RAG_SRC) | $(OUT)
	$(CC) $(CPPFLAGS) $(CFLAGS) $(LDFLAGS) $(STATIC_LINK) -o "$@" $(filter %.c %.S,$^) $(LDLIBS) -lm

$(OUT)/build/evidence_pairs: evidence_pairs.c $(EVIDENCE) $(COMMON) embedding.h \
                            native_encoder.h colbert.h rag_index.h ../memory/subproc.h ../memory/utf8.h
	mkdir -p "$(@D)"
	$(CC) $(CPPFLAGS) $(CFLAGS) -DMOLTAR_LINK_LLAMA $(LLAMA_INC) $(LDFLAGS) \
		-o "$@" $(filter %.c %.S,$^) $(LLAMA_LIBS) $(LDLIBS) -lm

$(OUT)/moltar_rag_native: $(RAG_SRC) native_encoder.h $(EVIDENCE) | $(OUT)
	$(CC) $(CPPFLAGS) $(CFLAGS) -DMOLTAR_LINK_LLAMA $(LLAMA_INC) $(LDFLAGS) \
		-o "$@" $(filter %.c %.S,$^) $(LLAMA_LIBS) $(LDLIBS) -lm

$(OUT)/test_encoder: test_encoder.c $(COMMON) $(EVIDENCE) native_encoder.h embedding.h \
                     colbert.h rag_index.h ../memory/subproc.h ../memory/utf8.h | $(OUT)
	$(CC) $(CPPFLAGS) $(CFLAGS) -UNDEBUG -DMOLTAR_LINK_LLAMA $(LLAMA_INC) $(LDFLAGS) \
		-o "$@" $(filter %.c %.S,$^) $(LLAMA_LIBS) $(LDLIBS) -lm

test: $(PROGRAMS)
	$(RUN) "$(OUT)/test_colbert"
ifeq ($(TARGET),host)
	python3 test_index.py "$(OUT)/moltar_rag"
endif

clean:
	rm -f $(PROGRAMS) "$(OUT)/moltar_rag_native" "$(OUT)/test_encoder" "$(OUT)/build/evidence_pairs"

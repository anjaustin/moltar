include ../toolchain.mk

KERNEL = $(if $(HAS_SDOT),maxsim_neon.S,maxsim_ref.c)
COMMON = colbert.c $(KERNEL)
PROGRAMS = $(addprefix $(OUT)/,test_colbert moltar_rag)

.PHONY: all test clean
all: $(PROGRAMS)

$(OUT):
	mkdir -p "$@"

$(OUT)/test_colbert: test_colbert.c $(COMMON) colbert.h | $(OUT)
	$(CC) $(CPPFLAGS) $(CFLAGS) $(LDFLAGS) $(STATIC_LINK) -o "$@" $(filter %.c %.S,$^) $(LDLIBS) -lm

$(OUT)/moltar_rag: moltar_rag.c $(COMMON) colbert.h rag_index.h ../memory/subproc.h | $(OUT)
	$(CC) $(CPPFLAGS) $(CFLAGS) $(LDFLAGS) $(STATIC_LINK) -o "$@" $(filter %.c %.S,$^) $(LDLIBS) -lm

test: $(OUT)/test_colbert
	$(RUN) "$(OUT)/test_colbert"

clean:
	rm -f $(PROGRAMS)

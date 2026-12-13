# L-Cache VDB test programs
include ../toolchain.mk

DISTANCE = $(if $(ARM64),distance.S,distance_ref.c)
COMMON = init_ref.c build_ref.c search_ref.c $(DISTANCE)
HEADERS = lcvdb.h lcvdb_internal.h
PROGRAMS = $(addprefix $(OUT)/,test_lcvdb test_recall test_bench)
OBJECTS = $(addprefix $(OUT)/,$(addsuffix .o,$(basename $(COMMON))))

.PHONY: all test recall bench clean size abi
all: $(PROGRAMS)

$(OUT):
	mkdir -p "$@"

$(OUT)/test_%: test_%.c $(COMMON) $(HEADERS) | $(OUT)
	$(CC) $(CPPFLAGS) $(CFLAGS) $(LDFLAGS) $(STATIC_LINK) -o "$@" $(filter %.c %.S,$^) $(LDLIBS)

test: $(OUT)/test_lcvdb
	$(RUN) "$(OUT)/test_lcvdb"

recall: $(OUT)/test_recall
	$(RUN) "$(OUT)/test_recall"

bench: $(OUT)/test_bench
	$(RUN) "$(OUT)/test_bench"

ifeq ($(ELF_ARM64),yes)
$(OUT)/test_abi: test_abi.S distance.S | $(OUT)
	$(CC) $(CPPFLAGS) $(ASFLAGS) $(LDFLAGS) -o "$@" $^ -nostdlib -static

abi: $(OUT)/test_abi
	$(RUN) "$(OUT)/test_abi"
else
abi:
	@printf '%s\n' 'The ABI probe requires AArch64 Linux or Android.' >&2
	@exit 1
endif

$(OUT)/%.o: %.c $(HEADERS) | $(OUT)
	$(CC) $(CPPFLAGS) $(CFLAGS) -c $< -o "$@"

$(OUT)/%.o: %.S | $(OUT)
	$(CC) $(CPPFLAGS) $(ASFLAGS) -c $< -o "$@"

size: $(OBJECTS)
	$(SIZE) $(OBJECTS)

clean:
	rm -f $(PROGRAMS) "$(OUT)/test_abi" $(OBJECTS)

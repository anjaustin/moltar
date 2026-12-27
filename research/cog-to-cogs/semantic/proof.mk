# Link the test with the same toolchain and sanitizer flags as shared.o.
include Makefile
include checked.mk

$(OUT)/proof_test: proof_test.c $(OUT)/semantic3
	$(CC) $(CPPFLAGS) $(CFLAGS) -UNDEBUG -I. -I"$(OUT)" -o "$@" \
		proof_test.c "$(OUT)/store3.c" "$(OUT)/shared.o" events.c $(LDFLAGS) $(LDLIBS) -lz

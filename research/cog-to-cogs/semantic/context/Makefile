include ../../../toolchain.mk
OUT := $(if $(filter .,$(OUT)),build/host,$(OUT))
LOCAL = main.c evidence.c reason.c verify.c archive.c
PARENT = ../reader.c ../events.c ../identity/identity.c ../semantic.h

.PHONY: all
all: $(OUT)/context

$(OUT)/context: $(LOCAL) context.h $(PARENT) ../../../memory/api_json.h ../../../memory/utf8.h Makefile
	mkdir -p "$(OUT)"
	$(CC) $(CPPFLAGS) $(CFLAGS) -Werror -I.. -Dextract=initial_read -c ../reader.c -o "$(OUT)/reader.o"
	$(CC) $(CPPFLAGS) $(CFLAGS) -Werror -I.. -Dextract=read_mentions -c ../events.c -o "$(OUT)/events.o"
	$(CC) $(CPPFLAGS) $(CFLAGS) -Werror -I.. -o "$@" $(LOCAL) ../identity/identity.c \
		"$(OUT)/reader.o" "$(OUT)/events.o" $(LDFLAGS) -lz

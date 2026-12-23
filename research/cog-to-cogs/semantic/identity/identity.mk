# In semantic/: make -f Makefile -f checked.mk -f identity/identity.mk OUT=... identity
.PHONY: identity
identity: $(OUT)/linked $(OUT)/structured

$(OUT)/linked: $(OUT)/semantic3 identity/identity.c identity/schema.py
	python3 -IB identity/schema.py "$(OUT)"
	$(CC) $(CPPFLAGS) $(CFLAGS) -Dextract=read_mentions -c events.c -o "$(OUT)/mentions.o"
	$(CC) $(CPPFLAGS) $(CFLAGS) -I. -o "$@" "$(OUT)/main3.c" "$(OUT)/store4.c" \
		identity/identity.c "$(OUT)/mentions.o" "$(OUT)/shared.o" $(LDFLAGS) -lz

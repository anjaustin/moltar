# Add to the first Makefile with -f. Keep the first collector rebuildable.
# Bump the on-disk version so old interpretations require reingestion.
.PHONY: revision
revision: $(OUT)/semantic2

$(OUT)/semantic2: main.c reader2.c reader.c store.c semantic.h $(MEM)/api_json.h $(MEM)/utf8.h | $(OUT)
	sed 's/0x314d534d/0x324d534d/' store.c > "$(OUT)/store2.c"
	$(CC) $(CPPFLAGS) $(CFLAGS) -I. -o "$@" main.c reader2.c "$(OUT)/store2.c" $(LDFLAGS) -lz

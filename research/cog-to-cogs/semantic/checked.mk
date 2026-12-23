# Use with -f Makefile -f checked.mk. Keep both previous trials immutable.
.PHONY: checked
checked: $(OUT)/semantic3

$(OUT)/semantic3: main.c store.c reader.c semantic.h compose.py events.c verify.h $(MEM)/api_json.h $(MEM)/utf8.h | $(OUT)
	python3 -IB compose.py "$(OUT)"
	$(CC) $(CPPFLAGS) $(CFLAGS) -Dextract=initial_read -c reader.c -o "$(OUT)/shared.o"
	$(CC) $(CPPFLAGS) $(CFLAGS) -I. -o "$@" "$(OUT)/main3.c" "$(OUT)/store3.c" events.c "$(OUT)/shared.o" $(LDFLAGS) -lz

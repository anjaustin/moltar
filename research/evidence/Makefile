# Self-contained: no llama.cpp, SDK or checkpoint is needed on the host.
TARGET ?= host
OUT ?= build/$(TARGET)
CFLAGS ?= -O2 -Wall -Wextra
HOST_OS := $(shell uname -s)
ifeq ($(TARGET),android)
    ANDROID_NDK ?= $(if $(ANDROID_NDK_HOME),$(ANDROID_NDK_HOME),/opt/android-ndk-r27c)
    ANDROID_API ?= 33
    NDK_HOST ?= $(if $(filter Darwin,$(HOST_OS)),darwin-x86_64,linux-x86_64)
    NDK_BIN := $(ANDROID_NDK)/toolchains/llvm/prebuilt/$(NDK_HOST)/bin
    CC = "$(NDK_BIN)/aarch64-linux-android$(ANDROID_API)-clang"
    AR = "$(NDK_BIN)/llvm-ar"
else ifneq ($(TARGET),host)
    $(error Use TARGET=host or TARGET=android)
endif

NAME = libmoltar_evidence
STATIC = $(OUT)/$(NAME).a
SOEXT ?= $(if $(filter host-Darwin,$(TARGET)-$(HOST_OS)),dylib,so)
SHARED = $(OUT)/$(NAME).$(SOEXT)
SHARED_FLAGS ?= $(if $(filter dylib,$(SOEXT)),-dynamiclib -install_name @rpath/$(NAME).dylib,-shared)
ifeq ($(TARGET),host)
    TEST_LIB = $(SHARED)
    TEST_LINK = -L"$(OUT)" -lmoltar_evidence -Wl,-rpath,'$(if $(filter dylib,$(SOEXT)),@loader_path,$$ORIGIN)'
else
    TEST_LIB = $(STATIC)
    TEST_LINK = "$(STATIC)"
endif
OBJECTS = $(addprefix $(OUT)/,score.o features.o policy.o guard.o)
HEADERS = moltar_evidence.h evidence_weights.h lexical_weights.h text.h words.h

.PHONY: all static shared cli test clean
all: static shared cli
static: $(STATIC)
shared: $(SHARED)
cli: $(OUT)/moltar-evidence

$(OUT):
	mkdir -p "$@"

$(OUT)/%.o: %.c $(HEADERS) | $(OUT)
	$(CC) $(CPPFLAGS) $(CFLAGS) -std=c11 -fPIC -c "$<" -o "$@"

$(STATIC): $(OBJECTS)
	ZERO_AR_DATE=1 $(AR) rcs "$@" $^

$(SHARED): $(OBJECTS)
	$(CC) $(CFLAGS) $(SHARED_FLAGS) $(LDFLAGS) -o "$@" $^ $(LDLIBS) -lm

$(OUT)/moltar-evidence: cli.c moltar_evidence.h $(STATIC)
	$(CC) $(CPPFLAGS) $(CFLAGS) -std=c11 $(LDFLAGS) -o "$@" "$<" "$(STATIC)" $(LDLIBS) -lm

$(OUT)/test_review: examples/review.h
$(OUT)/test_evidence $(OUT)/test_review: $(OUT)/%: %.c moltar_evidence.h $(TEST_LIB)
	$(CC) $(CPPFLAGS) $(CFLAGS) -std=c11 -UNDEBUG $(LDFLAGS) -o "$@" "$<" $(TEST_LINK) $(LDLIBS) -lm

test: all $(OUT)/test_evidence $(OUT)/test_review
	$(RUN) "$(OUT)/test_evidence"
	$(RUN) "$(OUT)/test_review"
	$(RUN) "$(OUT)/moltar-evidence" --lexical 'How much is the pass?' 'The pass costs 12 dollars.'

clean:
	rm -f $(OBJECTS) "$(STATIC)" "$(SHARED)" "$(OUT)/moltar-evidence" "$(OUT)/test_evidence" "$(OUT)/test_review"

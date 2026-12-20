# Native host build by default; TARGET=android builds for the phone.
TARGET ?= host
HOST_OS := $(shell uname -s)
HOST_ARCH := $(shell uname -m)
OUT ?= $(if $(filter host,$(TARGET)),.,build/$(TARGET))
CFLAGS ?= -O2 -Wall -Wextra
SIZE ?= size

ifeq ($(TARGET),android)
    ANDROID_NDK ?= $(if $(ANDROID_NDK_HOME),$(ANDROID_NDK_HOME),/opt/android-ndk-r27c)
    NDK_HOST ?= $(if $(filter Darwin,$(HOST_OS)),darwin-x86_64,linux-x86_64)
    ANDROID_API ?= 33
    NDK_CC ?= $(ANDROID_NDK)/toolchains/llvm/prebuilt/$(NDK_HOST)/bin/aarch64-linux-android$(ANDROID_API)-clang
    CC = "$(NDK_CC)"
    ARM64 := yes
    HAS_SDOT := yes
    ELF_ARM64 := yes
else ifeq ($(TARGET),linux-arm64)
    CC = aarch64-linux-gnu-gcc
    ARM64 := yes
    HAS_SDOT := yes
    ELF_ARM64 := yes
    STATIC_LINK := -static
    RUN ?= qemu-aarch64
    SIZE = aarch64-linux-gnu-size
else ifeq ($(TARGET),host)
    ifneq ($(filter arm64 aarch64,$(HOST_ARCH)),)
        ARM64 := yes
        HAS_SDOT := $(if $(filter Darwin,$(HOST_OS)),yes)
        ELF_ARM64 := $(if $(filter Linux,$(HOST_OS)),yes)
    endif
else
    $(error Unknown TARGET '$(TARGET)' (expected host, android, or linux-arm64))
endif

# Shared by the generation frontends and the linked ColBERT encoder.
LLAMA_DIR ?= ../llama.cpp
LLAMA_LIB_DIR ?= $(LLAMA_DIR)/$(if $(filter host,$(TARGET)),build,build-$(TARGET))/bin
LLAMA_INC = -I"$(LLAMA_DIR)/include" -I"$(LLAMA_DIR)/ggml/include"
LLAMA_LIBS = -L"$(LLAMA_LIB_DIR)" -lllama -lggml -lggml-base
ifeq ($(TARGET),android)
    LLAMA_LIBS += -Wl,-rpath,'$$ORIGIN'
else
    LLAMA_LIBS += -Wl,-rpath,"$(abspath $(LLAMA_LIB_DIR))"
endif

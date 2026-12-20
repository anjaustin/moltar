# Default host build: one runtime, both Moltar frontends and the linked encoder.
CMAKE ?= cmake
JOBS ?= 4
LLAMA := research/llama.cpp
BUILD := $(LLAMA)/build
MODEL ?= data/LFM2-350M-Q4_0.gguf

.PHONY: all host chat server android check check-model
all: host

host:
	@test -f "$(LLAMA)/CMakeLists.txt" || { echo "Run git submodule update --init -- $(LLAMA)" >&2; exit 1; }
	"$(CMAKE)" -S "$(LLAMA)" -B "$(BUILD)" -DBUILD_SHARED_LIBS=ON
	"$(CMAKE)" --build "$(BUILD)" --parallel "$(JOBS)" --target llama
	$(MAKE) -C research/colbert native
	$(MAKE) -C research/memory agent server

chat: host
	research/memory/moltar-agent "$(MODEL)" --session data/chat.bin

server: host
	research/memory/moltar-server "$(MODEL)" --session data/server.bin

android:
	CMAKE="$(CMAKE)" JOBS="$(JOBS)" ./rebuild_llama_mt6855v.sh

# The model-free suite also works without a submodule checkout.
check:
	./research/check.sh

check-model: host
	./research/check-model.sh

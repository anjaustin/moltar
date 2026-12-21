# Default host build: one runtime, both Moltar frontends and the linked encoder.
CMAKE ?= cmake
JOBS ?= 4
LLAMA := research/llama.cpp
BUILD := $(LLAMA)/build
MODEL ?= data/LFM2-350M-Q4_0.gguf
MOLTAR_DATA_DIR ?= data
EXPERIMENT := research/colbert/experiment

.PHONY: all host chat server android evidence check check-model train-evidence train-lexical check-evidence redteam-evidence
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

evidence:
	$(MAKE) -C research/evidence all

# The model-free suite also works without a submodule checkout.
check:
	./research/check.sh

check-model: host
	./research/check-model.sh

# Optional research targets. Training writes a candidate, never the live weights.
train-lexical: evidence
	python3 -B "$(EXPERIMENT)/train_lexical.py" --out build/evidence/lexical_weights.h

train-evidence: host
	$(MAKE) -C research/colbert pairs
	python3 -B "$(EXPERIMENT)/train.py" --pairs research/colbert/build/evidence_pairs \
		--model "$(MOLTAR_DATA_DIR)/LFM2-ColBERT-350M-Q4_0.gguf" --out build/evidence

check-evidence: host
	mkdir -p build/evidence
	python3 -B "$(EXPERIMENT)/evaluate.py" --data "$(MOLTAR_DATA_DIR)" \
		--out build/evidence/answers.json
	python3 -B "$(EXPERIMENT)/evaluate.py" --transfer --data "$(MOLTAR_DATA_DIR)" \
		--out build/evidence/transfer.json

# Preserve previous runs and keep exploratory edits separate from the frozen set.
redteam-evidence: host
	mkdir -p build/evidence
	@set -e; run=$$(mktemp -d build/evidence/redteam.XXXXXXXX); \
		echo "Writing replies to $$run"; \
		for group in main followup pairs final measurements transfer window; do \
			flag=""; if [ "$$group" != main ]; then flag="--$$group"; fi; \
			python3 -B "$(EXPERIMENT)/redteam.py" --data "$(MOLTAR_DATA_DIR)" \
				$$flag --out "$$run/$$group.json"; \
		done

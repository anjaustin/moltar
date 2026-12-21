#!/usr/bin/env bash
# Shared by Android deployment and the opt-in host acceptance suite.
generation_sha256=8e3ebc1c608dc8683adf8c3b3e6a40e2f4eab22aa33b908bff2ac03a1c16d796
colbert_sha256=82e64c8fbd047a5ac7187be5f7d11bddc122c190a7bfcbd8bbfece42bc8fa5e7

verify_checkpoint() {
    local path=$1 expected=$2 actual
    if command -v sha256sum >/dev/null; then
        actual=$(sha256sum "$path") || return 1
    else
        actual=$(shasum -a 256 "$path") || return 1
    fi
    if [[ ${actual%% *} != "$expected" ]]; then
        echo "SHA-256 mismatch for $path: expected $expected, got ${actual%% *}" >&2
        return 1
    fi
}

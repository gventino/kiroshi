#!/usr/bin/env bash
# Store the TestPyPI and PyPI API tokens in the system keyring (libsecret: GNOME Keyring, KWallet), where
# `just release` looks them up. The tokens are typed without echo and never written to a file or the history.
set -euo pipefail

command -v secret-tool > /dev/null || { echo "secret-tool not found (install libsecret)"; exit 1; }

store() {
    local index=$1 token
    read -rsp "$index token (pypi-...): " token
    echo
    [[ $token == pypi-* ]] || { echo "not a PyPI token: it should start with pypi-"; exit 1; }
    printf '%s' "$token" | secret-tool store --label "kiroshi $index token" service kiroshi-optics index "$index"
    echo "$index token stored"
}

store testpypi
store pypi

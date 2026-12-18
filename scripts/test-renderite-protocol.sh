#!/usr/bin/env bash
# Compare the installed protocol and exercise the C# <-> Rust packing tests.
set -euo pipefail
if [[ $# -lt 1 || $# -gt 2 || (${2:-} != "" && ${2:-} != --update) ]]; then
    echo "Usage: bash $0 RESONITE_DIR [--update]" >&2
    exit 2
fi
RESONITE_DIR=$(cd -- "$1" && pwd -P)
export RESONITE_DIR
export RENDERITE_SHARED_DLL="$RESONITE_DIR/Renderite.Shared.dll"
if [[ ! -f "$RENDERITE_SHARED_DLL" ]]; then
    echo "Missing $RENDERITE_SHARED_DLL" >&2
    exit 1
fi
cd "$(dirname "$0")/.."
source_file=crates/renderide-shared/src/shared.rs
candidate=target/protocol-check.rs
mkdir -p target
dotnet run --project generators/SharedTypeGenerator --disable-build-servers -- \
    -i "$RENDERITE_SHARED_DLL" -o "$candidate"
rustfmt --edition 2024 "$candidate"
if ! cmp -s <(tr -d '\r' < "$source_file") <(tr -d '\r' < "$candidate"); then
    if [[ ${2:-} != --update ]]; then
        echo "Protocol differs. Review $candidate or rerun with --update." >&2
        exit 1
    fi
    cp "$candidate" "$source_file"
fi
# The C# tests look for the binary under this checkout's target/debug.
cargo build --locked --no-default-features --target-dir target -p renderide --bin roundtrip
dotnet test generators/SharedTypeGenerator.Tests/SharedTypeGenerator.Tests.csproj --disable-build-servers

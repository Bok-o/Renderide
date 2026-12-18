#!/usr/bin/env bash
# Build a relocatable desktop package without release signing or publishing.
set -euo pipefail
cd "$(dirname "$0")/.."
case "$(uname -s)" in
    Linux) os=linux ;;
    Darwin) os=macos ;;
    *) echo "Build on Linux or macOS." >&2; exit 1 ;;
esac
case "$(uname -m)" in
    arm64|aarch64) arch=aarch64 ;;
    x86_64) arch=x86_64 ;;
    *) echo "Unsupported CPU: $(uname -m)" >&2; exit 1 ;;
esac

target=${CARGO_TARGET_DIR:-target}
src="$target/release"
# Xcode provides both Mac architectures. Cargo nests explicit target builds
# under the target triple, even when it matches the host.
if [[ -n ${CARGO_BUILD_TARGET:-} ]]; then
    case "$os:$CARGO_BUILD_TARGET" in
        macos:aarch64-apple-darwin|linux:aarch64-unknown-linux-gnu) arch=aarch64 ;;
        macos:x86_64-apple-darwin|linux:x86_64-unknown-linux-gnu) arch=x86_64 ;;
        *) echo "Unsupported package target: $CARGO_BUILD_TARGET" >&2; exit 1 ;;
    esac
    src="$target/$CARGO_BUILD_TARGET/release"
fi
cargo build --release --locked --no-default-features --target-dir "$target" \
    -p renderide --bin renderide-renderer -p bootstrapper --bin renderide
name="renderide-$os-$arch"
mkdir -p "$target/packages"
stage=$(mktemp -d "$target/packages/stage.XXXXXXXX")
trap 'rm -rf -- "$stage"' EXIT
dest="$stage/$name"
mkdir "$dest"
install -m 755 "$src/renderide" "$src/renderide-renderer" "$dest/"
cp -R "$src/shaders" "$src/xr" "$dest/"
cp README.md LICENSE "$dest/"
if [[ $os == macos ]]; then
    cp "$src/libopenxr_loader.dylib" "$src/Renderide.MacOS.dll" "$src/libRenderideIPC.dylib" "$dest/"
fi
test -s "$dest/xr/actions.toml"
test -n "$(find "$dest/shaders" -name '*.wgsl' -print -quit)"
archive="$target/packages/$name.tar.gz"
tar -czf "$stage/$name.tar.gz" -C "$stage" "$name"
mv "$stage/$name.tar.gz" "$archive"
printf 'Created %s\n' "$archive"

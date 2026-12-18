#!/usr/bin/env bash
set -euo pipefail
out=$1
mkdir -p "$out"
out=$(cd "$out" && pwd -P)
cd "$(dirname "$0")"
clang -arch arm64 -arch x86_64 -dynamiclib -O2 -Wall -Werror semaphore.c \
    -o "$out/libRenderideIPC.dylib"
dotnet build Renderide.MacOS.csproj -c Release --nologo -p:NuGetAudit=false
cp bin/Release/net10.0/Renderide.MacOS.dll "$out/"

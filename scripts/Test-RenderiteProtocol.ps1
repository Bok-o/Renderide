param(
    [Parameter(Mandatory)][string]$ResoniteDir,
    [switch]$Update
)

$ErrorActionPreference = 'Stop'
$previousDir = $env:RESONITE_DIR
$install = (Resolve-Path -LiteralPath $ResoniteDir).Path
$dll = Join-Path $install 'Renderite.Shared.dll'
if (!(Test-Path -LiteralPath $dll -PathType Leaf)) { throw "Missing $dll" }

Push-Location (Join-Path $PSScriptRoot '..')
try {
    $env:RESONITE_DIR = $install
    $source = 'crates/renderide-shared/src/shared.rs'
    $candidate = 'target/protocol-check.rs'
    New-Item -ItemType Directory -Force -Path target | Out-Null
    dotnet run --project generators/SharedTypeGenerator --disable-build-servers -- -i $dll -o $candidate
    if ($LASTEXITCODE) { throw 'Protocol generation failed' }
    rustfmt --edition 2024 $candidate
    if ($LASTEXITCODE) { throw 'Formatting generated protocol failed' }
    $expected = Get-Content -Raw -Encoding UTF8 -LiteralPath $candidate
    $current = Get-Content -Raw -Encoding UTF8 -LiteralPath $source
    if ($expected.Replace("`r`n", "`n") -cne $current.Replace("`r`n", "`n")) {
        if (!$Update) { throw "Protocol differs. Review $candidate or rerun with -Update." }
        Copy-Item -LiteralPath $candidate -Destination $source
    }
    cargo build --locked --no-default-features -p renderide --bin roundtrip
    if ($LASTEXITCODE) { throw 'Rust roundtrip build failed' }
    dotnet test generators/SharedTypeGenerator.Tests/SharedTypeGenerator.Tests.csproj --disable-build-servers
    if ($LASTEXITCODE) { throw 'Protocol tests failed' }
}
finally {
    $env:RESONITE_DIR = $previousDir
    Pop-Location
}

"""Exercise the packaged launcher with a stand-in dotnet host and a relative depot."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile


def main(launcher):
    with tempfile.TemporaryDirectory() as directory:
        work = Path(directory).resolve()
        depot = work / "Steam Library" / "Resonite"
        dotnet = depot / "dotnet-runtime" / "dotnet"
        dotnet.parent.mkdir(parents=True)
        host = depot / "Renderite.Host.dll"
        host.touch()
        config = depot / "Renderite.Host.runtimeconfig.json"
        core = {"name": "Microsoft.NETCore.App", "version": "11.0.0"}
        desktop = {"name": "Microsoft.WindowsDesktop.App", "version": "11.0.0"}
        original = json.dumps({"runtimeOptions": {"frameworks": [core, desktop]}})
        config.write_text(original)
        config.chmod(0o444)
        dotnet.write_text("""#!/bin/sh
set -eu
printf '%s\\n' "$@" > args.txt
cp "$3" observed.json
""")
        dotnet.chmod(0o755)
        subprocess.run(
            [launcher, "--resonite-dir", depot.relative_to(work), "-Screen"],
            cwd=work, timeout=30, check=True,
            env=dict(os.environ, CI="true", RENDERIDE_LOGS_ROOT=str(work / "logs"),
                     RENDERIDE_INTERPROCESS_DIR=str(work)),
        )
        args = (depot / "args.txt").read_text().splitlines()
        assert args[:2] == ["exec", "--runtimeconfig"], args
        assert args[3:6] == [str(host), "-Screen", "-shmprefix"], args
        assert args[6] and not Path(args[2]).exists()
        assert config.read_text() == original
        assert json.loads((depot / "observed.json").read_text()) == {
            "runtimeOptions": {"frameworks": [core]}
        }


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve(strict=True))

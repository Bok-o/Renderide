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
        original = json.dumps(
            {"runtimeOptions": {"tfm": "net11.0", "frameworks": [core, desktop]}}
        )
        config.write_text(original)
        config.chmod(0o444)
        (depot / "dotnet-install.sh").touch()

        def launch(script, status):
            dotnet.write_text(f"#!/bin/sh\nset -eu\n{script}\n")
            dotnet.chmod(0o755)
            result = subprocess.run(
                [launcher, "--resonite-dir", depot.relative_to(work), "-Screen"],
                cwd=work, timeout=30, stderr=subprocess.PIPE, text=True,
                env=dict(os.environ, CI="true", RENDERIDE_LOGS_ROOT=str(work / "logs"),
                         RENDERIDE_INTERPROCESS_DIR=str(work)),
            )
            assert result.returncode == status, result
            return result.stderr

        launch("""printf '%s\\n' "$@" > args.txt\ncp "$3" observed.json""", 0)
        args = (depot / "args.txt").read_text().splitlines()
        assert args[:2] == ["exec", "--runtimeconfig"], args
        if sys.platform == "linux":
            # Each session has its own renderer name, gone again when the session ends.
            option, renderer = args[5:7]
            del args[5:7]
            assert option == "-RendererPath", args
            assert Path(renderer).name.startswith("renderide_"), renderer
            assert not Path(renderer).parent.exists(), renderer
        assert args[3:6] == [str(host), "-Screen", "-shmprefix"], args
        assert args[6] and not Path(args[2]).exists()
        assert config.read_text() == original
        assert json.loads((depot / "observed.json").read_text()) == {
            "runtimeOptions": {"tfm": "net11.0", "frameworks": [core]}
        }

        # What dotnet does without a fitting runtime. The player has to hear about it.
        message = launch("exit 150", 1)
        if sys.platform == "linux":
            assert "dotnet-install.sh --channel 11.0" in message, message
            leftovers = [p.name for p in Path("/dev/shm").rglob("*") if args[6] in p.name]
            assert not leftovers, leftovers


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve(strict=True))

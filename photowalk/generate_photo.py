"""Run one local FLUX.2 reference edit. The capture directory is self-contained."""

import argparse
import json
from pathlib import Path
import shutil
import subprocess
import time


DEFAULT_PROMPT = (
    "Restore the first reference as a natural documentary photograph of the same room "
    "at exactly the same camera position, crop and perspective. Keep the objects, doorway, "
    "furniture, boundaries and colors aligned with the first image. The second, grayscale "
    "reference encodes depth of the same view, with nearer surfaces brighter. "
    "Use it as geometry guidance only. Remove point sampling speckles and fill gaps "
    "by continuing the immediately surrounding surfaces. Retain the original composition."
)


def run(folder, config_path, seed):
    started = time.monotonic()
    metadata = dict(
        run_id=folder.parent.name + "/" + folder.name,
        actor="local_photo_worker",
        model="black-forest-labs/FLUX.2-klein-4B",
        service="local stable-diffusion.cpp",
        status="failed",
        model_calls=0,
        reference_images=0,
        api_cost=0,
        compute_cost=None,
        currency="USD",
        cost_basis="Local weights with no billed image API. Electricity and hardware rates are unknown.",
    )
    try:
        config = json.loads(config_path.read_text(encoding="utf-8"))
        shot = json.loads((folder / "capture.json").read_text(encoding="utf-8"))

        def resolve(name):
            raw = config[name]
            command = shutil.which(raw) if name == "runtime" else None
            path = Path(command) if command else config_path.parent / Path(raw).expanduser()
            if not path.is_file():
                raise FileNotFoundError(f"{name}: {path}")
            return path.resolve()

        metadata.update(
            width=shot["width"], height=shot["height"], seed=seed, steps=int(config.get("steps", 4)),
            inputs=["point-preview.png", "depth-preview.png"],
        )
        output = folder / "photo.pending.png"
        command = [
            str(resolve("runtime")), "--diffusion-model", str(resolve("diffusion_model")),
            "--llm", str(resolve("text_encoder")), "--vae", str(resolve("vae")),
            "-r", str(folder / "point-preview.png"), "-r", str(folder / "depth-preview.png"),
            "-p", config.get("prompt", DEFAULT_PROMPT), "--cfg-scale", "1.0",
            "--sampling-method", "euler", "--steps", str(metadata["steps"]),
            "-W", str(metadata["width"]), "-H", str(metadata["height"]),
            "--seed", str(seed), "-o", str(output),
            *map(str, config.get("runtime_args", [])),
        ]
        metadata["command"] = command
        with (folder / "model.log").open("w", encoding="utf-8") as log:
            with subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT) as process:
                metadata.update(model_calls=1, reference_images=2)
                metadata["exit_code"] = process.wait()
        if metadata["exit_code"] != 0:
            raise RuntimeError(f"Image model exited {metadata['exit_code']}. See model.log.")
        with output.open("rb") as file:
            if file.read(8) != b"\x89PNG\r\n\x1a\n":
                raise ValueError("Image model did not write a PNG.")
        output.replace(folder / "photo.png")
        metadata.update(status="completed", output="photo.png")
    except (OSError, KeyError, ValueError, RuntimeError, TypeError) as error:
        metadata["error"] = str(error)
        print(error, flush=True)
    finally:
        metadata["wall_seconds"] = round(time.monotonic() - started, 3)
        receipt = folder / "photo_run.json"
        temporary = receipt.with_suffix(".tmp")
        temporary.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
        temporary.replace(receipt)
    return 0 if metadata["status"] == "completed" else 1


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("capture", type=Path)
    cli.add_argument("--config", type=Path, required=True)
    cli.add_argument("--seed", type=int, default=42)
    args = cli.parse_args()
    raise SystemExit(run(args.capture.resolve(), args.config.resolve(), args.seed))

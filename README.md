# Point Cloud Photo Walk

Walk through a colored point cloud in Blender and press **K** to capture a view. Photo Walk records the camera path and can turn each marked view into a photo with a local image model. The marker keeps the original point rendering and the generated photo together.

<p>
  <img src="examples/doorway-capture/point-preview.png" width="48%" alt="Original point-cloud rendering from the doorway marker">
  <img src="examples/doorway-photo.png" width="48%" alt="FLUX.2 photo generated from the same doorway marker">
</p>

Left, the point-cloud view. Right, the generated photo from the same marker. [Watch the marker preview demo](examples/marker-photo-demo.mp4).

## Install and try

1. In Blender 5.3, open **Preferences → Get Extensions → Install from Disk** and install the [add-on ZIP](dist/pointcloud_photowalk-0.1.0.zip).
2. Open [Reading Rooms with a photo](examples/reading_rooms_with_photo.blend). The photo is packed in the file, so this preview works without model downloads.
3. In the 3D View sidebar (**N**), open **Photo Walk** and select **View 001**. Use **Point Preview** or **Open Photo** to compare the two images. **Show in Marker** displays the photo in its camera frame, and **Export Photo** saves the PNG.

## Record a walk

1. Open [Reading Rooms](examples/reading_rooms.blend) for a fresh walk, or use **Import Colored PLY**. Use a PLY with loose RGB vertices in an upright world coordinate system.
2. Use **Start Walk** and Blender's WASD and mouse controls. The split-view button opens a fixed overview with a live green frustum, orange markers, and a cyan trail.
3. Press **K** to capture a view and **Enter** to leave Blender's navigation. **Finish and Save Walk** writes JSONL, marker JSON, and NPZ. **Replay Saved Walk** uses the original sample timestamps. Save the .blend to keep the photos packed with their markers.

A saved project writes sessions beside the .blend by default. In an unsaved project, choose **Session Folder** or use the default `~/PhotoWalk/photowalk_sessions`.

## Reproduce the doorway photo

The example uses [FLUX.2 Klein 4B](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B) with stable-diffusion.cpp. The tested setup used Blender 5.3, Ubuntu 24.04 x86-64, and the Intel Arc integrated GPU in a Core Ultra 7 258V. The worker took **81 seconds** to generate one 768 × 512 image with the weights already downloaded. It used Vulkan, two reference images, Euler sampling, four steps, and seed 42. Timing and output can vary across devices.

From the project directory, prepare the local folders and copy the exact capture used above.

```sh
mkdir -p .local/runtime .local/models .local/doorway-repro
cp examples/photo-model.example.json .local/photo-model.json
cp examples/doorway-capture/* .local/doorway-repro/
```

Extract the tested [Ubuntu 24.04 Vulkan build of stable-diffusion.cpp, commit `a77d362`](https://github.com/leejet/stable-diffusion.cpp/releases/download/master-987-a77d362/sd-master-a77d362-bin-Linux-Ubuntu-24.04-x86_64-vulkan.zip) into `.local/runtime/` so `sd-cli` sits alongside its bundled libraries. Download these three files into `.local/models/` under their original names (about 4.1 GiB total).

- Diffusion model [`flux-2-klein-4b-Q4_0.gguf`](https://huggingface.co/leejet/FLUX.2-klein-4B-GGUF/resolve/3b1f5a9dc3abb32238b053aeb3d823c30afdacbd/flux-2-klein-4b-Q4_0.gguf)
- Text encoder [`Qwen3-4B-Q2_K.gguf`](https://huggingface.co/unsloth/Qwen3-4B-GGUF/blob/22c9fc8a8c7700b76a1789366280a6a5a1ad1120/Qwen3-4B-Q2_K.gguf)
- VAE [`full_encoder_small_decoder.safetensors`](https://huggingface.co/black-forest-labs/FLUX.2-small-decoder/blob/a3efc24f613ef42d9428af62fdbd6f5fd8856c4a/full_encoder_small_decoder.safetensors)

```sh
.local/runtime/sd-cli --list-devices
python3 photowalk/generate_photo.py .local/doorway-repro --config .local/photo-model.json --seed 42
```

The example config selects `vulkan0`. If your GPU has a different identifier, update `runtime_args` to match `--list-devices`. The worker writes `photo.png`, `model.log`, and `photo_run.json` under `.local/doorway-repro/`.

To generate photos from your own markers, pick the same JSON under **Photo Model Config**. Press **K** to queue a new capture or select an existing marker and use **Generate Photo**. Blender needs `python3` or `python` on its PATH to start the worker. An optional `prompt` key replaces the default restoration prompt. The generated photo can change colors, materials, and details, so the marker also keeps the original point projection.

## Example and license

**Reading Rooms** is an original procedural two-room scene with a doorway, furniture, and point colors. The example geometry and point-cloud assets are dedicated under [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/). The add-on is GPL-3.0-or-later. The model, its runtime, and their checkpoints keep their own licenses and are installed separately.

Build the Blender ZIP from the project directory.

```sh
blender --command extension build --source-dir photowalk --output-dir dist
```

# Windex

Windex is a desktop photo restoration tool for Linux that uses AI models. It opens JPEG, JPEG XL and HEIC (as well as AVIF, PNG, WebP and TIFF) and saves results as JPEG XL, lossless or lossy with an adjustable quality. It is a Qt (PySide6) application and fits in naturally with KDE Plasma.

## Features

| Feature | Model |
|---|---|
| Denoising | SCUNet (realistic noise, phones, high ISO), Restormer (sensor noise), FBCNN (JPEG artifacts) |
| Motion blur removal | Restormer (motion deblurring) |
| Automatic colorization | DDColor |
| Instruction-driven colorization, e.g. *"The blouse of the woman on the left is gold."* | Qwen Image 2.1 / Qwen Image 2.1 Turbo via [stable-diffusion.cpp](https://github.com/leejet/stable-diffusion.cpp) |
| Removing scratches, spots and small objects (paint over them with a brush) | LaMa |

Every operation has a strength slider, undo/redo and a hold-to-compare view of the original. EXIF and ICC profiles are kept when saving. Colorization only takes color from the AI result: brightness and detail always come from the original photo.

## Requirements

- Arch Linux (or an Arch-based distribution), `x86_64` or `aarch64`
- Everything except instruction-driven colorization runs on the CPU. An AMD GPU can be used through ROCm (see below).
- Instruction-driven colorization needs at least 32 GB of RAM and a GPU with Vulkan. The option is disabled in the UI otherwise.

## Installation

```sh
git clone https://github.com/Linuksiarz/windex.git
cd windex
makepkg -si
```

The package installs the application into an isolated Python environment in `/opt/windex`. Nothing is added to the system's Python packages, and `sudo pacman -Rns windex` removes everything.

The build adapts to your hardware automatically. On `x86_64` with an AMD GPU, it installs the Vulkan driver (`vulkan-radeon`) and a ROCm build of PyTorch, which is experimental and adds about 4 GB. The ROCm build also runs on the CPU, so if your GPU isn't supported, choose `cpu` in the app's settings. To always use the smaller CPU-only build instead, run:

```sh
WINDEX_TORCH=cpu makepkg -si
```

Rebuild the package with `makepkg -sfi` after Arch upgrades Python to a new minor version (for example 3.14 → 3.15).

## Usage

Run **Windex** from the application menu, or run `windex [photo]`. You can also use "Open with" in your file manager.

AI models are downloaded the first time each feature is used and stored in `~/.local/share/windex/models`:

- about 1.6 GB for the standard models,
- about 17 GB for Qwen Image 2.1 Turbo, and about 24 GB when the full Qwen Image 2.1 is also used.

This directory is not removed when the package is uninstalled, so delete it by hand if you no longer need it.

Rough speed on a CPU: SCUNet denoising takes about 30 s per megapixel, while Restormer is several times slower.

## License

Windex is licensed under the [GNU General Public License v2.0 or later](LICENSE).

The AI model weights are not part of this repository and have their own licenses. Some of them (Restormer, DDColor) allow non-commercial use only. Check the respective projects before any commercial use.

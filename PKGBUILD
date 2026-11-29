# Maintainer: Oskar Duwe <oskar@eduwe.pl>
#
# Windex – AI denoising, motion deblurring, colorization and repair of
# photos (JPEG / JPEG XL / HEIC -> JPEG XL).
#
# Qt (PySide6), numpy, Pillow and pillow-heif come from the Arch repos (native
# look in KDE Plasma). Only what's missing from the repos – PyTorch, spandrel,
# pillow-jxl-plugin – goes into an isolated venv in /opt/windex, tracked
# by pacman. Nothing lands in the system site-packages.
#
# AI models (~1.6 GB) are downloaded on first use of a given function into
# ~/.local/share/windex/models – remove that by hand after uninstalling.
#
# On x86_64 with an AMD GPU the build picks ROCm PyTorch (~+4 GB; it also runs
# on the CPU) and pulls in vulkan-radeon. Override with WINDEX_TORCH=cpu (or
# another index name from download.pytorch.org/whl, e.g. rocm7.2).
#
# Instruction-driven colorization (Qwen Image 2.1) runs through stable-diffusion.cpp
# built with Vulkan (/opt/windex/bin/sd-cli). The program enables it only
# with ≥32 GB RAM and a Vulkan GPU. Its models (~17–24 GB) are downloaded on
# first use.
#
# The venv is tied to the system Python's minor version (now 3.14). After Arch
# moves to a new Python, rebuild: makepkg -sfi

pkgname=windex
pkgver=0.2.0
pkgrel=1
_sdcommit=3d0df004429e5fe2f3bd0005873721ece7c0a3ea
pkgdesc="AI denoising, motion deblurring, colorization and repair of photos (JPEG/JXL/HEIC)"
arch=('x86_64' 'aarch64')
license=('GPL-2.0-or-later')
depends=('python' 'pyside6' 'python-numpy' 'python-pillow' 'python-pillow-heif'
         'vulkan-icd-loader')
makedepends=('python-pip' 'git' 'cmake' 'vulkan-headers' 'spirv-headers' 'shaderc')
_has_amd_gpu() { grep -qsx 0x1002 /sys/class/drm/card*/device/vendor; }
_has_amd_gpu && depends+=('vulkan-radeon')
options=('!strip' '!debug' '!lto')
source=('windex.py'
        "sdcpp::git+https://github.com/leejet/stable-diffusion.cpp.git#commit=${_sdcommit}"
        'ggml::git+https://github.com/leejet/ggml.git')
sha256sums=('SKIP' 'SKIP' 'SKIP')

if [[ -n $WINDEX_TORCH ]]; then
  _torch=$WINDEX_TORCH
elif [[ $CARCH == x86_64 ]] && _has_amd_gpu; then
  _torch=rocm7.2
else
  _torch=cpu
fi
_prefix=/opt/windex
_pydeps=(
  'torch' 'torchvision'
  'spandrel==0.4.2'
  'spandrel_extra_arches==0.2.0'
  'pillow-jxl-plugin==1.3.8'
)

prepare() {
  cd sdcpp
  git submodule init ggml
  git config submodule.ggml.url "$srcdir/ggml"
  git -c protocol.file.allow=always submodule update ggml
}

build() {
  cmake -S sdcpp -B sd-build -DCMAKE_BUILD_TYPE=Release \
    -DSD_VULKAN=ON -DSD_WEBP=OFF -DSD_WEBM=OFF -DGGML_CCACHE=OFF
  # ~2 GB RAM per compile job (ggml-vulkan files are memory hungry)
  local jobs=$(( $(awk '/MemTotal/{print int($2/2097152)}' /proc/meminfo) ))
  (( jobs < 1 )) && jobs=1; (( jobs > $(nproc) )) && jobs=$(nproc)
  cmake --build sd-build --target sd-cli -j"$jobs"
}

package() {
  export PIP_CACHE_DIR="$srcdir/pip-cache" PIP_DISABLE_PIP_VERSION_CHECK=1
  local venv="$pkgdir$_prefix"

  # --system-site-packages: PySide6/numpy/Pillow from the Arch repos
  python -m venv --without-pip --system-site-packages "$venv"
  python -m pip --python "$venv/bin/python" install --no-compile \
    --index-url "https://download.pytorch.org/whl/${_torch}" \
    --extra-index-url https://pypi.org/simple \
    "${_pydeps[@]}"

  install -Dm644 "$srcdir/windex.py" "$venv/app/windex.py"
  install -Dm755 "$srcdir/sd-build/bin/sd-cli" "$venv/bin/sd-cli"
  install -Dm644 "$srcdir/sdcpp/LICENSE" "$pkgdir/usr/share/licenses/$pkgname/stable-diffusion.cpp.LICENSE"

  # clean up references to $pkgdir
  rm -f "$venv"/bin/activate* "$venv"/bin/Activate.ps1
  sed -i "s|$pkgdir||g" "$venv/pyvenv.cfg"
  grep -rlI --null "$pkgdir" "$venv/bin" | xargs -0r sed -i "s|$pkgdir||g"
  find "$venv" -name direct_url.json -delete
  find "$venv/bin" -maxdepth 1 -name '*thon' ! -name python -type l -delete  # "𝜋thon"
  python -m compileall -q -j0 -s "$pkgdir" -p / "$venv/lib" "$venv/app" >/dev/null 2>&1 || true
  grep -rl --null --include='*.pyc' "$pkgdir" "$venv" | xargs -0r rm -f

  install -Dm755 /dev/stdin "$pkgdir/usr/bin/windex" <<EOF
#!/bin/sh
if ! $_prefix/bin/python -c 'import torch' 2>/dev/null; then
  echo "windex: the venv no longer works (system Python upgrade?)." >&2
  echo "Rebuild the package: makepkg -sfi in the PKGBUILD directory." >&2
  exit 1
fi
exec $_prefix/bin/python $_prefix/app/windex.py "\$@"
EOF

  install -Dm644 /dev/stdin "$pkgdir/usr/share/applications/dev.duwe.windex.desktop" <<EOF
[Desktop Entry]
Type=Application
Name=Windex
GenericName=Photo restoration (AI)
Comment=AI denoising, motion deblurring, colorization and repair of photos
Exec=windex %f
Icon=image-x-generic
Terminal=false
Categories=Graphics;Photography;Qt;
MimeType=image/jpeg;image/jxl;image/heic;image/heif;image/avif;image/png;image/webp;image/tiff;
EOF
}

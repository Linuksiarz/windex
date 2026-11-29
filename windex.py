#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-or-later
# Copyright (C) 2026 Oskar Duwe <oskar@eduwe.pl>
"""Windex – AI denoising, motion deblurring, colorization and retouching of photos."""
import os, sys, re, glob, random, subprocess, tempfile, urllib.request, warnings
from pathlib import Path

warnings.filterwarnings("ignore")
import numpy as np
from PIL import Image, ImageOps
import pillow_heif
pillow_heif.register_heif_opener()
try:
    import pillow_jxl  # noqa: F401  (registers JPEG XL in Pillow)
except ImportError:
    pass
import torch
import spandrel, spandrel_extra_arches
spandrel_extra_arches.install()

from PySide6.QtCore import Qt, QThread, Signal, QRectF
from PySide6.QtGui import QImage, QPixmap, QPainter, QPen, QColor, QAction, QKeySequence, QIcon
from PySide6.QtWidgets import (QCheckBox, 
    QApplication, QMainWindow, QGraphicsView, QGraphicsScene, QGraphicsPixmapItem, QWidget,
    QVBoxLayout, QHBoxLayout, QFormLayout, QGroupBox, QComboBox, QSlider, QPushButton, QLabel,
    QFileDialog, QMessageBox, QProgressBar, QDockWidget, QSpinBox, QToolBar, QScrollArea, QPlainTextEdit)

APP = "windex"
APP_ID = "dev.duwe.windex"  # reverse-DNS: .desktop file name, Wayland app_id
MODEL_DIR = Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local/share")) / APP / "models"
GH = "https://github.com"
MODELS = {  # key: (file name, URL, description)
    "scunet": ("scunet_color_real_psnr.pth", f"{GH}/cszn/KAIR/releases/download/v1.0/scunet_color_real_psnr.pth", "SCUNet – realistic noise (phones, high ISO)"),
    "restormer_dn": ("real_denoising.pth", f"{GH}/swz30/Restormer/releases/download/v1.0/real_denoising.pth", "Restormer – sensor noise (SIDD)"),
    "fbcnn": ("fbcnn_color.pth", f"{GH}/jiaxi-jiang/FBCNN/releases/download/v1.0/fbcnn_color.pth", "FBCNN – JPEG compression artifacts"),
    "deblur": ("motion_deblurring.pth", f"{GH}/swz30/Restormer/releases/download/v1.0/motion_deblurring.pth", "Restormer – motion blur"),
    "ddcolor": ("ddcolor_modelscope.pth", "https://huggingface.co/piddnad/ddcolor_modelscope/resolve/main/pytorch_model.bin", "DDColor"),
    "lama": ("big-lama.pt", f"{GH}/Sanster/models/releases/download/add_big_lama/big-lama.pt", "LaMa"),
}
# Qwen Image 2.1 (instruction-driven editing) via stable-diffusion.cpp (Vulkan)
HF_QI = "https://huggingface.co/Comfy-Org/Qwen-Image-2.1/resolve/main"
QWEN_FILES = {
    "turbo": ("qwen_image_2.1_turbo_int8_convrot.safetensors", f"{HF_QI}/diffusion_models/qwen_image_2.1_turbo_int8_convrot.safetensors"),
    "full": ("qwen_image_2.1_int8_convrot.safetensors", f"{HF_QI}/diffusion_models/qwen_image_2.1_int8_convrot.safetensors"),
    "vae": ("qwen_image_2.1_vae_bf16.safetensors", f"{HF_QI}/vae/qwen_image_2.1_vae_bf16.safetensors"),
    "llm": ("qwen3vl_8b_int8_convrot.safetensors", f"{HF_QI}/text_encoders/qwen3vl_8b_int8_convrot.safetensors"),
}
QWEN_ARGS = {
    "turbo": ["--sigmas", "qwen-image-2.1-turbo", "--steps", "8", "--cfg-scale", "1.0", "--sampling-method", "euler"],
    "full": ["--steps", "30", "--cfg-scale", "6.0", "--sampling-method", "euler"],
}
SD_CLI = os.environ.get("WINDEX_SDCLI", str(Path(sys.prefix) / "bin/sd-cli"))
MIN_RAM_GB = 32


def qwen_available():
    """(bool, reason) – the instruction-driven method needs plenty of RAM and a Vulkan GPU."""
    if os.environ.get("WINDEX_FORCE_QWEN"):
        return True, ""
    ram = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30
    if ram < MIN_RAM_GB:
        return False, f"needs ≥{MIN_RAM_GB} GB RAM (this machine has {ram:.0f} GB)"
    if not os.access(SD_CLI, os.X_OK):
        return False, f"missing {SD_CLI}"
    icds = glob.glob("/usr/share/vulkan/icd.d/*.json") + glob.glob("/etc/vulkan/icd.d/*.json")
    if not icds or not glob.glob("/dev/dri/renderD*"):
        return False, "no Vulkan GPU (for AMD install the vulkan-radeon package)"
    return True, ""


def download(fname, url, progress):
    path = MODEL_DIR / fname
    if not path.exists():
        MODEL_DIR.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".part")
        def hook(n, bs, total):
            if total > 0:
                progress(min(100, n * bs * 100 // total), f"Downloading {fname} ({total / 1e9:.1f} GB)…")
        urllib.request.urlretrieve(url, tmp, hook)
        tmp.rename(path)
    return path


OPEN_FILTER = "Images (*.jpg *.jpeg *.jxl *.heic *.heif *.avif *.png *.webp *.tif *.tiff);;All files (*)"
SAVE_FILTER = "JPEG XL (*.jxl)"


# ---------------------------------------------------------------- inference

def devices():
    out = ["cpu"]
    if torch.cuda.is_available():  # ROCm (AMD) is also exposed as "cuda" in PyTorch
        out.insert(0, "cuda")
    return out


class Cancelled(Exception):
    pass


class Engine:
    def __init__(self):
        self.cache = {}
        torch.set_num_threads(os.cpu_count() or 4)

    def model(self, key, device, progress):
        if (key, device) in self.cache:
            return self.cache[key, device]
        self.cache.clear()  # keep only one model in memory at a time
        fname, url, _ = MODELS[key]
        path = download(fname, url, progress)
        progress(0, "Loading model…")
        m = spandrel.ModelLoader().load_from_file(str(path)).to(device).eval()
        self.cache[key, device] = m
        return m

    @staticmethod
    def tiled(fn, x, tile, overlap, mult, progress, cancel):
        """x: (1,C,H,W). Tiled processing with smooth blending of the overlaps."""
        _, c, h, w = x.shape
        if max(h, w) <= tile:
            tile = max(h, w)
        step = tile - overlap
        ys = list(range(0, max(h - tile, 0) + 1, step)) or [0]
        xs = list(range(0, max(w - tile, 0) + 1, step)) or [0]
        if ys[-1] + tile < h: ys.append(h - tile)
        if xs[-1] + tile < w: xs.append(w - tile)
        out = torch.zeros((1, 3, h, w)); wsum = torch.zeros((1, 1, h, w))
        total, done = len(ys) * len(xs), 0
        for y0 in ys:
            for x0 in xs:
                if cancel(): raise Cancelled
                y1, x1 = min(y0 + tile, h), min(x0 + tile, w)
                patch = x[:, :, y0:y1, x0:x1]
                ph, pw = patch.shape[2:]
                py, px = (-ph) % mult, (-pw) % mult
                if py or px:
                    patch = torch.nn.functional.pad(patch, (0, px, 0, py), mode="reflect")
                res = fn(patch)[:, :, :ph, :pw].float().cpu()
                wy = Engine._ramp(ph, overlap, y0 > 0, y1 < h)
                wx = Engine._ramp(pw, overlap, x0 > 0, x1 < w)
                wgt = (wy[:, None] * wx[None, :])[None, None]
                out[:, :, y0:y1, x0:x1] += res * wgt
                wsum[:, :, y0:y1, x0:x1] += wgt
                done += 1
                progress(done * 100 // total, f"Processing tile {done}/{total}…")
        return out / wsum.clamp_min(1e-6)

    @staticmethod
    def _ramp(n, ov, start, end):
        r = torch.ones(n)
        k = min(ov, n // 2)
        if k > 0:
            ramp = torch.linspace(0.02, 1, k)
            if start: r[:k] = ramp
            if end: r[-k:] = ramp.flip(0)
        return r

    def run(self, op, img, mask, opts, progress, cancel):
        dev = opts["device"]
        x = torch.from_numpy(img).permute(2, 0, 1)[None].float() / 255.0
        with torch.inference_mode():
            if op in ("denoise", "deblur"):
                key = opts["model"] if op == "denoise" else "deblur"
                m = self.model(key, dev, progress)
                half = dev == "cuda" and m.supports_half
                if half: m.model.half()
                fn = lambda p: m(p.to(dev, torch.half if half else torch.float32))
                mult = max(m.size_requirements.multiple_of, 8)
                y = self.tiled(fn, x, opts["tile"], 32, mult, progress, cancel)
                s = opts["strength"]
                y = x * (1 - s) + y * s
            elif op == "colorize":
                m = self.model("ddcolor", dev, progress)
                progress(50, "Colorizing…")
                gray = (0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3])
                y = m(gray.to(dev)).float().cpu()
                s = opts["strength"]
                y = gray.expand_as(y) * (1 - s) + y * s
            elif op == "colorize_qwen":
                return self.colorize_qwen(img, opts, progress, cancel)
            elif op == "inpaint":
                y = self.inpaint(x, mask, dev, progress)
            else:
                raise ValueError(op)
        y = (y.clamp(0, 1)[0].permute(1, 2, 0).numpy() * 255 + 0.5).astype(np.uint8)
        return np.ascontiguousarray(y)

    def colorize_qwen(self, img, opts, progress, cancel):
        """Qwen Image 2.1 (stable-diffusion.cpp/Vulkan) colorizes a ~1 Mpx copy from the instruction;
        only the chroma comes from the result – brightness and detail stay from the original."""
        self.cache.clear()  # free RAM from the PyTorch models
        variant = opts["qwen_variant"]
        files = {k: download(*QWEN_FILES[k], progress) for k in (variant, "vae", "llm")}
        orig = Image.fromarray(img)
        w, h = orig.size
        sc = (1024 * 1024 / (w * h)) ** 0.5
        tw, th = max(256, round(w * sc / 32) * 32), max(256, round(h * sc / 32) * 32)
        hints = opts["prompt"].strip()
        prompt = ("Colorize this black and white photo with natural, realistic, historically plausible colors. "
                  + (hints + " " if hints else "")
                  + "Keep the composition, people, faces, details and lighting exactly the same; only add color.")
        with tempfile.TemporaryDirectory(prefix="windex-") as td:
            src, dst = Path(td) / "in.png", Path(td) / "out.png"
            orig.convert("L").convert("RGB").resize((tw, th), Image.LANCZOS).save(src)
            cmd = [SD_CLI, "--diffusion-model", str(files[variant]), "--vae", str(files["vae"]),
                   "--llm", str(files["llm"]), "-r", str(src), "-p", prompt,
                   "-W", str(tw), "-H", str(th), "--offload-to-cpu", "--vae-tiling",
                   "--seed", str(random.randint(0, 2**31 - 1)), "-o", str(dst), *QWEN_ARGS[variant]]
            progress(0, "Loading Qwen Image 2.1 (this can take a minute)…")
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            tail, buf = [], b""
            while True:
                if cancel():
                    proc.terminate(); proc.wait(); raise Cancelled
                ch = proc.stdout.read1(4096) if hasattr(proc.stdout, "read1") else proc.stdout.read(4096)
                if not ch:
                    break
                buf += ch
                *parts, buf = re.split(rb"[\r\n]", buf)
                for line in parts:
                    t = line.decode("utf-8", "replace").strip()
                    if not t: continue
                    tail = (tail + [t])[-15:]
                    m = re.search(r"\|\s*(\d+)/(\d+)", t)
                    if m and int(m.group(2)) > 0:
                        a, b = int(m.group(1)), int(m.group(2))
                        progress(a * 100 // b, f"Qwen Image: step {a}/{b}…")
            if proc.wait() != 0 or not dst.exists():
                raise RuntimeError("stable-diffusion.cpp failed:\n" + "\n".join(tail))
            ai = Image.open(dst).convert("RGB").resize((w, h), Image.BICUBIC)
        # luminance from the original, chroma (Cb/Cr) from the AI, with saturation adjustment
        y = orig.convert("L")
        _, cb, cr = ai.convert("YCbCr").split()
        s = opts["strength"]
        cb = np.asarray(cb, np.float32); cr = np.asarray(cr, np.float32)
        cb = Image.fromarray(np.clip(128 + (cb - 128) * s, 0, 255).astype(np.uint8))
        cr = Image.fromarray(np.clip(128 + (cr - 128) * s, 0, 255).astype(np.uint8))
        out = Image.merge("YCbCr", (y, cb, cr)).convert("RGB")
        return np.ascontiguousarray(np.asarray(out))

    def inpaint(self, x, mask, dev, progress):
        """LaMa on a crop around the mask (downscaled if needed), pasted back with a soft edge."""
        m = self.model("lama", dev, progress)
        ys, xs = np.nonzero(mask)
        if len(ys) == 0:
            return x
        h, w = mask.shape
        bh, bw = ys.max() - ys.min() + 1, xs.max() - xs.min() + 1
        pad = int(max(bh, bw) * 0.6) + 32
        y0, y1 = max(0, ys.min() - pad), min(h, ys.max() + pad + 1)
        x0, x1 = max(0, xs.min() - pad), min(w, xs.max() + pad + 1)
        crop = x[:, :, y0:y1, x0:x1]
        mk = torch.from_numpy(mask[y0:y1, x0:x1].astype(np.float32))[None, None]
        ch, cw = crop.shape[2:]
        scale = min(1.0, 1024 / max(ch, cw))
        sh, sw = max(16, round(ch * scale / 8) * 8), max(16, round(cw * scale / 8) * 8)
        F = torch.nn.functional
        ci = F.interpolate(crop, (sh, sw), mode="bicubic", align_corners=False).clamp(0, 1)
        cm = (F.interpolate(mk, (sh, sw), mode="bilinear") > 0.01).float()
        progress(50, "Filling in the area…")
        res = m(ci.to(dev), cm.to(dev)).float().cpu()
        res = F.interpolate(res, (ch, cw), mode="bicubic", align_corners=False).clamp(0, 1)
        # soft mask edge
        soft = F.max_pool2d(mk, 5, 1, 2)
        soft = F.avg_pool2d(soft, 9, 1, 4)
        out = x.clone()
        out[:, :, y0:y1, x0:x1] = crop * (1 - soft) + res * soft
        return out


class Worker(QThread):
    progress = Signal(int, str)
    done = Signal(object)
    failed = Signal(str)

    def __init__(self, engine, op, img, mask, opts):
        super().__init__()
        self.args = (op, img, mask, opts)
        self.engine, self.stop = engine, False

    def run(self):
        try:
            res = self.engine.run(*self.args, progress=self.progress.emit, cancel=lambda: self.stop)
            self.done.emit(res)
        except Cancelled:
            self.failed.emit("")
        except Exception as e:  # noqa: BLE001
            self.failed.emit(f"{type(e).__name__}: {e}")


# ---------------------------------------------------------------- GUI

def to_qimage(a):
    a = np.ascontiguousarray(a)
    h, w, _ = a.shape
    return QImage(a.data, w, h, 3 * w, QImage.Format.Format_RGB888).copy()


class Canvas(QGraphicsView):
    def __init__(self):
        super().__init__()
        self.setScene(QGraphicsScene(self))
        self.item = QGraphicsPixmapItem(); self.item.setTransformationMode(Qt.TransformationMode.SmoothTransformation)
        self.overlay = QGraphicsPixmapItem(); self.overlay.setOpacity(0.5)
        self.scene().addItem(self.item); self.scene().addItem(self.overlay)
        self.setDragMode(QGraphicsView.DragMode.ScrollHandDrag)
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        self.mask_img = None; self.painting = False; self.brush = 30; self.paint_mode = False; self.last = None

    def set_image(self, a, reset_mask=True):
        self.item.setPixmap(QPixmap.fromImage(to_qimage(a)))
        self.scene().setSceneRect(QRectF(0, 0, a.shape[1], a.shape[0]))
        if reset_mask or self.mask_img is None or self.mask_img.size() != self.item.pixmap().size():
            self.mask_img = QImage(a.shape[1], a.shape[0], QImage.Format.Format_ARGB32_Premultiplied)
            self.mask_img.fill(Qt.GlobalColor.transparent)
            self.overlay.setPixmap(QPixmap.fromImage(self.mask_img))

    def fit(self):
        self.fitInView(self.item, Qt.AspectRatioMode.KeepAspectRatio)

    def wheelEvent(self, e):
        f = 1.25 if e.angleDelta().y() > 0 else 0.8
        self.scale(f, f)

    def set_paint(self, on):
        self.paint_mode = on
        self.setDragMode(QGraphicsView.DragMode.NoDrag if on else QGraphicsView.DragMode.ScrollHandDrag)
        self.viewport().setCursor(Qt.CursorShape.CrossCursor if on else Qt.CursorShape.OpenHandCursor)

    def _stroke(self, p):
        if self.mask_img is None: return
        qp = QPainter(self.mask_img)
        qp.setPen(QPen(QColor(255, 0, 60), self.brush, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
        qp.drawLine(self.last or p, p); qp.end()
        self.last = p
        self.overlay.setPixmap(QPixmap.fromImage(self.mask_img))

    def mousePressEvent(self, e):
        if self.paint_mode and e.button() == Qt.MouseButton.LeftButton:
            self.painting, self.last = True, None
            self._stroke(self.mapToScene(e.position().toPoint()))
        else:
            super().mousePressEvent(e)

    def mouseMoveEvent(self, e):
        if self.painting:
            self._stroke(self.mapToScene(e.position().toPoint()))
        else:
            super().mouseMoveEvent(e)

    def mouseReleaseEvent(self, e):
        self.painting = False
        super().mouseReleaseEvent(e)

    def clear_mask(self):
        if self.mask_img is not None:
            self.mask_img.fill(Qt.GlobalColor.transparent)
            self.overlay.setPixmap(QPixmap.fromImage(self.mask_img))

    def mask_array(self):
        m = self.mask_img
        ptr = m.constBits()
        a = np.frombuffer(ptr, np.uint8, m.sizeInBytes()).reshape(m.height(), m.bytesPerLine() // 4, 4)
        return a[:, :m.width(), 3] > 0


class Main(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Windex")
        self.resize(1400, 900)
        self.engine = Engine()
        self.img = None; self.orig = None; self.undo = []; self.redo = []
        self.path = None; self.exif = None; self.icc = None; self.worker = None
        self.canvas = Canvas(); self.setCentralWidget(self.canvas)
        self._toolbar(); self._panel()
        self.prog = QProgressBar(); self.prog.setMaximumWidth(300); self.prog.hide()
        self.statusBar().addPermanentWidget(self.prog)
        self.statusBar().showMessage(f"Device: {', '.join(devices())} · models: {MODEL_DIR}")
        self._enable(False)

    # --- UI
    def _act(self, tb, text, icon, slot, key=None):
        a = QAction(QIcon.fromTheme(icon), text, self)
        a.triggered.connect(slot)
        if key: a.setShortcut(key)
        tb.addAction(a); return a

    def _toolbar(self):
        tb = QToolBar("Main"); tb.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.addToolBar(tb)
        self._act(tb, "Open", "document-open", self.open, QKeySequence.StandardKey.Open)
        self.a_save = self._act(tb, "Save as…", "document-save-as", self.save, QKeySequence.StandardKey.Save)
        tb.addSeparator()
        self.a_undo = self._act(tb, "Undo", "edit-undo", self.do_undo, QKeySequence.StandardKey.Undo)
        self.a_redo = self._act(tb, "Redo", "edit-redo", self.do_redo, QKeySequence.StandardKey.Redo)
        tb.addSeparator()
        self._act(tb, "Fit", "zoom-fit-best", lambda: self.canvas.fit(), "Ctrl+0")
        self._act(tb, "100%", "zoom-original", lambda: self.canvas.resetTransform(), "Ctrl+1")
        self.b_cmp = QPushButton("Hold: original"); self.b_cmp.setToolTip("Hold to see the original (or press the \\ key)")
        self.b_cmp.pressed.connect(lambda: self.show_orig(True)); self.b_cmp.released.connect(lambda: self.show_orig(False))
        tb.addWidget(self.b_cmp)

    def _slider(self, val, lo=0, hi=100):
        s = QSlider(Qt.Orientation.Horizontal); s.setRange(lo, hi); s.setValue(val); return s

    def _panel(self):
        w = QWidget(); v = QVBoxLayout(w)

        g = QGroupBox("Denoising"); f = QFormLayout(g)
        self.dn_model = QComboBox()
        for k in ("scunet", "restormer_dn", "fbcnn"):
            self.dn_model.addItem(MODELS[k][2], k)
        self.dn_str = self._slider(100)
        b = QPushButton("Denoise"); b.clicked.connect(lambda: self.start("denoise"))
        f.addRow("Model:", self.dn_model); f.addRow("Strength:", self.dn_str); f.addRow(b); v.addWidget(g)

        g = QGroupBox("Motion blur"); f = QFormLayout(g)
        self.db_str = self._slider(100)
        b = QPushButton("Remove motion blur"); b.clicked.connect(lambda: self.start("deblur"))
        f.addRow(QLabel("Model: Restormer (GoPro)")); f.addRow("Strength:", self.db_str); f.addRow(b); v.addWidget(g)

        g = QGroupBox("Colorization"); f = QFormLayout(g)
        self.cl_model = QComboBox()
        self.cl_model.addItem("DDColor – automatic, fast", "ddcolor")
        self.cl_model.addItem("Qwen Image 2.1 Turbo – from instruction", "turbo")
        self.cl_model.addItem("Qwen Image 2.1 – from instruction (slower, better)", "full")
        ok, why = qwen_available()
        if not ok:
            for i in (1, 2):
                it = self.cl_model.model().item(i); it.setEnabled(False); it.setToolTip(f"Unavailable: {why}")
            self.cl_model.setToolTip(f"Qwen Image unavailable: {why}")
        self.cl_prompt = QPlainTextEdit()
        self.cl_prompt.setPlaceholderText("Color hints, e.g.: The blouse of the woman on the left is gold. "
                                          "The sky is clear blue. (English works best)")
        self.cl_prompt.setFixedHeight(80)
        self.cl_info = QLabel("First use downloads ~17 GB of models (~24 GB for the full version). "
                              "Takes a few minutes on the GPU.")
        self.cl_info.setWordWrap(True)
        self.cl_str = self._slider(100)
        b = QPushButton("Colorize"); b.clicked.connect(self.start_colorize)
        f.addRow("Model:", self.cl_model); f.addRow(self.cl_prompt); f.addRow(self.cl_info)
        f.addRow("Saturation:", self.cl_str); f.addRow(b); v.addWidget(g)
        def upd():
            q = self.cl_model.currentData() != "ddcolor"
            self.cl_prompt.setVisible(q); self.cl_info.setVisible(q)
        self.cl_model.currentIndexChanged.connect(upd); upd()

        g = QGroupBox("Repairing damage"); f = QFormLayout(g)
        self.b_paint = QPushButton("Paint mask (brush)"); self.b_paint.setCheckable(True)
        self.b_paint.toggled.connect(self.canvas.set_paint)
        self.brush = QSpinBox(); self.brush.setRange(2, 500); self.brush.setValue(30); self.brush.setSuffix(" px")
        self.brush.valueChanged.connect(lambda x: setattr(self.canvas, "brush", x))
        bc = QPushButton("Clear mask"); bc.clicked.connect(self.canvas.clear_mask)
        b = QPushButton("Remove painted (LaMa)"); b.clicked.connect(lambda: self.start("inpaint"))
        f.addRow(self.b_paint); f.addRow("Brush:", self.brush); f.addRow(bc); f.addRow(b); v.addWidget(g)

        g = QGroupBox("Settings"); f = QFormLayout(g)
        self.dev = QComboBox(); self.dev.addItems(devices())
        self.tile = QComboBox()
        for t in (256, 384, 512, 768, 1024): self.tile.addItem(str(t), t)
        self.tile.setCurrentIndex(2)
        self.tile.setToolTip("Larger tile = faster, but more RAM")
        f.addRow("Device:", self.dev); f.addRow("Tile:", self.tile); v.addWidget(g)

        g = QGroupBox("Save (JPEG XL)"); f = QFormLayout(g)
        self.jxl_lossless = QCheckBox("Lossless")
        self.jxl_q = self._slider(90, 30, 99)
        self.jxl_qlab = QLabel("90")
        self.jxl_q.valueChanged.connect(lambda x: self.jxl_qlab.setText(str(x)))
        self.jxl_lossless.toggled.connect(lambda on: (self.jxl_q.setDisabled(on), self.jxl_qlab.setDisabled(on)))
        self.jxl_q.setToolTip("90 ≈ visually lossless, 75–85 = good compression, below 60 = visible losses")
        qrow = QHBoxLayout(); qrow.addWidget(self.jxl_q); qrow.addWidget(self.jxl_qlab)
        self.jxl_effort = QSpinBox(); self.jxl_effort.setRange(1, 9); self.jxl_effort.setValue(7)
        self.jxl_effort.setToolTip("Encoder effort: higher = smaller file, slower save")
        f.addRow(self.jxl_lossless); f.addRow("Quality:", qrow); f.addRow("Effort:", self.jxl_effort); v.addWidget(g)

        self.b_cancel = QPushButton("Cancel"); self.b_cancel.hide(); self.b_cancel.clicked.connect(self.cancel)
        v.addWidget(self.b_cancel); v.addStretch()
        self.groups = [c for c in w.findChildren(QGroupBox) if c.title() not in ("Settings", "Save (JPEG XL)")]
        sa = QScrollArea(); sa.setWidget(w); sa.setWidgetResizable(True)
        d = QDockWidget("Tools"); d.setWidget(sa); d.setFeatures(QDockWidget.DockWidgetFeature.DockWidgetMovable)
        self.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, d)

    def _enable(self, on):
        for g in self.groups: g.setEnabled(on and self.img is not None)
        self.a_save.setEnabled(on and self.img is not None)
        self.a_undo.setEnabled(on and bool(self.undo)); self.a_redo.setEnabled(on and bool(self.redo))

    def keyPressEvent(self, e):
        if e.key() == Qt.Key.Key_Backslash and not e.isAutoRepeat(): self.show_orig(True)
        super().keyPressEvent(e)

    def keyReleaseEvent(self, e):
        if e.key() == Qt.Key.Key_Backslash and not e.isAutoRepeat(): self.show_orig(False)
        super().keyReleaseEvent(e)

    def show_orig(self, on):
        if self.img is None: return
        a = self.orig if on else self.img
        if a.shape == self.img.shape:
            self.canvas.item.setPixmap(QPixmap.fromImage(to_qimage(a)))

    # --- files
    def open(self, path=None):
        if not path:
            path, _ = QFileDialog.getOpenFileName(self, "Open image", str(Path.home()), OPEN_FILTER)
            if not path: return
        try:
            im = Image.open(path)
            self.exif = im.getexif(); self.icc = im.info.get("icc_profile")
            im = ImageOps.exif_transpose(im).convert("RGB")
        except Exception as e:  # noqa: BLE001
            QMessageBox.critical(self, "Error", f"Couldn't open the file:\n{e}"); return
        self.exif.pop(0x0112, None)  # orientation already applied
        self.img = self.orig = np.ascontiguousarray(np.asarray(im))
        self.undo, self.redo, self.path = [], [], path
        self.canvas.set_image(self.img); self.canvas.fit()
        self.setWindowTitle(f"Windex – {Path(path).name} ({im.width}×{im.height})")
        self._enable(True)

    def save(self):
        base = Path(self.path)
        path, _ = QFileDialog.getSaveFileName(self, "Save as JPEG XL", str(base.with_name(base.stem + "_fixed.jxl")), SAVE_FILTER)
        if not path: return
        if Path(path).suffix.lower() != ".jxl":
            path += ".jxl"
        kw = {"effort": self.jxl_effort.value(), "lossless_jpeg": False}
        if self.jxl_lossless.isChecked():
            kw["lossless"] = True
        else:
            kw["quality"] = self.jxl_q.value()
        if self.exif: kw["exif"] = self.exif.tobytes()
        if self.icc: kw["icc_profile"] = self.icc
        self.statusBar().showMessage("Saving JPEG XL…"); QApplication.processEvents()
        try:
            Image.fromarray(self.img).save(path, format="JXL", **kw)
        except Exception as e:  # noqa: BLE001
            QMessageBox.critical(self, "Error", f"Couldn't save:\n{e}"); return
        mode = "lossless" if kw.get("lossless") else f"quality {kw['quality']}"
        self.statusBar().showMessage(f"Saved ({mode}, {Path(path).stat().st_size / 1e6:.1f} MB): {path}", 8000)

    # --- operations
    def start(self, op):
        if self.worker: return
        mask = None
        if op == "inpaint":
            mask = self.canvas.mask_array()
            if not mask.any():
                QMessageBox.information(self, "Repair", "First paint over the areas to remove with the brush.")
                return
        opts = {"device": self.dev.currentText(), "tile": self.tile.currentData(),
                "qwen_variant": self.cl_model.currentData(), "prompt": self.cl_prompt.toPlainText(),
                "model": self.dn_model.currentData(),
                "strength": {"denoise": self.dn_str, "deblur": self.db_str, "colorize": self.cl_str, "colorize_qwen": self.cl_str}.get(op, self.dn_str).value() / 100}
        self.worker = Worker(self.engine, op, self.img, mask, opts)
        self.worker.progress.connect(lambda p, t: (self.prog.setValue(p), self.statusBar().showMessage(t)))
        self.worker.done.connect(self.finished); self.worker.failed.connect(self.failed)
        self.prog.setValue(0); self.prog.show(); self.b_cancel.show(); self._enable(False)
        self.worker.start()

    def start_colorize(self):
        if self.cl_model.currentData() == "ddcolor":
            self.start("colorize")
        else:
            self.start("colorize_qwen")

    def cancel(self):
        if self.worker: self.worker.stop = True

    def _end(self):
        self.worker.wait(); self.worker = None
        self.prog.hide(); self.b_cancel.hide(); self._enable(True)

    def finished(self, res):
        try:
            self.canvas.set_image(res, reset_mask=True)
        except Exception as e:  # noqa: BLE001
            self._end(); QMessageBox.critical(self, "Error", f"Couldn't display the result:\n{e}"); return
        self.undo.append(self.img); self.redo.clear()
        self.undo = self.undo[-10:]
        self.img = res
        self._end(); self.statusBar().showMessage("Done.", 5000)

    def failed(self, msg):
        self._end()
        if msg: QMessageBox.critical(self, "Error", msg)
        else: self.statusBar().showMessage("Cancelled.", 5000)

    def do_undo(self):
        if self.undo:
            self.redo.append(self.img); self.img = self.undo.pop()
            self.canvas.set_image(self.img, reset_mask=False); self._enable(True)

    def do_redo(self):
        if self.redo:
            self.undo.append(self.img); self.img = self.redo.pop()
            self.canvas.set_image(self.img, reset_mask=False); self._enable(True)


def main():
    app = QApplication(sys.argv)
    app.setApplicationName(APP); app.setApplicationDisplayName("Windex")
    app.setOrganizationDomain("duwe.dev"); app.setDesktopFileName(APP_ID)
    w = Main(); w.show()
    if len(sys.argv) > 1: w.open(sys.argv[1])
    sys.exit(app.exec())


if __name__ == "__main__":
    main()

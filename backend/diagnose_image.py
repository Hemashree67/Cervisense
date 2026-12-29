"""
diagnose_image.py  --  run from your backend/ folder with the venv active.

    python diagnose_image.py path\\to\\image.png
    python diagnose_image.py path\\to\\folder_of_images --symptom 0.133

For every image it prepares the picture 4 different ways and prints, for each:
  * the gatekeeper score
  * what EACH CNN thinks (top class + total probability of the abnormal classes)
  * the final fused risk under the NEW formula (abnormal probability)
    and under the OLD formula (1 - confidence)
So you can see exactly where a number like 41% comes from.

Variants:
  naive        = what main.py does today (squash straight to 224x224)
  center_crop  = crop the middle square first, then resize
  pad          = pad to a square with the background colour, then resize
  naive+flip   = mirrored image (a robust model should give nearly the same answer)
"""
import os
import argparse
import numpy as np
from PIL import Image

CLASS_NAMES = ["Dyskeratotic", "Koilocytotic", "Metaplastic", "Parabasal", "Superficial-Intermediate"]
ABNORMAL_IDX = [0, 1]
IMG_SIZE, GATE_SIZE = 224, 160
EXTS = (".jpg", ".jpeg", ".png", ".bmp")
VARIANTS = ["naive", "center_crop", "pad", "naive+flip"]


# ---------------------------------------------------------------- image prep
def border_color(img):
    arr = np.asarray(img)
    border = np.concatenate([arr[0], arr[-1], arr[:, 0], arr[:, -1]])
    return tuple(int(v) for v in np.median(border, axis=0))


def to_square(img, mode):
    w, h = img.size
    if mode == "naive":
        return img
    if mode == "center_crop":
        s = min(w, h)
        left, top = (w - s) // 2, (h - s) // 2
        return img.crop((left, top, left + s, top + s))
    if mode == "pad":
        s = max(w, h)
        canvas = Image.new("RGB", (s, s), border_color(img))
        canvas.paste(img, ((s - w) // 2, (s - h) // 2))
        return canvas
    raise ValueError(mode)


def prepare(img, variant):
    if variant == "naive+flip":
        return to_square(img.transpose(Image.FLIP_LEFT_RIGHT), "naive")
    return to_square(img, variant)


# ------------------------------------------------------------------- models
class Models:
    def __init__(self):
        import tensorflow as tf
        from tensorflow.keras.models import load_model
        from tensorflow.keras.applications.efficientnet import preprocess_input as eff
        from tensorflow.keras.applications.densenet import preprocess_input as den
        from tensorflow.keras.applications.mobilenet_v2 import preprocess_input as mob
        self.eff, self.den, self.mob = eff, den, mob
        self.gate = load_model("gatekeeper_model.h5", compile=False)
        self.ia = tf.lite.Interpreter(model_path="model_a_efficientnet.tflite")
        self.ia.allocate_tensors()
        self.ib = tf.lite.Interpreter(model_path="model_b_densenet.tflite")
        self.ib.allocate_tensors()

    @staticmethod
    def _tflite(interp, x):
        i, o = interp.get_input_details(), interp.get_output_details()
        interp.set_tensor(i[0]["index"], np.expand_dims(x, 0).astype(np.float32))
        interp.invoke()
        return interp.get_tensor(o[0]["index"])[0]

    def run(self, sq, symptom):
        gate_in = self.mob(np.expand_dims(np.array(sq.resize((GATE_SIZE, GATE_SIZE)), dtype=np.float32), 0))
        gate = float(self.gate.predict(gate_in, verbose=0)[0][0])

        raw = np.array(sq.resize((IMG_SIZE, IMG_SIZE), Image.NEAREST), dtype=np.float32)  # same as training
        W_A = 0.4   # keep the same as main.py
        views = []
        for k in range(4):   # 8-way test-time augmentation, same as main.py
            r = np.rot90(raw, k)
            views += [np.ascontiguousarray(r), np.ascontiguousarray(r[:, ::-1, :])]
        pa = np.mean([self._tflite(self.ia, self.eff(np.expand_dims(v.copy(), 0))[0]) for v in views], axis=0)
        pb = np.mean([self._tflite(self.ib, self.den(np.expand_dims(v.copy(), 0))[0]) for v in views], axis=0)
        ens = W_A * pa + (1 - W_A) * pb

        idx = int(np.argmax(ens))
        conf = float(ens[idx])
        is_abn = idx in ABNORMAL_IDX
        p_abn = float(sum(ens[i] for i in ABNORMAL_IDX))
        a_abn = float(sum(pa[i] for i in ABNORMAL_IDX))
        b_abn = float(sum(pb[i] for i in ABNORMAL_IDX))
        new_fused = 0.8 * p_abn + 0.2 * symptom
        old_score = conf if is_abn else (1 - conf)
        old_fused = 0.8 * old_score + 0.2 * symptom
        return dict(gate=gate, ens=ens, top=CLASS_NAMES[idx], conf=conf, p_abn=p_abn,
                    a_abn=a_abn, b_abn=b_abn, a_top=CLASS_NAMES[int(np.argmax(pa))],
                    b_top=CLASS_NAMES[int(np.argmax(pb))], new=new_fused * 100, old=old_fused * 100)


# --------------------------------------------------------------------- main
def diagnose(path, models, symptom):
    img = Image.open(path).convert("RGB")
    print(f"\n=== {os.path.basename(path)}  ({img.size[0]}x{img.size[1]}) ===")
    print(f"{'variant':12s} {'gate':>6s} | {'A: top (P_abn)':28s} | {'B: top (P_abn)':28s} | {'P_abn':>6s} | {'NEW %':>6s} {'OLD %':>6s}")
    first = None
    for v in VARIANTS:
        r = models.run(prepare(img, v), symptom)
        first = first or r
        print(f"{v:12s} {r['gate']:6.3f} | {r['a_top'][:16]:16s} ({r['a_abn']:.2f})      | "
              f"{r['b_top'][:16]:16s} ({r['b_abn']:.2f})      | {r['p_abn']:6.3f} | {r['new']:6.1f} {r['old']:6.1f}")
    print("ensemble class probabilities (naive): " +
          ", ".join(f"{n[:5]}={p:.2f}" for n, p in zip(CLASS_NAMES, first["ens"])))
    return first


def summarize(results):
    """Compare ways of combining the two models over a whole folder of images."""
    n = len(results)
    a = np.array([r["a_abn"] for r in results])
    b = np.array([r["b_abn"] for r in results])
    p = np.array([r["p_abn"] for r in results])
    print(f"\nSUMMARY over {n} images (naive prep)")
    print(f"  Model A (EfficientNet) says abnormal : {(a >= .5).sum()}/{n}")
    print(f"  Model B (DenseNet)     says abnormal : {(b >= .5).sum()}/{n}")
    print(f"  the two models disagree              : {((a >= .5) != (b >= .5)).sum()}/{n}")
    print(f"  averaged ensemble says abnormal      : {(p >= .5).sum()}/{n}")
    print(f"  'escalate' (either model) says abnormal: {((a >= .5) | (b >= .5)).sum()}/{n}")
    print("  Reading it: on a folder of NORMAL images you want these numbers LOW;")
    print("              on a folder of ABNORMAL images (Dyskeratotic/Koilocytotic) you want them HIGH.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("path", help="an image file or a folder of images")
    ap.add_argument("--symptom", type=float, default=0.133, help="symptom_risk to assume (default = low-risk profile)")
    args = ap.parse_args()

    if os.path.isdir(args.path):
        files = sorted(os.path.join(args.path, f) for f in os.listdir(args.path) if f.lower().endswith(EXTS))
    else:
        files = [args.path]
    models = Models()
    results = [diagnose(f, models, args.symptom) for f in files]

    if len(results) > 1:
        summarize(results)


if __name__ == "__main__":
    main()
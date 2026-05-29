import io
import base64
import pickle
import warnings
from pathlib import Path

import numpy as np
from flask import Flask, render_template, request
from PIL import Image
from skimage import morphology, exposure
from skimage.filters import frangi, apply_hysteresis_threshold, gaussian
from skimage.util import view_as_windows
import torch
import torch.nn as nn

warnings.filterwarnings("ignore")

# ── sciezki / dane ────────────────────────────────────────────────────────────
DATA_DIR = Path("CHASE_DB1")
IMG_DIR  = DATA_DIR / "images"
MASK_DIR = DATA_DIR / "masks_1st"

image_ids = sorted(p.stem for p in IMG_DIR.glob("*.jpg")) if IMG_DIR.exists() else []
cols = ["accuracy", "sensitivity", "specificity", "g_mean", "balanced_acc"]

device = torch.device("cpu")


# ── funkcje przetwarzania (1:1 z notebooka) ─────────────────────────────────────
def maska_fov(img_rgb, prog=20):
    fov = np.mean(img_rgb, axis=2) > prog
    return morphology.binary_erosion(fov, morphology.disk(5))


def preprocessing(img_rgb):
    g = img_rgb[..., 1].astype(np.float32) / 255.0
    inv = 1.0 - g
    wygladzony = gaussian(inv, sigma=1.5)
    return exposure.equalize_adapthist(wygladzony, clip_limit=0.015)


def segment_vessels(img_rgb):
    fov    = maska_fov(img_rgb)
    prep   = preprocessing(img_rgb)
    vess   = frangi(prep, sigmas=range(1, 6), black_ridges=False)
    low    = np.percentile(vess[fov], 85)
    high   = np.percentile(vess[fov], 96)
    binary = apply_hysteresis_threshold(vess, low, high)
    binary = morphology.binary_closing(binary, morphology.disk(2))
    binary = morphology.remove_small_objects(binary, min_size=100)
    return binary & fov, fov, vess


def ocen(pred, gt, fov):
    from sklearn.metrics import confusion_matrix
    y_true = gt[fov].astype(int).ravel()
    y_pred = pred[fov].astype(int).ravel()
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    acc  = (tp + tn) / (tp + tn + fp + fn)
    sens = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    return {"accuracy": acc, "sensitivity": sens, "specificity": spec,
            "g_mean": np.sqrt(sens * spec), "balanced_acc": (sens + spec) / 2}


# ── Random Forest ───────────────────────────────────────────────────────────────
PATCH = 5; HALF = 2
_xf = np.tile(np.arange(PATCH) - HALF, PATCH).astype(float)
_yf = np.repeat(np.arange(PATCH) - HALF, PATCH).astype(float)


def licz_cechy(patches, vess_vals):
    mu  = patches.mean(1); dev = patches - mu[:, None]
    mu20 = (dev * _xf ** 2).mean(1); mu02 = (dev * _yf ** 2).mean(1)
    mu11 = (dev * _xf * _yf).mean(1)
    mu30 = (dev * _xf ** 3).mean(1); mu03 = (dev * _yf ** 3).mean(1)
    m00 = np.abs(patches.sum(1)); m00 = np.where(m00 < 1e-10, 1e-10, m00)
    e20, e02, e11 = mu20 / m00 ** 2, mu02 / m00 ** 2, mu11 / m00 ** 2
    return np.column_stack([mu, patches.std(1), patches.min(1), patches.max(1),
                            patches.max(1) - patches.min(1),
                            mu20, mu02, mu11, mu30, mu03,
                            e20 + e02, (e20 - e02) ** 2 + 4 * e11 ** 2, vess_vals])


def predykcja_rf(clf, prep, vess, fov):
    H, W = prep.shape; pad = np.pad(prep, HALF, "reflect")
    wins = view_as_windows(pad, (PATCH, PATCH)).reshape(H * W, PATCH * PATCH)
    return clf.predict(licz_cechy(wins.astype(float), vess.ravel())).reshape(H, W).astype(bool) & fov


# ── CNN ─────────────────────────────────────────────────────────────────────────
PCNN = 32; HCNN = 16


class VesselCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128, 64), nn.ReLU(), nn.Dropout(0.4),
            nn.Linear(64, 1),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


def predykcja_cnn(model, prep, fov, bs=4096):
    H, W = prep.shape; pad = np.pad(prep, HCNN, "reflect")
    # widok wszystkich wycinkow 32x32 (strided, bez kopii); wins[i, j] == pad[i:i+32, j:j+32]
    wins = view_as_windows(pad, (PCNN, PCNN))
    idx = np.where(fov.ravel())[0]; r, c = np.unravel_index(idx, (H, W))
    prob = np.zeros(H * W, dtype=np.float32)
    model.eval()
    with torch.no_grad():
        for s in range(0, len(idx), bs):
            e = min(s + bs, len(idx)); br, bc = r[s:e], c[s:e]
            P = wins[br, bc][:, None, :, :].astype(np.float32)  # (bs, 1, 32, 32)
            out = torch.sigmoid(model(torch.tensor(P).to(device)))
            prob[idx[s:e]] = out.cpu().numpy().ravel()
    return (prob.reshape(H, W) > 0.5) & fov


# ── wczytanie modeli raz przy starcie ────────────────────────────────────────────
clf_rf = None
cnn = None
modele_ok = True
modele_blad = ""
try:
    with open("rf_model.pkl", "rb") as f:
        clf_rf = pickle.load(f)
    cnn = VesselCNN().to(device)
    cnn.load_state_dict(torch.load("cnn_model.pt", map_location=device))
    cnn.eval()
except FileNotFoundError:
    modele_ok = False
    modele_blad = ("Brak plikow modeli (rf_model.pkl / cnn_model.pt). "
                   "Uruchom najpierw notebook oko1905.ipynb, aby je wygenerowac.")


# ── pomocnicze ────────────────────────────────────────────────────────────────
def to_data_uri(arr):
    if arr.dtype == bool:
        im = Image.fromarray((arr * 255).astype(np.uint8))
    elif arr.ndim == 2:
        a = arr - arr.min(); a = a / (a.max() + 1e-9)
        im = Image.fromarray((a * 255).astype(np.uint8))
    else:
        im = Image.fromarray(arr.astype(np.uint8))
    buf = io.BytesIO(); im.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def analizuj(img_rgb, gt=None):
    """Zwraca obrazki (data URI) i statystyki dla 3 metod."""
    pred_fr, fov, vess = segment_vessels(img_rgb)
    prep = preprocessing(img_rgb)
    pred_rf = predykcja_rf(clf_rf, prep, vess, fov)
    pred_cnn = predykcja_cnn(cnn, prep, fov)

    obrazy = {
        "Oryginal":            to_data_uri(img_rgb),
        "Frangi (3.0)":        to_data_uri(pred_fr),
        "RandomForest (4.0)":  to_data_uri(pred_rf),
        "CNN (5.0)":           to_data_uri(pred_cnn),
    }

    staty = None
    if gt is not None:
        staty = []
        for nazwa, pred in [("Frangi (3.0)", pred_fr),
                            ("RandomForest (4.0)", pred_rf),
                            ("CNN (5.0)", pred_cnn)]:
            m = ocen(pred, gt, fov)
            staty.append({"metoda": nazwa, **{k: round(m[k], 4) for k in cols}})
    return obrazy, staty


# ── Flask ────────────────────────────────────────────────────────────────────
app = Flask(__name__)


@app.route("/", methods=["GET", "POST"])
def index():
    wynik = None
    blad = None
    wybrany = ""

    if request.method == "POST":
        if not modele_ok:
            blad = modele_blad
            return render_template("index.html", image_ids=image_ids, cols=cols,
                                   wynik=wynik, blad=blad, wybrany=wybrany)

        plik = request.files.get("plik")
        obraz_id = request.form.get("obraz_id", "")

        try:
            if plik and plik.filename:
                # wgrany plik z dysku - brak ground truth
                img = np.array(Image.open(plik.stream).convert("RGB"))
                obrazy, staty = analizuj(img, gt=None)
                wynik = {"nazwa": plik.filename, "obrazy": obrazy, "staty": staty,
                         "uwaga": "Plik wgrany z dysku nie ma maski eksperta - "
                                  "nie mozna policzyc statystyk."}
                wybrany = ""
            elif obraz_id in image_ids:
                # obraz z bazy - jest ground truth
                img = np.array(Image.open(IMG_DIR / f"{obraz_id}.jpg").convert("RGB"))
                gt = np.array(Image.open(MASK_DIR / f"{obraz_id}_1stHO.png").convert("L")) > 127
                obrazy, staty = analizuj(img, gt=gt)
                wynik = {"nazwa": obraz_id, "obrazy": obrazy, "staty": staty, "uwaga": None}
                wybrany = obraz_id
            else:
                blad = "Wybierz obraz z bazy albo wgraj plik."
        except Exception as e:
            blad = f"Blad przetwarzania: {e}"

    return render_template("index.html", image_ids=image_ids, cols=cols,
                           wynik=wynik, blad=blad, wybrany=wybrany)


if __name__ == "__main__":
    app.run(debug=True)

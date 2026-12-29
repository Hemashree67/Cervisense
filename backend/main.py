from fpdf import FPDF
from fastapi.responses import FileResponse
import os
import requests
from fastapi import FastAPI, File, UploadFile, Form
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image
import numpy as np
import io
import joblib
from tensorflow.keras.models import load_model
from tensorflow.keras.applications.efficientnet import preprocess_input as efficientnet_preprocess
from tensorflow.keras.applications.densenet import preprocess_input as densenet_preprocess
from datetime import datetime
from deep_translator import GoogleTranslator
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input as mobilenet_preprocess
import matplotlib.cm as cm
import base64
import matplotlib

app = FastAPI()

# Allow the frontend (running on a different port) to call this API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # tighten this to your actual frontend URL before final deployment
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load everything once at startup, not per-request

symptom_model = joblib.load("symptom_risk_model.pkl")
symptom_features = joblib.load("symptom_features.pkl")
# Optimized decision threshold from retraining (see retrain_symptom_model_v4.py).
# Not 0.5 — this model's probabilities are compressed into a narrow band,
# so the threshold was set as the midpoint between reference low/high-risk
# profiles rather than a generic default.
symptom_threshold = joblib.load("symptom_threshold.pkl")
gatekeeper_model = load_model("gatekeeper_model.h5")
# Full Keras model, loaded separately just for Grad-CAM explainability
gradcam_model = load_model("model_a_efficientnet.h5")

import tensorflow as tf

# Load TFLite interpreters instead of full Keras models — much lighter on memory
interpreter_a = tf.lite.Interpreter(model_path="model_a_efficientnet.tflite")
interpreter_a.allocate_tensors()
input_details_a = interpreter_a.get_input_details()
output_details_a = interpreter_a.get_output_details()

interpreter_b = tf.lite.Interpreter(model_path="model_b_densenet.tflite")
interpreter_b.allocate_tensors()
input_details_b = interpreter_b.get_input_details()
output_details_b = interpreter_b.get_output_details()

def tflite_predict_single(interpreter, input_details, output_details, x_single):
    interpreter.set_tensor(input_details[0]['index'], np.expand_dims(x_single, axis=0).astype(np.float32))
    interpreter.invoke()
    return interpreter.get_tensor(output_details[0]['index'])[0]

CLASS_NAMES = ['Dyskeratotic', 'Koilocytotic', 'Metaplastic', 'Parabasal', 'Superficial-Intermediate']
# Classes considered abnormal (adjust based on your project's clinical framing)
ABNORMAL_CLASSES = ['Dyskeratotic', 'Koilocytotic']

GATE_MAX = 0.50                 # old gatekeeper cut-off; the Pap-only guard below does the strict filtering
# When EfficientNet and DenseNet disagree on abnormal vs normal:
#   "escalate" = follow the model that sees abnormality (screening is sensitivity-first)   <- default
#   "average"  = simply average the two models
#   "reject"   = refuse with an "inconclusive" message
DISAGREEMENT_MODE = "average"
# Ensemble settings, chosen with compare_ensembles_colab.py (808 test images):
W_A = 0.4          # weight of Model A (EfficientNet); Model B (DenseNet) gets 1 - W_A
USE_TTA = True     # average over the image mirrored and turned 90/180/270 degrees (8 views)
ABNORMAL_IDX = [CLASS_NAMES.index(c) for c in ABNORMAL_CLASSES]

# --- "Pap smear ONLY" guard (file made by pap_only_guard_colab.py) -------------
# Put pap_guard.npz in the backend/ folder. If it is missing, the server still starts
# but only the old gatekeeper protects against non-Pap images (a warning is printed).
import os
PAP_GUARD_FILE = "pap_guard.npz"
if os.path.exists(PAP_GUARD_FILE):
    _g = np.load(PAP_GUARD_FILE)
    GUARD_MEANS, GUARD_PREC, GUARD_THR = _g["means"], _g["precision"], float(_g["threshold"])
    GUARD_THR_OVERRIDE = None   # try 17354.9 (the "99.9% of real Pap images kept" row) if real Pap images get rejected
    if GUARD_THR_OVERRIDE:
        GUARD_THR = float(GUARD_THR_OVERRIDE)
    # The guard was calibrated on the ORIGINAL Model A. Before replacing Model A with a retrained one,
    # copy the original model_a_efficientnet.h5 to pap_guard_efficientnet.h5 so the guard stays the same.
    GUARD_MODEL_FILE = "pap_guard_efficientnet.h5"
    _guard_src = load_model(GUARD_MODEL_FILE) if os.path.exists(GUARD_MODEL_FILE) else gradcam_model
    guard_feature_model = tf.keras.Sequential([
        _guard_src.get_layer("efficientnetb0"),
        tf.keras.layers.GlobalAveragePooling2D(),
    ])
else:
    GUARD_MEANS = None
    print("WARNING: pap_guard.npz not found - non-Pap images are only filtered by the old gatekeeper")


def pap_distance(raw_batch):
    """How far this image's fingerprint is from the cloud of real Pap smear images."""
    feats = guard_feature_model.predict(efficientnet_preprocess(raw_batch.copy()), verbose=0)[0]
    d = GUARD_MEANS - feats
    return float(min((row @ GUARD_PREC) @ row for row in d))

IMG_SIZE = 224


def preprocess_image(image_bytes, resample=Image.NEAREST):
    # NEAREST = the resizing Keras used when the two CNNs were trained. A plain .resize() uses BICUBIC,
    # which dropped the ensemble from 89.1% to 73.5% on the 808 test images.
    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    img = img.resize((IMG_SIZE, IMG_SIZE), resample)
    arr = np.array(img, dtype=np.float32)
    return np.expand_dims(arr, axis=0)


GATE_IMG_SIZE = 160

def preprocess_for_gatekeeper(image_bytes):
    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    img = img.resize((GATE_IMG_SIZE, GATE_IMG_SIZE))
    arr = np.array(img, dtype=np.float32)
    return np.expand_dims(arr, axis=0)


def combine_predictions(pa, pb):
    """Merge the two CNN outputs into the single result the app uses."""
    ens = W_A * pa + (1 - W_A) * pb
    a_abn = float(sum(pa[i] for i in ABNORMAL_IDX))
    b_abn = float(sum(pb[i] for i in ABNORMAL_IDX))
    disagree = (a_abn >= 0.5) != (b_abn >= 0.5)

    if disagree and DISAGREEMENT_MODE == "escalate":
        lead = pa if a_abn >= b_abn else pb                 # the model that sees abnormality
        idx = max(ABNORMAL_IDX, key=lambda i: lead[i])      # its most likely abnormal class
        p_abn, conf, is_abn = max(a_abn, b_abn), float(lead[idx]), True
    else:
        idx = int(np.argmax(ens))
        p_abn = float(sum(ens[i] for i in ABNORMAL_IDX))
        conf, is_abn = float(ens[idx]), idx in ABNORMAL_IDX
    return {"class": CLASS_NAMES[idx], "confidence": conf, "is_abnormal": bool(is_abn),
            "abnormal_probability": p_abn, "models_disagree": bool(disagree),
            "a_abn": a_abn, "b_abn": b_abn}


# ---- plain-language result category (shown instead of a big percentage) -----------------
NORMAL_MAX = 0.20     # abnormal-cell probability below this, with both models agreeing -> "normal"
ABNORMAL_MIN = 0.50   # abnormal-cell probability at or above this -> "abnormal"


def result_category(p_abn, models_disagree):
    if p_abn >= ABNORMAL_MIN:
        return "abnormal"
    if p_abn < NORMAL_MAX and not models_disagree:
        return "normal"
    return "uncertain"


CATEGORY_TEXT = {
    "normal": ("No abnormal changes seen",
               "The cell in this image looks like a normal cell type. This is a screening result, not a "
               "diagnosis: one image can miss abnormal cells, so continue routine cervical screening as "
               "recommended by your healthcare provider and report any new symptoms promptly."),
    "abnormal": ("Abnormal cells found",
                 "The image shows features of abnormal cervical cells, which are often linked to HPV "
                 "infection. This is not a cancer diagnosis, but please consult a gynecologist soon for a "
                 "follow-up examination, which may include an HPV test, a repeat Pap test or a colposcopy."),
    "uncertain": ("Uncertain result - specialist review recommended",
                  "The image analysis could not reach a clear answer for this sample. Please consult a "
                  "gynecologist so that a specialist can review the sample and decide whether further "
                  "testing is needed."),
}
CATEGORY_COLOR = {"normal": (60, 150, 90), "abnormal": (190, 60, 60), "uncertain": (210, 150, 30)}


def tta_views(x):
    """The image plus its mirror, each turned 0/90/180/270 degrees (8 views, or 1 if USE_TTA is off)."""
    if not USE_TTA:
        return [x]
    views = []
    for k in range(4):
        r = np.rot90(x, k)
        views += [np.ascontiguousarray(r), np.ascontiguousarray(r[:, ::-1, :])]
    return views


def predict_both_tta(raw_single):
    """Average each model's class probabilities over the TTA views."""
    pa, pb = [], []
    for v in tta_views(raw_single):
        x = np.expand_dims(v, 0)
        pa.append(tflite_predict_single(interpreter_a, input_details_a, output_details_a,
                                        efficientnet_preprocess(x.copy())[0]))
        pb.append(tflite_predict_single(interpreter_b, input_details_b, output_details_b,
                                        densenet_preprocess(x.copy())[0]))
    return np.mean(pa, axis=0), np.mean(pb, axis=0)


@app.post("/predict-image")
async def predict_image(file: UploadFile = File(...)):
    image_bytes = await file.read()

    # 1) Gatekeeper: is this a Pap smear cytology image at all?
    gate_input = mobilenet_preprocess(preprocess_for_gatekeeper(image_bytes))
    gate_score = float(gatekeeper_model.predict(gate_input, verbose=0)[0][0])
    print(f"GATE SCORE: {gate_score:.4f} (accepted if < {GATE_MAX})")
    if gate_score >= GATE_MAX:
        return {
            "valid_image": False,
            "message": "This doesn't appear to be a Pap smear cell image. "
                       "CerviSense only supports Pap smear cytology images."
        }

    # 2) Ensemble prediction
    raw = preprocess_image(image_bytes)

    # 1b) "Pap smear ONLY" guard: does this image look like real Pap smear images?
    if GUARD_MEANS is not None:
        dist = pap_distance(preprocess_image(image_bytes, Image.BICUBIC))   # guard was calibrated on BICUBIC
        print(f"PAP DISTANCE: {dist:.1f} (accepted if <= {GUARD_THR:.1f})")
        if dist > GUARD_THR:
            return {
                "valid_image": False,
                "message": "This doesn't appear to be a Pap smear image. "
                           "CerviSense only analyses Pap smear cytology images."
            }

    pred_a, pred_b = predict_both_tta(raw[0])

    r = combine_predictions(pred_a, pred_b)
    print(f"P(abnormal): used={r['abnormal_probability']:.3f}  A={r['a_abn']:.3f}  B={r['b_abn']:.3f}  "
          f"disagree={r['models_disagree']}  class={r['class']} ({r['confidence']:.3f})")

    if r["models_disagree"] and DISAGREEMENT_MODE == "reject":
        return {
            "valid_image": False,
            "message": "The image analysis was inconclusive (the two models disagreed). "
                       "Please upload a clearer Pap smear image, or consult a specialist."
        }

    return {
        "valid_image": True,
        "class": r["class"],
        "confidence": r["confidence"],
        "is_abnormal": r["is_abnormal"],
        "abnormal_probability": r["abnormal_probability"],
        "models_disagree": r["models_disagree"],     # lets the Results page show a "specialist review" note later
        "category": result_category(r["abnormal_probability"], r["models_disagree"]),
    }


@app.post("/predict-symptoms")
async def predict_symptoms(data: dict):
    row = [data.get(feature, 0) for feature in symptom_features]
    proba = symptom_model.predict_proba([row])[0][1]  # probability of positive class
    is_high_risk = bool(proba >= symptom_threshold)
    return {
        "symptom_risk": float(proba),
        "symptom_risk_label": "high" if is_high_risk else "low",
        "symptom_threshold": float(symptom_threshold),
    }


@app.post("/fuse-risk")
async def fuse_risk(data: dict):
    image_confidence = data.get("image_confidence", 0)
    image_is_abnormal = data.get("image_is_abnormal", False)
    symptom_risk = data.get("symptom_risk", 0)
    p_abn = data.get("image_abnormal_probability")   # NEW (sent by Symptoms.jsx)

    if p_abn is not None:
        image_score = float(p_abn)          # correct: only abnormal-class probability counts as risk
    else:                                    # old behaviour, kept only as a fallback
        image_score = image_confidence if image_is_abnormal else (1 - image_confidence)

    final_risk = 0.8 * image_score + 0.2 * symptom_risk
    return {"final_risk_percent": round(final_risk * 100, 1)}


@app.get("/")
async def root():
    return {"status": "Cervical cancer detection API is running"}

MOCK_HOSPITALS_BENGALURU = [
    {"name": "Kidwai Memorial Institute of Oncology", "lat": 12.9591, "lng": 77.5988, "phone": "080-2660-3200", "address": "Dr M H Marigowda Rd, Bengaluru"},
    {"name": "St. John's Medical College Hospital", "lat": 12.9279, "lng": 77.6271, "phone": "080-2206-5000", "address": "Sarjapur Rd, Bengaluru"},
    {"name": "Manipal Hospital", "lat": 12.9581, "lng": 77.6484, "phone": "080-2502-4444", "address": "HAL Airport Rd, Bengaluru"},
]

MOCK_HOSPITALS_BENGALURU = [
    {"name": "Kidwai Memorial Institute of Oncology", "phone": "080-2660-3200", "address": "Dr M H Marigowda Rd, Bengaluru"},
    {"name": "Cytecare Cancer Hospital", "phone": "080-6822-6060", "address": "Sy No 60/2, Sadaramangala, Bengaluru"},
    {"name": "HCG Cancer Centre", "phone": "080-4020-4000", "address": "P Kalinga Rao Rd, Bengaluru"},
    {"name": "St. John's Medical College Hospital", "phone": "080-2206-5000", "address": "Sarjapur Rd, Bengaluru"},
    {"name": "Manipal Hospital", "phone": "080-2502-4444", "address": "HAL Airport Rd, Bengaluru"},
]


@app.get("/nearby-hospitals")
async def nearby_hospitals(lat: float, lng: float, radius_km: float = 10):
    radius_m = int(radius_km * 1000)

    # Search specifically for gynecology/oncology/women's health hospitals
    # by querying Overpass with relevant tags directly — much more precise
    # than fetching all hospitals and filtering after
    query = f"""
    [out:json][timeout:15];
    (
      node["amenity"="hospital"](around:{radius_m},{lat},{lng});
      node["amenity"="clinic"](around:{radius_m},{lat},{lng});
      node["healthcare"="hospital"](around:{radius_m},{lat},{lng});
    );
    out body 30;
    """

    # Keywords that make a hospital RELEVANT for cervical cancer screening
    RELEVANT_KEYWORDS = [
        "gynec", "gynaec", "oncol", "cancer", "women", "woman",
        "maternity", "obstetric", "reproduct", "cervic",
        "ladies", "female", "fertility", "kidwai", "hcg",
        "cytecare", "ms ramaiah", "manipal", "apollo",
        "narayana", "fortis", "columbia", "baptist",
    ]

    # Keywords that strongly suggest it is NOT relevant — filter these out
    IRRELEVANT_KEYWORDS = [
        "eye", "optic", "vision", "dental", "dent", "ortho",
        "bone", "skin", "derma", "hair", "neuro", "cardiac",
        "heart", "kidney", "renal", "child", "paediat", "pediatr",
        "ent", "ear", "nose", "throat", "gastro", "liver",
        "psychi", "mental", "ayurved", "homeo", "veterin",
        "animal", "pet ", "veterinary",
    ]

    def is_relevant(name: str) -> bool:
        name_lower = name.lower()
        # Immediately exclude if it matches an irrelevant keyword
        if any(kw in name_lower for kw in IRRELEVANT_KEYWORDS):
            return False
        # Include if it matches a relevant keyword
        if any(kw in name_lower for kw in RELEVANT_KEYWORDS):
            return True
        # For generic names (e.g. "City Hospital", "Government Hospital")
        # include them since they likely have gynecology departments
        generic_include = [
            "government", "govt", "general", "district", "medical college",
            "teaching", "public", "community", "primary health", "phc",
            "taluk", "hospital"
        ]
        if any(kw in name_lower for kw in generic_include):
            return True
        # Unknown — exclude to avoid noise
        return False

    try:
        response = requests.post(
            "https://overpass-api.de/api/interpreter",
            data={"data": query},
            headers={
                "User-Agent": "CerviSense-App/1.0 (cervical cancer screening tool)",
                "Accept": "application/json"
            },
            timeout=8
        )
        response.raise_for_status()
        data = response.json()

        hospitals = []
        seen_names = set()

        for el in data.get("elements", []):
            tags = el.get("tags", {})
            name = tags.get("name", "").strip()

            # Skip unnamed or duplicate entries
            if not name or name in seen_names:
                continue

            # Strictly filter by relevance
            if not is_relevant(name):
                continue

            seen_names.add(name)
            hospitals.append({
                "name": name,
                "lat": el.get("lat"),
                "lng": el.get("lon"),
                "phone": tags.get("phone", tags.get("contact:phone", "Not listed")),
                "address": tags.get("addr:street", tags.get("addr:full", "Address not listed")),
            })

        # Sort: named relevant ones first, then generic hospitals
        def relevance_score(h):
            name_lower = h["name"].lower()
            if any(kw in name_lower for kw in RELEVANT_KEYWORDS):
                return 0   # top priority
            return 1       # generic hospital

        hospitals.sort(key=relevance_score)

        # Cap at 8 results
        hospitals = hospitals[:8]

        if hospitals:
            return {"hospitals": hospitals, "source": "live"}

    except Exception as e:
        print(f"Overpass failed: {e}")

    # Fallback — only relevant hospitals
    return {"hospitals": MOCK_HOSPITALS_BENGALURU, "source": "fallback"}


from fpdf import FPDF
from fastapi.responses import FileResponse
from datetime import datetime
import os


from fpdf import FPDF
from fastapi.responses import FileResponse
from datetime import datetime
import os


class ReportPDF(FPDF):
    def header(self):
        self.set_fill_color(15, 98, 108)
        self.rect(0, 0, 210, 30, 'F')
        self.set_text_color(255, 255, 255)
        self.set_font("Helvetica", "B", 24)
        self.set_xy(0, 7)
        self.cell(210, 10, "CerviSense", align="C", ln=True)
        self.set_font("Helvetica", "", 10)
        self.set_xy(0, 18)
        self.cell(210, 6, "AI-Powered Cervical Cancer Screening Report", align="C", ln=True)
        self.ln(18)

    def footer(self):
        self.set_y(-18)
        self.set_draw_color(200, 200, 200)
        self.line(10, self.get_y(), 200, self.get_y())
        self.set_font("Helvetica", "I", 8)
        self.set_text_color(140, 140, 140)
        self.cell(0, 8, "CerviSense is a screening tool, not a diagnostic device. Consult a medical professional.", align="C")

    def section_title(self, text):
        self.ln(4)
        self.set_fill_color(230, 244, 244)
        self.set_text_color(15, 98, 108)
        self.set_font("Helvetica", "B", 13)
        self.cell(0, 9, f"  {text}", ln=True, fill=True)
        self.set_text_color(30, 30, 30)
        self.ln(2)

    def risk_bar(self, percent, r, g, b):
        x, y = self.get_x(), self.get_y()
        bar_width = 170
        self.set_fill_color(230, 230, 230)
        self.rect(x, y, bar_width, 8, 'F')
        self.set_fill_color(r, g, b)
        fill_width = bar_width * (percent / 100)
        self.rect(x, y, fill_width, 8, 'F')
        self.set_draw_color(180, 180, 180)
        self.rect(x, y, bar_width, 8)
        self.ln(12)


def risk_color(percent):
    if percent < 35:
        return (60, 150, 90)
    elif percent < 65:
        return (210, 150, 30)
    else:
        return (190, 60, 60)


def risk_label(percent):
    if percent < 35:
        return "Low"
    elif percent < 65:
        return "Moderate"
    else:
        return "High"


def next_steps_text(percent):
    if percent < 35:
        return ("Your combined screening result indicates a LOW likelihood of abnormal findings. "
                "Continue routine cervical screening as recommended by your healthcare provider "
                "(typically every 3-5 years depending on age and prior history). Maintain regular "
                "check-ups and report any new symptoms promptly.")
    elif percent < 65:
        return ("Your combined screening result indicates a MODERATE likelihood of abnormal findings. "
                "We recommend scheduling a follow-up appointment with a gynecologist within the next "
                "few weeks for a clinical examination, which may include a colposcopy or repeat Pap test "
                "to confirm these results.")
    else:
        return ("Your combined screening result indicates a HIGH likelihood of abnormal findings. "
                "We strongly recommend consulting a gynecologist or oncologist as soon as possible "
                "for a clinical evaluation, which may include a colposcopy, biopsy, or HPV DNA testing "
                "to confirm or rule out this screening result. Early evaluation significantly improves outcomes.")


@app.post("/generate-report")
async def generate_report(data: dict):
    pdf = ReportPDF()
    pdf.add_page()

    pdf.set_fill_color(255, 247, 230)
    pdf.set_text_color(150, 100, 20)
    pdf.set_font("Helvetica", "", 9)
    pdf.multi_cell(0, 6, "This report is generated by a screening / decision-support tool. It is NOT a medical diagnosis. Please consult a gynecologist or oncologist for clinical evaluation and confirmatory testing.", fill=True)
    pdf.ln(3)

    pdf.set_text_color(90, 90, 90)
    pdf.set_font("Helvetica", "", 9)
    pdf.cell(0, 6, f"Report generated: {datetime.now().strftime('%d %B %Y, %I:%M %p')}", ln=True)

    final_risk = data.get('final_risk_percent', 0)
    category = data.get('category')
    if category not in CATEGORY_TEXT:     # older frontend: fall back to the risk bands
        category = "normal" if final_risk < 35 else ("uncertain" if final_risk < 65 else "abnormal")
    title, _ = CATEGORY_TEXT[category]
    r, g, b = CATEGORY_COLOR[category]

    pdf.ln(3)
    pdf.set_fill_color(r, g, b)
    pdf.set_text_color(255, 255, 255)
    pdf.set_font("Helvetica", "B", 15)
    pdf.cell(0, 14, f"  Result: {title}", ln=True, fill=True)
    pdf.ln(3)
    pdf.set_text_color(60, 60, 60)
    pdf.set_font("Helvetica", "", 10)
    pdf.cell(0, 6, f"Combined screening score: {final_risk}% ({risk_label(final_risk)})", ln=True)
    pdf.set_font("Helvetica", "I", 9)
    pdf.set_text_color(120, 120, 120)
    pdf.multi_cell(0, 5, "The score combines the image analysis (80%) and risk factors (20%). "
                         "It is not the chance of having cancer.")
    pdf.set_text_color(30, 30, 30)

    pdf.section_title("Image Analysis Result")
    pdf.set_font("Helvetica", "", 11)
    pdf.cell(70, 8, "Predicted cell type:", border=0)
    pdf.set_font("Helvetica", "B", 11)
    pdf.cell(0, 8, f"{data.get('image_class', 'N/A')}", ln=True)
    pdf.set_font("Helvetica", "", 11)
    pdf.cell(70, 8, "Model confidence:", border=0)
    pdf.set_font("Helvetica", "B", 11)
    pdf.cell(0, 8, f"{round(data.get('image_confidence', 0) * 100, 1)}%", ln=True)
    pdf.set_font("Helvetica", "I", 9)
    pdf.set_text_color(120, 120, 120)
    pdf.cell(0, 6, "Ensemble of EfficientNetB0 + DenseNet121 (91.5% cell-type accuracy on 808 held-out test images)", ln=True)

    pdf.set_text_color(30, 30, 30)
    pdf.section_title("Symptom Risk Assessment")
    pdf.set_font("Helvetica", "", 11)
    pdf.cell(70, 8, "Risk factor score:", border=0)
    pdf.set_font("Helvetica", "B", 11)
    pdf.cell(0, 8, f"{round(data.get('symptom_risk', 0) * 100, 1)}%", ln=True)
    pdf.set_font("Helvetica", "I", 9)
    pdf.set_text_color(120, 120, 120)
    pdf.multi_cell(0, 6, "Based on 7 risk factors (age, number of pregnancies, smoking, hormonal contraceptives, IUD, STDs and HPV), scored by a gradient-boosted decision tree model (LightGBM) trained on the UCI Cervical Cancer Risk Factors dataset.")

    pdf.set_text_color(30, 30, 30)
    pdf.section_title("What This Means / Recommended Next Steps")
    pdf.set_font("Helvetica", "", 10.5)
    pdf.multi_cell(0, 6.5, CATEGORY_TEXT[category][1])

    pdf.section_title("Recommended Nearby Hospitals")
    hospitals = data.get("hospitals", [])
    if hospitals:
        for h in hospitals:
            pdf.set_font("Helvetica", "B", 10.5)
            pdf.cell(0, 7, f"{h.get('name', 'N/A')}", ln=True)
            pdf.set_font("Helvetica", "", 9.5)
            pdf.set_text_color(90, 90, 90)
            pdf.cell(0, 6, f"{h.get('phone', 'N/A')}   |   {h.get('address', 'N/A')}", ln=True)
            pdf.set_text_color(30, 30, 30)
            pdf.ln(2)
    else:
        pdf.set_font("Helvetica", "I", 10)
        pdf.cell(0, 8, "No hospital data available.", ln=True)


    os.makedirs("reports", exist_ok=True)
    filepath = "reports/screening_report.pdf"
    pdf.output(filepath)

    return FileResponse(filepath, media_type="application/pdf", filename="cervisense_screening_report.pdf")

LANGUAGE_CODES = {
    "hindi": "hi",
    "telugu": "te",
    "kannada": "kn",
    "tamil": "ta",
    "marathi": "mr",
    "english": "en"
}


_LANG_ALIASES = {
    "english": "en", "en": "en", "en-in": "en", "en-us": "en", "en-gb": "en",
    "hindi": "hi", "hi": "hi", "hi-in": "hi", "हिन्दी": "hi", "हिंदी": "hi",
    "kannada": "kn", "kn": "kn", "kn-in": "kn", "ಕನ್ನಡ": "kn",
    "telugu": "te", "te": "te", "te-in": "te", "తెలుగు": "te",
    "tamil": "ta", "ta": "ta", "ta-in": "ta", "தமிழ்": "ta",
    "marathi": "mr", "mr": "mr", "mr-in": "mr", "मराठी": "mr",
}
_MYMEMORY_CODES = {"hi": "hi-IN", "kn": "kn-IN", "te": "te-IN", "ta": "ta-IN", "mr": "mr-IN"}


def _lang_code(language, text):
    # Accept 'Kannada', 'ಕನ್ನಡ', 'kn', 'kn-IN' ...; if unknown, guess from the script of the text.
    code = _LANG_ALIASES.get(str(language or "").strip().lower())
    if code:
        return code
    for lo, hi_, c in ((0x0C80, 0x0CFF, "kn"), (0x0C00, 0x0C7F, "te"), (0x0B80, 0x0BFF, "ta"), (0x0900, 0x097F, "auto")):
        if any(lo <= ord(ch) <= hi_ for ch in text or ""):
            return c
    return "en"

@app.post("/translate-symptoms")
async def translate_symptoms(data: dict):
    text = data.get("text", "")
    language = data.get("language", "english").lower()
    lang_code = _lang_code(language, text)

    if lang_code == "en":
        return {"translated_text": text, "original_language": language, "translator": "none"}

    import asyncio
    errors = []
    for attempt in range(2):                       # 1) Google, twice
        try:
            translated = GoogleTranslator(source=lang_code, target="en").translate(text)
            if translated and translated.strip() != text.strip():
                return {"translated_text": translated, "original_language": language, "translator": "google"}
            errors.append("google: returned the text unchanged")
        except Exception as e:
            errors.append(f"google: {e}")
        await asyncio.sleep(1.5)
    try:                                           # 2) MyMemory, a second free service
        from deep_translator import MyMemoryTranslator
        src = _MYMEMORY_CODES.get(lang_code, lang_code)
        translated = MyMemoryTranslator(source=src, target="en-GB").translate(text)
        if translated and translated.strip() != text.strip() and "MYMEMORY WARNING" not in translated.upper():
            return {"translated_text": translated, "original_language": language, "translator": "mymemory"}
        errors.append("mymemory: no usable translation")
    except Exception as e:
        errors.append(f"mymemory: {e}")
    print("TRANSLATION FAILED -> offline keyword parser will be used:", " | ".join(errors))
    return {"translated_text": text, "original_language": language, "translator": "none",
            "error": "Online translation is unavailable right now; the text will be read directly. "
                     + " | ".join(errors)}
def make_gradcam_heatmap(img_array, model, last_conv_layer_name="top_conv"):
    base_model = model.get_layer("efficientnetb0")
    grad_model = tf.keras.models.Model(
        base_model.input,
        [base_model.get_layer(last_conv_layer_name).output, base_model.output]
    )
    with tf.GradientTape() as tape:
        conv_output, base_output = grad_model(img_array)
        x = base_output
        for layer in model.layers[1:]:
            x = layer(x)
        preds = x
        pred_index = tf.argmax(preds[0])
        class_channel = preds[:, pred_index]

    grads = tape.gradient(class_channel, conv_output)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    conv_output = conv_output[0]
    heatmap = conv_output @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)
    heatmap = tf.maximum(heatmap, 0) / tf.math.reduce_max(heatmap)
    return heatmap.numpy()


def make_pure_heatmap_pil(heatmap, size):
    heatmap_resized = np.uint8(255 * heatmap)
    jet = matplotlib.colormaps["jet"]
    jet_colors = jet(np.arange(256))[:, :3]
    jet_heatmap = jet_colors[heatmap_resized]
    jet_heatmap_img = Image.fromarray(np.uint8(jet_heatmap * 255)).resize(size)
    return jet_heatmap_img


def overlay_heatmap_pil(original_img_pil, heatmap, alpha=0.4):
    jet_heatmap_img = make_pure_heatmap_pil(heatmap, original_img_pil.size)
    jet_heatmap_arr = np.array(jet_heatmap_img, dtype=np.float32)
    orig_arr = np.array(original_img_pil.convert("RGB"), dtype=np.float32)
    superimposed = jet_heatmap_arr * alpha + orig_arr
    superimposed = np.clip(superimposed, 0, 255).astype(np.uint8)
    return Image.fromarray(superimposed)


def image_to_base64(img_pil):
    buffered = io.BytesIO()
    img_pil.save(buffered, format="PNG")
    return f"data:image/png;base64,{base64.b64encode(buffered.getvalue()).decode('utf-8')}"


@app.post("/gradcam")
async def gradcam(file: UploadFile = File(...)):
    image_bytes = await file.read()
    img_pil = Image.open(io.BytesIO(image_bytes)).convert("RGB").resize((IMG_SIZE, IMG_SIZE))  # smooth, for display
    img_array = preprocess_image(image_bytes)   # NEAREST: exactly what the model sees
    img_preprocessed = efficientnet_preprocess(img_array.copy())

    heatmap = make_gradcam_heatmap(img_preprocessed, gradcam_model)

    overlay_img = overlay_heatmap_pil(img_pil, heatmap)
    pure_heatmap_img = make_pure_heatmap_pil(heatmap, img_pil.size)

    return {
        "overlay_image": image_to_base64(overlay_img),
        "heatmap_image": image_to_base64(pure_heatmap_img)
    }


# ---------------- voice symptom extraction ----------------
import re as _re

def _parse_symptoms(text: str) -> dict:
    t = _words_to_digits(text.lower())

    def mentioned_positive(patterns):
        neg_prefixes = r"(no|not|don't|do not|never|haven't|have not|without|non)"
        for p in patterns:
            if _re.search(rf"{neg_prefixes}\s+\w*\s*{p}", t):
                return False
            if _re.search(p, t):
                return True
        return None

    # ── age ──────────────────────────────────────────────────────────────────
    age = None
    age_match = _re.search(
        r"(?:i am|i'm|aged?|age is|my age is|age:?)\s*(\d{1,3})"
        r"|(\d{1,3})\s*(?:years? old|yr old|yrs old|year old)", t
    )
    if age_match:
        raw = age_match.group(1) or age_match.group(2)
        val = int(raw)
        if 5 <= val <= 120:
            age = val

    # ── pregnancies ──────────────────────────────────────────────────────────
    pregnancies = None
    # never reuse the number that was already read as the age ("age 34 pregnancies 2")
    used = age_match.span() if (age_match and age is not None) else (-1, -1)

    def _free(m):
        return not (used[0] <= m.start(1) < used[1])

    for pattern in (
        r"(?:pregnan\w*|children|child|kids|kid|babies|deliveries)\s*(?:is|are|=|:|-)?\s*(\d{1,2})\b",
        r"\b(\d{1,2})\s*(?:pregnancies|pregnancy|times pregnant|children|child|kids|kid|babies|baby|deliveries)",
    ):
        for m in _re.finditer(pattern, t):
            if _free(m):
                pregnancies = int(m.group(1))
                break
        if pregnancies is not None:
            break
    if pregnancies is None and _re.search(
            r"(?:no|zero|never)\s*(?:pregnancies|pregnancy|children|kids)"
            r"|never\s+(?:been\s+)?pregnant|not\s+pregnant|no\s+pregnanc", t):
        pregnancies = 0

    # ── smokes ───────────────────────────────────────────────────────────────
    smokes = mentioned_positive([r"smok", r"cigarette", r"tobacco", r"bidi", r"hookah"])

    # ── hormonal contraceptives ───────────────────────────────────────────────
    hormonal_contraceptives = mentioned_positive([
        r"pill", r"oral contraceptive", r"hormonal contraceptive",
        r"contraceptive pill", r"depo", r"injection contraceptive",
        r"contraceptive injection", r"implant", r"nexplanon", r"patch",
        r"nuva\s*ring",
    ])
    if hormonal_contraceptives and _re.search(r"\biud\b|\bcopper\b|\bintrauterine\b", t):
        if not _re.search(r"pill|injection|implant|patch|hormonal", t):
            hormonal_contraceptives = None

    # ── IUD ──────────────────────────────────────────────────────────────────
    iud = mentioned_positive([
        r"\biud\b", r"intrauterine device", r"copper\s*(?:t|device|coil)",
        r"mirena", r"kyleena", r"liletta", r"paragard", r"coil"
    ])

    # ── STDs ─────────────────────────────────────────────────────────────────
    stds = mentioned_positive([
        r"\bstd\b", r"\bsti\b", r"sexually transmitted",
        r"chlamydia", r"gonorrh", r"syphilis", r"herpes",
        r"trichomona", r"bacterial vaginosis", r"\bbv\b",
        r"genital wart", r"pelvic inflammatory", r"\bpid\b"
    ])

    # ── HPV ──────────────────────────────────────────────────────────────────
    hpv = mentioned_positive([
        r"\bhpv\b", r"human papilloma", r"genital wart",
        r"cervical dysplasia", r"abnormal pap"
    ])
    if hpv is True and stds is None:
        stds = True

    # ── unmapped ──────────────────────────────────────────────────────────────
    UNMAPPED_PATTERNS = [
        (r"back\s*pain|backache", "back pain"),
        (r"pelvic\s*pain|lower\s*abdom", "pelvic or lower abdominal pain"),
        (r"bleed|spotting|irregular\s*period|heavy\s*period", "unusual bleeding or period issues"),
        (r"discharg", "vaginal discharge"),
        (r"itching|itchy", "itching"),
        (r"burning\s*(?:sensation|urin|when)", "burning sensation"),
        (r"fever|temperature", "fever"),
        (r"fatigue|tired|weakness", "fatigue or weakness"),
        (r"nausea|vomit", "nausea or vomiting"),
        (r"dizziness|dizzy|lightheaded", "dizziness"),
        (r"weight\s*loss|losing\s*weight", "unexplained weight loss"),
        (r"painful\s*(?:sex|intercourse)|dyspareunia", "painful intercourse"),
        (r"frequent\s*urinat|pain\s*(?:while|when|during)\s*urinat", "urinary symptoms"),
        (r"lump|swelling|mass", "lump or swelling"),
        (r"rash", "skin rash"),
    ]
    unmapped = []
    for pattern, label in UNMAPPED_PATTERNS:
        if _re.search(pattern, t):
            unmapped.append(label)

    return {
        "age": age,
        "pregnancies": pregnancies,
        "smokes": smokes,
        "hormonal_contraceptives": hormonal_contraceptives,
        "iud": iud,
        "stds": stds,
        "hpv": hpv,
        "unmapped": unmapped,
    }


# ---------------- fallback parser for text that was NOT translated (Indian scripts) ----------------
import re as _re2
import unicodedata as _ud

_NUM_WORDS_EN = {"zero":0,"no":None,"one":1,"two":2,"three":3,"four":4,"five":5,"six":6,"seven":7,"eight":8,
    "nine":9,"ten":10,"eleven":11,"twelve":12,"thirteen":13,"fourteen":14,"fifteen":15,"sixteen":16,
    "seventeen":17,"eighteen":18,"nineteen":19}
_TENS_EN = {"twenty":20,"thirty":30,"forty":40,"fifty":50,"sixty":60,"seventy":70,"eighty":80,"ninety":90}


def _words_to_digits(t: str) -> str:
    """'thirty five' -> '35', 'two children' -> '2 children' (English text only)."""
    def tens(m):
        return str(_TENS_EN[m.group(1)] + (_NUM_WORDS_EN.get(m.group(2)) or 0 if m.group(2) else 0))
    t = _re2.sub(r"\b(" + "|".join(_TENS_EN) + r")(?:[\s-]+(one|two|three|four|five|six|seven|eight|nine))?\b", tens, t)
    for w, n in _NUM_WORDS_EN.items():
        if n is not None:
            t = _re2.sub(rf"\b{w}\b", str(n), t)
    return t


def _native_digits(s: str) -> str:
    """Kannada/Devanagari/Telugu/Tamil digits -> 0-9."""
    return "".join(str(_ud.digit(c)) if c.isdigit() and not c.isascii() else c for c in s)


# keywords per field in Kannada, Hindi, Marathi, Telugu and Tamil (plus common English loan words)
_NATIVE = {
    "age":        ["ವರ್ಷ", "ವಯಸ್ಸು", "ವಯಸ್", "साल", "वर्ष", "उम्र", "उमर", "वय", "వయస్సు", "సంవత్సర", "ஏళ్ళ", "வயது", "வயசு"],
    "children":   ["ಮಕ್ಕಳ", "ಮಗು", "ಮಗ", "ಹೆರಿಗೆ", "ಗರ್ಭ", "बच्च", "गर्भ", "प्रसव", "मुले", "मुलं", "मूल", "పిల్ల", "గర్భ", "ప్రసవ",
                   "குழந்தை", "கர்ப்ப", "பிரசவ"],
    "smokes":     ["ಧೂಮಪಾನ", "ಸಿಗರೇಟ್", "ಬೀಡಿ", "ತಂಬಾಕು", "धूम्रपान", "सिगरेट", "बीड़ी", "बीडी", "तंबाकू", "तम्बाकू",
                   "ధూమపాన", "సిగరెట్", "బీడీ", "పొగ", "புகை", "சிகரெட்", "பீடி"],
    "hormonal_contraceptives": ["ಗರ್ಭನಿರೋಧಕ", "ಮಾತ್ರೆ", "गर्भनिरोधक", "गोली", "गोळ्या", "गोळी", "గర్భనిరోధక", "మాత్ర",
                   "கருத்தடை", "மாத்திரை"],
    "iud":        ["ಕಾಪರ್", "ಐಯುಡಿ", "कॉपर", "आईयूडी", "కాపర్", "காப்பர்", "iud", "copper"],
    "stds":       ["ಲೈಂಗಿಕ ಸೋಂಕು", "ಲೈಂಗಿಕವಾಗಿ ಹರಡುವ", "ಲೈಂಗಿಕ ರೋಗ", "यौन रोग", "यौन संचारित", "यौन संक्रमण",
                   "लैंगिक", "లైంగిక", "பால்வினை", "std", "sti"],
    "hpv":        ["ಎಚ್‌ಪಿವಿ", "ಎಚ್ಪಿವಿ", "एचपीवी", "హెచ్‌పీవీ", "హెచ్పీవీ", "எச்பிவி", "hpv"],
}
# a contraceptive pill is hormonal; avoid counting every "ಮಾತ್ರೆ/गोली" (any tablet) unless contraception is mentioned
_PILL_ONLY = {"ಮಾತ್ರೆ", "गोली", "गोळ्या", "गोळी", "మాత్ర", "மாத்திரை"}
_CONTRA = ["ಗರ್ಭನಿರೋಧಕ", "गर्भनिरोधक", "గర్భనిరోధక", "கருத்தடை", "contracept"]

_NEG = ["ಇಲ್ಲ", "ಮಾಡುವುದಿಲ್ಲ", "ಮಾಡಲ್ಲ", "ಮಾಡೋದಿಲ್ಲ", "नहीं", "नही", "नाही",
        "లేదు", "లేవు", "చేయను", "చెయ్యను", "இல்லை", "கிடையாது", "மாட்டேன்", "இல்லாத", "பதில்லை"]
_NEG_WORDS = {"न", "ना", "no", "not", "never"}   # short words: only as whole words

_NATIVE_NUM = {  # small number words (enough for children / pregnancies)
    "ಒಂದು": 1, "ಒಬ್ಬ": 1, "ಎರಡು": 2, "ಇಬ್ಬರು": 2, "ಮೂರು": 3, "ಮೂವರು": 3, "ನಾಲ್ಕು": 4, "ನಾಲ್ವರು": 4, "ಐದು": 5,
    "एक": 1, "दो": 2, "तीन": 3, "चार": 4, "पांच": 5, "पाँच": 5, "दोन": 2,
    "ఒక": 1, "ఇద్దరు": 2, "రెండు": 2, "ముగ్గురు": 3, "మూడు": 3, "నలుగురు": 4,
    "ஒரு": 1, "இரண்டு": 2, "மூன்று": 3, "நான்கு": 4,
}

_INDIC = _re2.compile(r"[ऀ-෿]")


def has_indic(text: str) -> bool:
    return bool(_INDIC.search(text or ""))


def _parse_native(text: str) -> dict:
    """Keyword parser used when the text is still in an Indian language (translation failed)."""
    t = _native_digits(text).lower()
    clauses = [c.strip() for c in _re2.split(r"[,.;।!?\n]|\s(?:ಮತ್ತು|और|आणि|మరియు|மற்றும்|and)\s", t) if c.strip()]
    out = {k: None for k in ("age", "pregnancies", "smokes", "hormonal_contraceptives", "iud", "stds", "hpv")}

    def number_in(c):
        m = _re2.search(r"\d{1,3}", c)
        if m:
            return int(m.group())
        for w, n in _NATIVE_NUM.items():
            if w in c:
                return n
        return None

    for c in clauses:
        neg = any(n in c for n in _NEG) or bool(_NEG_WORDS & set(c.split()))
        if out["age"] is None and any(k in c for k in _NATIVE["age"]):
            n = number_in(c)
            if n is not None and 5 <= n <= 120:
                out["age"] = n
                c = c.replace(str(n), " ", 1)   # do not reuse the age number below
        if out["pregnancies"] is None and any(k in c for k in _NATIVE["children"]):
            n = number_in(c)
            out["pregnancies"] = 0 if neg and n is None else n
        for field in ("smokes", "iud", "stds", "hpv"):
            if out[field] is None and any(k in c for k in _NATIVE[field]):
                out[field] = not neg
        if out["hormonal_contraceptives"] is None:
            hits = [k for k in _NATIVE["hormonal_contraceptives"] if k in c]
            if hits and (any(k not in _PILL_ONLY for k in hits) or any(x in t for x in _CONTRA)):
                out["hormonal_contraceptives"] = not neg
    if out["hpv"] and out["stds"] is None:
        out["stds"] = True
    return out


@app.post("/extract-symptoms")
async def extract_symptoms(data: dict):
    """
    Parses English-translated voice transcript into the 7 structured symptom
    fields using rule-based pattern matching. No external API needed.
    """
    text = data.get("text", "").strip()
    if not text:
        return {
            "age": None, "pregnancies": None,
            "smokes": None, "hormonal_contraceptives": None,
            "iud": None, "stds": None, "hpv": None,
            "unmapped": []
        }
    result = _parse_symptoms(text)
    if has_indic(text):                     # translation failed: read the original language directly
        native = _parse_native(text)
        for k, v in native.items():
            if result.get(k) is None:
                result[k] = v
    return result
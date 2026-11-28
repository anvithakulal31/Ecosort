import base64
import io
import json
import os
import time
from pathlib import Path

import requests
from PIL import Image, ImageOps, ImageStat

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "waste_classifier.keras"
CLASS_PATH = BASE_DIR / "class_names.json"
MODELS_CACHE = BASE_DIR / "models_cache"

# Optional local TensorFlow (available locally in ai_env, omitted on Vercel to stay under 500 MB)
HAS_LOCAL_TF = False
np = None
tf = None
if not os.environ.get("VERCEL"):
    try:
        MODELS_CACHE.mkdir(parents=True, exist_ok=True)
        os.environ.setdefault("KERAS_HOME", str(MODELS_CACHE))
        import numpy as np
        import tensorflow as tf
        HAS_LOCAL_TF = True
    except ImportError:
        np = None
        tf = None
        HAS_LOCAL_TF = False


class InferenceNotConfiguredError(RuntimeError):
    """Raised when serverless runtime has no local TensorFlow and no external AI endpoint configured."""


_waste_model = None
_waste_class_names = None
_imagenet_model = None

IMAGENET_WASTE_MAP = {
    # Electronic waste (E-waste)
    "cellular_telephone": ("Electronic waste", "Smartphone / Mobile Phone"),
    "ipod": ("Electronic waste", "Portable Media Player"),
    "laptop": ("Electronic waste", "Laptop Computer"),
    "notebook": ("Electronic waste", "Notebook / Laptop"),
    "desktop_computer": ("Electronic waste", "Desktop Computer"),
    "monitor": ("Electronic waste", "Computer Monitor"),
    "screen": ("Electronic waste", "Display Screen"),
    "crt_screen": ("Electronic waste", "CRT Monitor / Screen"),
    "computer_keyboard": ("Electronic waste", "Computer Keyboard"),
    "mouse": ("Electronic waste", "Computer Mouse"),
    "printer": ("Electronic waste", "Printer"),
    "photocopier": ("Electronic waste", "Photocopier"),
    "modem": ("Electronic waste", "Modem / Router"),
    "hard_disc": ("Electronic waste", "Hard Drive"),
    "joystick": ("Electronic waste", "Game Controller / Joystick"),
    "remote_control": ("Electronic waste", "Remote Control"),
    "television": ("Electronic waste", "Television Set"),
    "radio": ("Electronic waste", "Radio Receiver"),
    "tape_player": ("Electronic waste", "Audio / Tape Player"),
    "cassette_player": ("Electronic waste", "Cassette Player"),
    "cd_player": ("Electronic waste", "CD Player"),
    "loudspeaker": ("Electronic waste", "Speaker"),
    "microphone": ("Electronic waste", "Microphone"),
    "digital_watch": ("Electronic waste", "Smart / Digital Watch"),
    "digital_clock": ("Electronic waste", "Digital Clock"),
    "reflex_camera": ("Electronic waste", "Digital / SLR Camera"),
    "polaroid_camera": ("Electronic waste", "Camera"),
    "projector": ("Electronic waste", "Projector"),
    "hair_dryer": ("Electronic waste", "Hair Dryer"),
    "toaster": ("Electronic waste", "Electric Toaster"),
    "microwave": ("Electronic waste", "Microwave Oven"),
    "electric_fan": ("Electronic waste", "Electric Fan"),
    "vacuum": ("Electronic waste", "Vacuum Cleaner"),
    "iron": ("Electronic waste", "Electric Iron"),
    "power_drill": ("Electronic waste", "Power Drill"),
    "espresso_maker": ("Electronic waste", "Coffee / Espresso Machine"),
    "hand-held_computer": ("Electronic waste", "Handheld / Tablet Device"),
    "web_site": ("Electronic waste", "Monitor / Screen Display"),
    "oscilloscope": ("Electronic waste", "Electronic Test Instrument"),

    # Hazardous waste
    "syringe": ("Hazardous waste", "Medical Syringe"),
    "lighter": ("Hazardous waste", "Gas Lighter"),
    "matchstick": ("Hazardous waste", "Matchsticks / Igniter"),
    "oil_filter": ("Hazardous waste", "Used Oil Filter"),
    "gas_mask": ("Hazardous waste", "Protective Mask / Filter"),
    "medicine_chest": ("Hazardous waste", "Medical / Chemical Kit"),
    "spotlight": ("Hazardous waste", "Halogen / CFL Bulb Fixture"),
    "table_lamp": ("Hazardous waste", "Lamp / Bulb Unit"),

    # Organic waste
    "banana": ("Organic waste", "Banana / Peel"),
    "orange": ("Organic waste", "Orange / Citrus Peel"),
    "lemon": ("Organic waste", "Lemon / Citrus"),
    "granny_smith": ("Organic waste", "Apple / Core"),
    "fig": ("Organic waste", "Fig / Fruit Scrap"),
    "pineapple": ("Organic waste", "Pineapple"),
    "strawberry": ("Organic waste", "Strawberry / Berry"),
    "pomegranate": ("Organic waste", "Pomegranate"),
    "custard_apple": ("Organic waste", "Custard Apple"),
    "jackfruit": ("Organic waste", "Jackfruit"),
    "broccoli": ("Organic waste", "Broccoli"),
    "cauliflower": ("Organic waste", "Cauliflower"),
    "zucchini": ("Organic waste", "Zucchini"),
    "cucumber": ("Organic waste", "Cucumber"),
    "bell_pepper": ("Organic waste", "Bell Pepper"),
    "mushroom": ("Organic waste", "Mushroom"),
    "corn": ("Organic waste", "Corn / Husk"),
    "head_cabbage": ("Organic waste", "Cabbage"),
    "artichoke": ("Organic waste", "Artichoke"),
    "butternut_squash": ("Organic waste", "Squash"),
    "acorn_squash": ("Organic waste", "Acorn Squash"),
    "spaghetti_squash": ("Organic waste", "Squash"),
    "mashed_potato": ("Organic waste", "Food Leftovers"),
    "pizza": ("Organic waste", "Food Waste (Pizza)"),
    "cheeseburger": ("Organic waste", "Food Waste (Burger)"),
    "hotdog": ("Organic waste", "Food Waste"),
    "burrito": ("Organic waste", "Food Waste"),
    "bagel": ("Organic waste", "Bakery / Bread Scrap"),
    "pretzel": ("Organic waste", "Bakery Scrap"),
    "guacamole": ("Organic waste", "Organic Food Scrap"),
    "meat_loaf": ("Organic waste", "Food Leftovers"),
    "french_loaf": ("Organic waste", "Bread / Bakery Scrap"),
    "ice_cream": ("Organic waste", "Food Waste"),
    "eggnog": ("Organic waste", "Organic Liquid / Dairy"),
    "espresso": ("Organic waste", "Coffee Grounds / Waste"),

    # Biodegradable waste
    "wooden_spoon": ("Biodegradable waste", "Wooden Spoon / Cutlery"),
    "chopping_board": ("Biodegradable waste", "Wooden Board"),
    "corkscrew": ("Metal waste", "Metal Corkscrew"),
    "wine_cork": ("Biodegradable waste", "Natural Cork"),
    "hay": ("Biodegradable waste", "Dry Plant / Straw Matter"),
    "acorn": ("Biodegradable waste", "Natural Seed / Garden Waste"),
    "ear": ("Biodegradable waste", "Plant Husk / Corn Ear"),
    "broom": ("Biodegradable waste", "Natural Fiber Broom"),
    "basket": ("Biodegradable waste", "Woven Natural Basket"),
    "toilet_tissue": ("Biodegradable waste", "Tissue / Paper Wipe"),
    "paper_towel": ("Biodegradable waste", "Paper Towel"),

    # Plastic waste
    "water_bottle": ("Plastic waste", "Plastic Water Bottle"),
    "pop_bottle": ("Plastic waste", "Beverage Bottle"),
    "pill_bottle": ("Plastic waste", "Plastic Medicine Bottle"),
    "soap_dispenser": ("Plastic waste", "Plastic Dispenser Bottle"),
    "lotion": ("Plastic waste", "Plastic Lotion Bottle"),
    "sunscreen": ("Plastic waste", "Plastic Sunscreen Tube"),
    "bucket": ("Plastic waste", "Plastic Bucket / Pail"),
    "tub": ("Plastic waste", "Plastic Tub / Container"),
    "shopping_basket": ("Plastic waste", "Plastic Basket"),
    "crate": ("Plastic waste", "Plastic / Packaging Crate"),
    "sunglasses": ("Plastic waste", "Plastic Frame Sunglasses"),
    "toothbrush": ("Plastic waste", "Plastic Toothbrush"),
    "ballpoint": ("Plastic waste", "Plastic Ballpoint Pen"),
    "rule": ("Plastic waste", "Plastic Ruler"),
    "plastic_bag": ("Plastic waste", "Plastic Carry Bag"),
    "washbasin": ("Plastic waste", "Plastic Basin"),

    # Glass waste
    "wine_bottle": ("Glass waste", "Glass Wine Bottle"),
    "beer_bottle": ("Glass waste", "Glass Beer Bottle"),
    "beer_glass": ("Glass waste", "Glass Tumbler / Pint"),
    "goblet": ("Glass waste", "Glass Goblet"),
    "vase": ("Glass waste", "Glass Vase"),
    "beaker": ("Glass waste", "Glass Beaker / Jar"),
    "perfume": ("Glass waste", "Glass Perfume Bottle"),
    "hourglass": ("Glass waste", "Glass Hourglass"),
    "pitcher": ("Glass waste", "Glass Pitcher / Carafe"),
    "saltshaker": ("Glass waste", "Glass Jar / Shaker"),
    "cocktail_shaker": ("Metal waste", "Metal / Glass Shaker"),

    # Metal waste
    "tin_can": ("Metal waste", "Metal Tin Can"),
    "ashcan": ("Metal waste", "Metal Bin / Canister"),
    "frying_pan": ("Metal waste", "Metal Frying Pan"),
    "wok": ("Metal waste", "Metal Wok"),
    "saucepan": ("Metal waste", "Metal Saucepan"),
    "kettle": ("Metal waste", "Metal Kettle"),
    "teapot": ("Metal waste", "Metal / Ceramic Teapot"),
    "ladle": ("Metal waste", "Metal Ladle"),
    "spatula": ("Metal waste", "Metal Spatula"),
    "scissors": ("Metal waste", "Metal Scissors"),
    "screwdriver": ("Metal waste", "Metal Tool / Screwdriver"),
    "hammer": ("Metal waste", "Metal Hammer"),
    "padlock": ("Metal waste", "Metal Padlock"),
    "chain": ("Metal waste", "Metal Chain"),
    "nail": ("Metal waste", "Metal Nails / Hardware"),
    "screw": ("Metal waste", "Metal Screws / Hardware"),
    "milk_can": ("Metal waste", "Metal Milk Can"),
    "barrel": ("Metal waste", "Metal / Storage Drum"),
    "can_opener": ("Metal waste", "Metal Can Opener"),
    "safety_pin": ("Metal waste", "Metal Pin"),

    # Paper waste
    "carton": ("Paper waste", "Cardboard Carton / Box"),
    "envelope": ("Paper waste", "Paper Envelope"),
    "book_jacket": ("Paper waste", "Paper Book / Cover"),
    "comic_book": ("Paper waste", "Paper Magazine / Book"),
    "menu": ("Paper waste", "Paper Menu / Sheet"),
    "packet": ("Paper waste", "Paper Packet / Box"),
    "binder": ("Paper waste", "Cardboard / Office Binder"),
    "crossword_puzzle": ("Paper waste", "Newspaper / Paper"),
    "origami": ("Paper waste", "Folded Paper"),

    # Non-recyclable waste
    "rubber_eraser": ("Non-recyclable waste", "Rubber Eraser"),
    "balloon": ("Non-recyclable waste", "Latex Balloon"),
    "diaper": ("Non-recyclable waste", "Sanitary / Diaper Waste"),
    "running_shoe": ("Non-recyclable waste", "Worn Footwear"),
    "sandal": ("Non-recyclable waste", "Worn Sandal"),
    "umbrella": ("Non-recyclable waste", "Broken Umbrella"),
    "shower_curtain": ("Non-recyclable waste", "Plastic Film / Curtain"),
}

TRASHNET_TO_CATEGORY = {
    "cardboard": ("Paper waste", "Cardboard Box / Packaging"),
    "paper": ("Paper waste", "Paper Sheet / Document"),
    "plastic": ("Plastic waste", "Plastic Bottle / Container"),
    "metal": ("Metal waste", "Metal Can / Scrap"),
    "glass": ("Glass waste", "Glass Bottle / Jar"),
    "trash": ("Non-recyclable waste", "Mixed General Trash"),
}

ALL_TEN_CATEGORIES = [
    "Biodegradable waste",
    "Organic waste",
    "Recyclable waste",
    "Plastic waste",
    "Paper waste",
    "Metal waste",
    "Glass waste",
    "Electronic waste",
    "Hazardous waste",
    "Non-recyclable waste",
]

CONFIDENCE_THRESHOLD = 58.0


def load_models():
    """Load local Keras models if TensorFlow and local model files exist."""
    global _waste_model, _waste_class_names, _imagenet_model

    if not HAS_LOCAL_TF or not MODEL_PATH.exists():
        return None, None, None

    if _waste_model is None:
        _waste_model = tf.keras.models.load_model(MODEL_PATH)
        with open(CLASS_PATH, "r", encoding="utf-8") as f:
            _waste_class_names = json.load(f)

    if _imagenet_model is None:
        _imagenet_model = tf.keras.applications.MobileNetV2(
            weights="imagenet",
            include_top=True,
        )

    return _waste_model, _waste_class_names, _imagenet_model


def _friendly_label(raw_label: str) -> str:
    return raw_label.replace("_", " ").title()


def _remote_inference_service(image_path: Path):
    """Call external hosted inference microservice (ECOSORT_INFERENCE_URL) if configured."""
    url = os.environ.get("ECOSORT_INFERENCE_URL", "").strip()
    if not url:
        return None

    headers = {}
    token = os.environ.get("ECOSORT_INFERENCE_TOKEN", "").strip()
    if token:
        headers["Authorization"] = f"Bearer {token}"

    with open(image_path, "rb") as f:
        resp = requests.post(
            url.rstrip("/") + ("/classify" if not url.rstrip("/").endswith("/classify") else ""),
            files={"image": (image_path.name, f, "application/octet-stream")},
            headers=headers,
            timeout=25,
        )
    resp.raise_for_status()
    data = resp.json()
    if data.get("category") in ALL_TEN_CATEGORIES:
        data.setdefault("model_source", "Remote EcoSort Keras Inference API")
        return data
    return None


def _prepare_gemini_image_b64(image_path: Path) -> tuple[str, str]:
    """Downscale and JPEG-compress image in memory for fast vision API inference."""
    with Image.open(image_path) as img:
        img = ImageOps.exif_transpose(img).convert("RGB")
        img.thumbnail((512, 512), Image.Resampling.BILINEAR)
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=80, optimize=True)
        return "image/jpeg", base64.b64encode(buf.getvalue()).decode("ascii")


def _gemini_vision_classify(image_path: Path):
    """Classify via Gemini Vision REST API (GEMINI_API_KEY) — zero Lambda size overhead."""
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        return None

    mime, b64 = _prepare_gemini_image_b64(image_path)
    prompt = (
        "Identify the primary waste item in this image and classify it into EXACTLY ONE of these categories: "
        + ", ".join(ALL_TEN_CATEGORIES)
        + ". If the image is blank, too blurry, or does not clearly depict a waste item, set uncertain=true and confidence below 50. "
        "Respond ONLY as valid JSON with keys: detected_item (short item name), "
        "category (exact match from list), confidence (number 0-100), uncertain (boolean), "
        "top_candidates (array of up to 3 objects with category and score)."
    )
    primary_model = os.environ.get("GEMINI_MODEL", "").strip() or "gemini-3.8-flash"
    candidate_models = []
    for m in (primary_model, "gemini-flash-latest", "gemini-flash-lite-latest"):
        if m not in candidate_models:
            candidate_models.append(m)

    payload = {
        "contents": [
            {
                "parts": [
                    {"text": prompt},
                    {"inline_data": {"mime_type": mime, "data": b64}},
                ]
            }
        ],
        "generationConfig": {"responseMimeType": "application/json"},
    }

    resp = None
    last_exc = None
    used_model = primary_model
    for model_name in candidate_models:
        used_model = model_name
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent?key={api_key}"
        try:
            resp = requests.post(url, json=payload, timeout=(4, 14))
            last_exc = None
            if resp.ok:
                break
            if resp.status_code not in (404, 429, 503):
                break
            time.sleep(0.3)
        except requests.exceptions.RequestException as exc:
            last_exc = exc
            resp = None
            continue

    if resp is None or not resp.ok:
        if last_exc is not None:
            raise RuntimeError(f"Gemini request timed out or failed across models: {last_exc}")
        status_code = resp.status_code if resp is not None else "network"
        err_text = resp.text[:200] if resp is not None else "No response"
        raise RuntimeError(f"Gemini Vision API error ({status_code}): {err_text}")

    text = resp.json()["candidates"][0]["content"]["parts"][0]["text"]
    text = text.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
    parsed = json.loads(text)

    raw_cat = str(parsed.get("category", "")).strip()
    matched_cat = next((c for c in ALL_TEN_CATEGORIES if c.lower() == raw_cat.lower()), None)
    if not matched_cat:
        raise RuntimeError(f"Gemini returned unrecognized category: {raw_cat}")

    conf = round(float(parsed.get("confidence", 75.0)), 2)
    is_unc = bool(parsed.get("uncertain", False)) or conf < CONFIDENCE_THRESHOLD
    candidates = parsed.get("top_candidates") or [{"category": matched_cat, "score": conf}]
    return {
        "detected_item": str(parsed.get("detected_item", "Waste Item"))[:100],
        "category": matched_cat,
        "confidence": conf,
        "is_uncertain": is_unc,
        "model_source": f"Gemini Vision ({used_model})",
        "top_candidates": candidates[:3],
    }


def _huggingface_classify(image_path: Path):
    """Optional Hugging Face Inference API classification (HF_API_TOKEN) for serverless."""
    token = os.environ.get("HF_API_TOKEN", "").strip()
    if not token:
        return None
    model_id = os.environ.get("HF_WASTE_MODEL", "google/vit-base-patch16-224").strip()
    url = f"https://api-inference.huggingface.co/models/{model_id}"
    resp = requests.post(
        url,
        headers={"Authorization": f"Bearer {token}"},
        data=image_path.read_bytes(),
        timeout=20,
    )
    if not resp.ok:
        return None
    preds = resp.json()
    if not isinstance(preds, list) or not preds:
        return None

    best_cat = "Non-recyclable waste"
    best_item = _friendly_label(preds[0].get("label", "Waste Item").split(",")[0])
    top_score = round(float(preds[0].get("score", 0.0)) * 100.0, 2)

    for entry in preds[:5]:
        lbl = entry.get("label", "").lower().replace(" ", "_")
        for key, (cat, item_name) in IMAGENET_WASTE_MAP.items():
            if key in lbl:
                best_cat = cat
                best_item = item_name
                break
        if best_cat != "Non-recyclable waste":
            break

    return {
        "detected_item": best_item,
        "category": best_cat,
        "confidence": top_score,
        "is_uncertain": top_score < CONFIDENCE_THRESHOLD,
        "model_source": f"Hugging Face API ({model_id})",
        "top_candidates": [{"category": best_cat, "score": top_score}],
    }


def classify_waste_image(image_path: Path) -> dict:
    """
    Classify a waste image across 10 categories:
    - Uses ECOSORT_INFERENCE_URL if configured (separate hosted Keras service),
    - Uses GEMINI_API_KEY if configured (lightweight cloud vision for Vercel),
    - Uses local TensorFlow dual-model (waste_classifier.keras + ImageNet) when available locally,
    - Uses HF_API_TOKEN if configured as fallback.
    """
    # Check for blank/solid-color image locally with Pillow before calling any model
    with Image.open(image_path) as img:
        img = ImageOps.exif_transpose(img).convert("RGB")
        stat = ImageStat.Stat(img.resize((224, 224), Image.Resampling.BILINEAR))
        avg_std = sum(stat.stddev) / 3.0
        if avg_std < 10.0:
            return {
                "detected_item": "Unclear / Blank Image",
                "category": "Non-recyclable waste",
                "confidence": 20.0,
                "is_uncertain": True,
                "model_source": "Image Quality Check",
                "top_candidates": [{"category": "Non-recyclable waste", "score": 20.0}],
            }

    # 1. External dedicated inference service (e.g., Hugging Face Spaces / Render hosting waste_classifier.keras)
    if os.environ.get("ECOSORT_INFERENCE_URL", "").strip():
        remote_res = _remote_inference_service(image_path)
        if remote_res:
            return remote_res

    # 2. Gemini Vision API (ideal zero-bloat inference on Vercel)
    if os.environ.get("GEMINI_API_KEY", "").strip():
        try:
            gem_res = _gemini_vision_classify(image_path)
            if gem_res:
                return gem_res
        except Exception:
            if not HAS_LOCAL_TF:
                raise

    # 3. Local TensorFlow dual-model pipeline (runs locally in ai_env or on inference_server.py)
    if HAS_LOCAL_TF and MODEL_PATH.exists():
        waste_model, class_names, imagenet_model = load_models()

        with Image.open(image_path) as img:
            img = ImageOps.exif_transpose(img).convert("RGB")
            img_resized = img.resize((224, 224), Image.Resampling.BILINEAR)

        raw_array = np.array(img_resized, dtype=np.float32)
        batch_raw = np.expand_dims(raw_array, axis=0)

        waste_preds = waste_model.predict(batch_raw, verbose=0)[0]
        waste_scores = {class_names[i].lower(): float(waste_preds[i]) for i in range(len(class_names))}
        best_waste_cls = max(waste_scores, key=waste_scores.get)
        best_waste_prob = waste_scores[best_waste_cls]

        batch_imagenet = tf.keras.applications.mobilenet_v2.preprocess_input(batch_raw.copy())
        im_preds = imagenet_model.predict(batch_imagenet, verbose=0)
        decoded = tf.keras.applications.mobilenet_v2.decode_predictions(im_preds, top=5)[0]

        im_category_mass = {}
        im_category_best_item = {}
        top_imagenet_label = decoded[0][1].lower()
        top_imagenet_prob = float(decoded[0][2])

        for _, label, prob in decoded:
            key = label.lower()
            prob = float(prob)
            mapped = IMAGENET_WASTE_MAP.get(key)
            if not mapped:
                if any(w in key for w in ("phone", "laptop", "computer", "keyboard", "monitor", "screen", "camera", "printer", "radio", "television", "modem", "watch", "speaker")):
                    mapped = ("Electronic waste", _friendly_label(key))
                elif any(w in key for w in ("battery", "syringe", "lighter", "chemical", "medicine", "spray")):
                    mapped = ("Hazardous waste", _friendly_label(key))
                elif any(w in key for w in ("banana", "apple", "orange", "lemon", "fruit", "vegetable", "pizza", "burger", "bread", "food", "squash", "cabbage", "mushroom")):
                    mapped = ("Organic waste", _friendly_label(key))
                elif any(w in key for w in ("wood", "leaf", "straw", "bamboo", "cork", "tissue")):
                    mapped = ("Biodegradable waste", _friendly_label(key))
                elif "bottle" in key and "wine" not in key and "beer" not in key:
                    mapped = ("Plastic waste", _friendly_label(key))
                elif any(w in key for w in ("wine_bottle", "beer_bottle", "glass", "goblet", "vase", "jar")):
                    mapped = ("Glass waste", _friendly_label(key))
                elif any(w in key for w in ("can", "pan", "kettle", "pot", "metal", "steel", "wrench", "hammer", "knife", "fork", "spoon")):
                    mapped = ("Metal waste", _friendly_label(key))
                elif any(w in key for w in ("carton", "paper", "book", "envelope", "menu", "notebook")):
                    mapped = ("Paper waste", _friendly_label(key))

            if mapped:
                cat, friendly_item = mapped
                im_category_mass[cat] = im_category_mass.get(cat, 0.0) + prob
                if cat not in im_category_best_item or prob > im_category_best_item[cat][1]:
                    im_category_best_item[cat] = (friendly_item, prob)

        combined_scores = {cat: 0.0 for cat in ALL_TEN_CATEGORIES}
        for tn_cls, prob in waste_scores.items():
            cat, _ = TRASHNET_TO_CATEGORY[tn_cls]
            combined_scores[cat] += prob * 0.72

        if waste_scores.get("cardboard", 0.0) > 0.45:
            combined_scores["Recyclable waste"] += waste_scores["cardboard"] * 0.25

        for cat, mass in im_category_mass.items():
            if cat in ("Electronic waste", "Hazardous waste", "Organic waste", "Biodegradable waste"):
                combined_scores[cat] += mass * 1.15
            else:
                combined_scores[cat] += mass * 0.55

        best_im_cat = max(im_category_mass, key=im_category_mass.get) if im_category_mass else None
        best_im_mass = im_category_mass.get(best_im_cat, 0.0) if best_im_cat else 0.0

        if top_imagenet_label in ("pop_bottle", "water_bottle") and waste_scores.get("glass", 0) > waste_scores.get("plastic", 0) + 0.25:
            chosen_cat = "Glass waste"
            detected_item = "Glass Beverage Bottle"
            confidence = min(98.0, (0.55 * waste_scores["glass"] + 0.45 * min(1.0, best_im_mass)) * 100.0)
            model_source = "Hybrid (WasteNet + ImageNet)"
        elif best_im_cat in ("Electronic waste", "Hazardous waste", "Organic waste", "Biodegradable waste") and best_im_mass >= 0.34:
            chosen_cat = best_im_cat
            detected_item = im_category_best_item[best_im_cat][0]
            raw_conf = min(0.97, best_im_mass * 1.18) if best_im_mass >= 0.50 else best_im_mass * 1.35
            confidence = round(min(97.5, raw_conf * 100.0), 2)
            model_source = "ImageNet Object Vision + Hybrid"
        elif best_im_cat and best_im_mass >= 0.40:
            chosen_cat = best_im_cat
            detected_item = im_category_best_item[best_im_cat][0]
            tn_agree = sum(
                waste_scores.get(tn_cls, 0.0)
                for tn_cls, (tn_cat, _) in TRASHNET_TO_CATEGORY.items()
                if tn_cat == chosen_cat
            )
            confidence = round(min(98.0, (0.55 * min(1.0, best_im_mass * 1.15) + 0.45 * tn_agree) * 100.0), 2)
            if tn_agree < 0.15 and best_im_mass < 0.65:
                confidence = round(min(confidence, best_im_mass * 100.0 + 12.0), 2)
            model_source = "Hybrid (WasteNet + ImageNet)"
        else:
            chosen_cat, default_item = TRASHNET_TO_CATEGORY[best_waste_cls]
            detected_item = im_category_best_item[chosen_cat][0] if chosen_cat in im_category_best_item else default_item
            confidence = round(best_waste_prob * 100.0, 2)
            model_source = "EcoSort MobileNetV2 (waste_classifier.keras)"

        total_mass = sum(combined_scores.values()) or 1.0
        sorted_cats = sorted(combined_scores.items(), key=lambda kv: kv[1], reverse=True)
        top_candidates = [
            {"category": cat, "score": round((score / total_mass) * 100.0, 1)}
            for cat, score in sorted_cats[:3]
            if score > 0
        ]
        if not top_candidates or top_candidates[0]["category"] != chosen_cat:
            top_candidates = [{"category": chosen_cat, "score": round(confidence, 1)}] + [
                c for c in top_candidates if c["category"] != chosen_cat
            ][:2]

        img_std = float(np.std(raw_array))
        if img_std < 12.0:
            confidence = round(min(confidence, 22.0), 2)
            detected_item = "Unclear / Blank Image"

        is_uncertain = confidence < CONFIDENCE_THRESHOLD or img_std < 12.0 or (
            best_waste_prob < 0.55 and best_im_mass < 0.34
        )
        if is_uncertain and top_imagenet_prob >= 0.25:
            detected_item = f"Possible {_friendly_label(top_imagenet_label)} (Low Confidence)"

        return {
            "detected_item": detected_item,
            "category": chosen_cat,
            "confidence": round(confidence, 2),
            "is_uncertain": bool(is_uncertain),
            "model_source": model_source,
            "top_candidates": top_candidates,
            "raw_trashnet_top": {"label": best_waste_cls, "score": round(best_waste_prob * 100.0, 1)},
            "raw_imagenet_top": {"label": _friendly_label(top_imagenet_label), "score": round(top_imagenet_prob * 100.0, 1)},
        }

    # 4. Optional Hugging Face Inference API fallback
    if os.environ.get("HF_API_TOKEN", "").strip():
        hf_res = _huggingface_classify(image_path)
        if hf_res:
            return hf_res

    raise InferenceNotConfiguredError(
        "AI inference is not configured for serverless deployment. "
        "Set ECOSORT_INFERENCE_URL (external model server) or GEMINI_API_KEY in Vercel Environment Variables."
    )

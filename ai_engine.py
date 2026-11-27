import json
import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
MODELS_CACHE = BASE_DIR / "models_cache"
MODELS_CACHE.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("KERAS_HOME", str(MODELS_CACHE))

import numpy as np
import requests
import tensorflow as tf
from PIL import Image, ImageOps


MODEL_PATH = BASE_DIR / "waste_classifier.keras"
CLASS_PATH = BASE_DIR / "class_names.json"

# Lazy-loaded model handles
_waste_model = None
_waste_class_names = None
_imagenet_model = None

# Mapping from ImageNet 1000-class labels (lowercase substring/exact) to 10-category taxonomy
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

    # Organic waste (food scraps, fruits, vegetables)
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

    # Biodegradable waste (natural fiber, wood, leaves, compostables)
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

# Mapping from the 6 TrashNet classes in waste_classifier.keras to the 10-category taxonomy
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
    """Load both the custom Keras waste model and ImageNet MobileNetV2 once."""
    global _waste_model, _waste_class_names, _imagenet_model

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


def _optional_gemini_vision(image_path: Path):
    """
    Optional Gemini Vision classification if GEMINI_API_KEY is configured.
    Returns None when unconfigured or on error so local models remain primary.
    """
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        return None

    try:
        import base64

        mime = "image/jpeg"
        ext = image_path.suffix.lower()
        if ext == ".png":
            mime = "image/png"
        elif ext == ".webp":
            mime = "image/webp"

        b64 = base64.b64encode(image_path.read_bytes()).decode("ascii")
        prompt = (
            "Classify the waste item in this image into EXACTLY ONE of these categories: "
            + ", ".join(ALL_TEN_CATEGORIES)
            + ". Respond ONLY as JSON with keys: detected_item (short name), "
            "category (exact match from list), confidence (0-100 number), uncertain (boolean)."
        )
        url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent?key={api_key}"
        payload = {
            "contents": [
                {
                    "parts": [
                        {"text": prompt},
                        {"inline_data": {"mime_type": mime, "data": b64}},
                    ]
                }
            ]
        }
        resp = requests.post(url, json=payload, timeout=12)
        if not resp.ok:
            return None
        text = resp.json()["candidates"][0]["content"]["parts"][0]["text"]
        text = text.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
        parsed = json.loads(text)
        if parsed.get("category") in ALL_TEN_CATEGORIES:
            return {
                "detected_item": str(parsed.get("detected_item", "Waste Item"))[:100],
                "category": parsed["category"],
                "confidence": round(float(parsed.get("confidence", 75.0)), 2),
                "is_uncertain": bool(parsed.get("uncertain", False)),
                "model_source": "Gemini Vision + Local Hybrid",
            }
    except Exception:
        return None
    return None


def classify_waste_image(image_path: Path) -> dict:
    """
    Analyze an image using both the local fine-tuned TrashNet MobileNetV2 model
    (224x224) and ImageNet MobileNetV2 (1000 object classes), returning an honest
    prediction across all 10 waste categories with uncertainty detection.
    """
    waste_model, class_names, imagenet_model = load_models()

    # Load and EXIF-orient image safely, resize to 224x224 (matching model training!)
    with Image.open(image_path) as img:
        img = ImageOps.exif_transpose(img).convert("RGB")
        img_resized = img.resize((224, 224), Image.Resampling.BILINEAR)

    raw_array = np.array(img_resized, dtype=np.float32)
    batch_raw = np.expand_dims(raw_array, axis=0)

    # 1. Custom 6-class waste classifier (expects [0..255], internal Rescaling layer)
    waste_preds = waste_model.predict(batch_raw, verbose=0)[0]
    waste_scores = {
        class_names[i].lower(): float(waste_preds[i])
        for i in range(len(class_names))
    }
    best_waste_cls = max(waste_scores, key=waste_scores.get)
    best_waste_prob = waste_scores[best_waste_cls]

    # 2. ImageNet 1000-class object recognizer (expects [-1..1] via preprocess_input)
    batch_imagenet = tf.keras.applications.mobilenet_v2.preprocess_input(batch_raw.copy())
    im_preds = imagenet_model.predict(batch_imagenet, verbose=0)
    decoded = tf.keras.applications.mobilenet_v2.decode_predictions(im_preds, top=5)[0]

    # Aggregate ImageNet probabilities into waste categories
    im_category_mass = {}
    im_category_best_item = {}
    top_imagenet_label = decoded[0][1].lower()
    top_imagenet_prob = float(decoded[0][2])

    for _, label, prob in decoded:
        key = label.lower()
        prob = float(prob)
        mapped = IMAGENET_WASTE_MAP.get(key)
        if not mapped:
            # Soft keyword heuristics on ImageNet class names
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

    # Combine TrashNet scores into the 10-category space
    combined_scores = {cat: 0.0 for cat in ALL_TEN_CATEGORIES}
    for tn_cls, prob in waste_scores.items():
        cat, _ = TRASHNET_TO_CATEGORY[tn_cls]
        # Plastic/Paper/Metal/Glass/Non-recyclable from TrashNet
        combined_scores[cat] += prob * 0.72

    # Give cardboard an additional Recyclable waste share when strong
    if waste_scores.get("cardboard", 0.0) > 0.45:
        combined_scores["Recyclable waste"] += waste_scores["cardboard"] * 0.25

    # Blend ImageNet object recognition strongly for categories TrashNet doesn't cover
    # (Electronic, Hazardous, Organic, Biodegradable) AND confirm packaging objects
    for cat, mass in im_category_mass.items():
        if cat in ("Electronic waste", "Hazardous waste", "Organic waste", "Biodegradable waste"):
            combined_scores[cat] += mass * 1.15
        else:
            combined_scores[cat] += mass * 0.55

    # Determine winner from ImageNet special classes vs TrashNet material classes
    best_im_cat = max(im_category_mass, key=im_category_mass.get) if im_category_mass else None
    best_im_mass = im_category_mass.get(best_im_cat, 0.0) if best_im_cat else 0.0

    # Special case: pop_bottle can be plastic or glass — check TrashNet glass vs plastic
    if top_imagenet_label in ("pop_bottle", "water_bottle") and waste_scores.get("glass", 0) > waste_scores.get("plastic", 0) + 0.25:
        chosen_cat = "Glass waste"
        detected_item = "Glass Beverage Bottle"
        confidence = min(98.0, (0.55 * waste_scores["glass"] + 0.45 * min(1.0, best_im_mass)) * 100.0)
        model_source = "Hybrid (WasteNet + ImageNet)"
    elif best_im_cat in ("Electronic waste", "Hazardous waste", "Organic waste", "Biodegradable waste") and best_im_mass >= 0.34:
        chosen_cat = best_im_cat
        detected_item = im_category_best_item[best_im_cat][0]
        # Honest calibrated confidence from ImageNet probability mass
        raw_conf = min(0.97, best_im_mass * 1.18) if best_im_mass >= 0.50 else best_im_mass * 1.35
        confidence = round(min(97.5, raw_conf * 100.0), 2)
        model_source = "ImageNet Object Vision + Hybrid"
    elif best_im_cat and best_im_mass >= 0.40:
        # ImageNet is confident about a specific recyclable item (e.g. wine bottle, carton, tin can)
        chosen_cat = best_im_cat
        detected_item = im_category_best_item[best_im_cat][0]
        tn_agree = 0.0
        for tn_cls, (tn_cat, _) in TRASHNET_TO_CATEGORY.items():
            if tn_cat == chosen_cat:
                tn_agree += waste_scores.get(tn_cls, 0.0)
        confidence = round(min(98.0, (0.55 * min(1.0, best_im_mass * 1.15) + 0.45 * tn_agree) * 100.0), 2)
        if tn_agree < 0.15 and best_im_mass < 0.65:
            confidence = round(min(confidence, best_im_mass * 100.0 + 12.0), 2)
        model_source = "Hybrid (WasteNet + ImageNet)"
    else:
        # Fallback to trained TrashNet model (e.g. close-ups of paper, cardboard, metal scrap, plastic, glass, trash)
        chosen_cat, default_item = TRASHNET_TO_CATEGORY[best_waste_cls]
        detected_item = (
            im_category_best_item[chosen_cat][0]
            if chosen_cat in im_category_best_item
            else default_item
        )
        confidence = round(best_waste_prob * 100.0, 2)
        model_source = "EcoSort MobileNetV2 (waste_classifier.keras)"

    # Optional Gemini Vision override if user configured GEMINI_API_KEY
    gemini_result = _optional_gemini_vision(image_path)
    if gemini_result:
        chosen_cat = gemini_result["category"]
        detected_item = gemini_result["detected_item"]
        confidence = gemini_result["confidence"]
        model_source = gemini_result["model_source"]

    # Build normalized top-3 candidate list for transparency
    total_mass = sum(combined_scores.values()) or 1.0
    sorted_cats = sorted(combined_scores.items(), key=lambda kv: kv[1], reverse=True)
    top_candidates = [
        {
            "category": cat,
            "score": round((score / total_mass) * 100.0, 1),
        }
        for cat, score in sorted_cats[:3]
        if score > 0
    ]

    # Ensure primary category appears first in candidates
    if not top_candidates or top_candidates[0]["category"] != chosen_cat:
        top_candidates = [{"category": chosen_cat, "score": round(confidence, 1)}] + [
            c for c in top_candidates if c["category"] != chosen_cat
        ][:2]

    # Strict uncertainty check: never claim an uncertain prediction is accurate
    img_std = float(np.std(raw_array))
    if img_std < 12.0:
        confidence = round(min(confidence, 22.0), 2)
        detected_item = "Unclear / Blank Image"

    is_uncertain = confidence < CONFIDENCE_THRESHOLD or img_std < 12.0 or (
        best_waste_prob < 0.55 and best_im_mass < 0.34 and not gemini_result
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

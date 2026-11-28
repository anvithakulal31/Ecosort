import os
import re
import requests


def _optional_gemini_chat(user_message: str, context_summary: str):
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        return None
    try:
        primary_model = os.environ.get("GEMINI_MODEL", "").strip() or "gemini-3.8-flash"
        system_prompt = (
            "You are EcoSort AI Recycling Assistant, a helpful waste management and sustainability advisor. "
            "Answer clearly, concisely, and practically using the campus/local disposal rules below.\n\n"
            f"Context:\n{context_summary}\n\nUser Question: {user_message}"
        )
        for model_name in (primary_model, "gemini-flash-latest", "gemini-flash-lite-latest"):
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent?key={api_key}"
            resp = requests.post(
                url,
                json={"contents": [{"parts": [{"text": system_prompt}]}]},
                timeout=10,
            )
            if resp.ok:
                return resp.json()["candidates"][0]["content"]["parts"][0]["text"].strip()
            if resp.status_code not in (404, 429, 503):
                break
    except Exception:
        return None
    return None


def generate_assistant_reply(user_message: str, categories: list, schedules: list, user_stats: dict) -> str:
    """
    Generate a grounded, accurate recycling & disposal response using the
    database's live categories, local collection schedules, and user's history.
    Optionally uses Gemini API if GEMINI_API_KEY is configured.
    """
    text = (user_message or "").strip()
    lower = text.lower()

    cat_by_slug = {c["slug"]: c for c in categories}

    # Build compact context for optional Gemini
    context_lines = [
        f"User: {user_stats.get('name', 'Student')}, Points: {user_stats.get('eco_points', 0)}, Total Scans: {user_stats.get('total_detections', 0)}",
        "Disposal Categories & Bins:",
    ]
    for c in categories:
        context_lines.append(f"- {c['name']} -> {c['bin_name']} ({c['bin_color']}): {c['disposal_instructions']}")
    context_lines.append("Collection Schedules:")
    for s in schedules[:6]:
        context_lines.append(f"- {s['waste_type']} ({s['zone_name']}): {s['collection_days']} {s['time_window']} at {s['drop_off_location']}")

    gemini_reply = _optional_gemini_chat(text, "\n".join(context_lines))
    if gemini_reply:
        return gemini_reply

    # Local grounded intelligent assistant (works 100% offline!)
    # 1. Personal stats / points / history queries
    if any(k in lower for k in ("my points", "how many points", "my score", "my level", "my progress", "my scans", "my history")):
        return (
            f"You currently have **{user_stats.get('eco_points', 0)} Eco-Points** "
            f"(Level: **{user_stats.get('level_title', 'Eco Seedling')}**) across "
            f"**{user_stats.get('total_detections', 0)}** recorded waste detections. "
            "Every verified non-duplicate scan earns points based on category priority (e.g., 10 pts for Plastics/Paper, 15 pts for Metal, 20 pts for Hazardous, 25 pts for E-Waste), plus bonus points from Daily & Weekly Eco Challenges!"
        )

    # 2. Reuse / Upcycling ideas
    if any(k in lower for k in ("reuse", "upcycle", "repurpose")) and any(k in lower for k in ("plastic", "bottle", "bottles", "jar", "cardboard")):
        if "bottle" in lower or "plastic" in lower:
            return (
                "**Ways to Reuse Plastic Bottles:**\n"
                "1. **Self-watering plant pots:** Cut in half, invert the top into the bottom, and use a cotton wick.\n"
                "2. **Desk & cable organizers:** Trim and smooth the edges for pens, brushes, or charger cables.\n"
                "3. **Drip irrigator:** Poke small pinholes in the cap and bury upside-down beside garden plants.\n"
                "4. **Eco-bricks:** Pack clean, dry unrecyclable plastic wrappers tightly inside a dry PET bottle if locally accepted.\n\n"
                "When finished reusing, rinse, crush, and drop it in the **BLUE BIN (Plastic Waste)**."
            )
        return (
            "**Smart Reuse Ideas:**\n"
            "- **Glass jars:** Store dry grains, spices, stationery, or DIY overnight oats.\n"
            "- **Cardboard boxes:** Use for drawer dividers, parcel shipping, or compost carbon layering (if unbleached/tape-free).\n"
            "- **Single-sided printed paper:** Bind into scratch notepads before recycling in the **BLUE BIN**."
        )

    # 3. Batteries & E-waste
    if any(k in lower for k in ("battery", "batteries", "phone", "laptop", "charger", "cable", "electronic", "e-waste", "ewaste", "earphone", "power bank")):
        ew = cat_by_slug.get("ewaste", {})
        hz = cat_by_slug.get("hazardous", {})
        ew_sched = next((s for s in schedules if "electronic" in s["waste_type"].lower() or "e-waste" in s["waste_type"].lower()), None)
        sched_note = (
            f"\n\n**Local Collection Info:** {ew_sched['drop_off_location']} ({ew_sched['collection_days']}, {ew_sched['time_window']})."
            if ew_sched else ""
        )
        if "battery" in lower or "batteries" in lower:
            return (
                "**Never throw batteries in general trash or regular blue/green bins** — damaged lithium or alkaline cells can leak toxic heavy metals or cause fires.\n\n"
                f"• **Where it belongs:** {hz.get('bin_name', 'RED BIN')} / Dedicated Battery & E-Waste Drop-off.\n"
                "• **How to prepare:** Tape both positive/negative terminals on lithium or 9V batteries with clear/electrical tape, and keep them dry in a sealed pouch."
                f"{sched_note}"
            )
        return (
            f"**Electronic Waste (E-Waste) Disposal:**\n"
            f"• **Bin / Drop-off:** {ew.get('bin_name', 'E-WASTE COLLECTION')} ({ew.get('where_it_belongs', 'Authorized E-Waste Box')}).\n"
            f"• **Preparation:** {ew.get('separation_steps', 'Back up & wipe personal data; keep batteries intact.')}\n"
            f"• **Why it matters:** {ew.get('environmental_benefits', 'Recovers copper, gold & rare metals while preventing toxic leaching.')}"
            f"{sched_note}"
        )

    # 4. Pizza box / greasy paper / tissue nuance
    if "pizza" in lower or ("greasy" in lower and "paper" in lower) or "tissue" in lower or "napkin" in lower:
        return (
            "**Important Paper Rule:**\n"
            "- **Clean cardboard / dry paper** -> **BLUE BIN (Paper Waste)**.\n"
            "- **Greasy pizza boxes or food-soiled paper napkins** -> Tear off the clean lid for the **BLUE BIN**, and put the greasy/soiled uncoated cardboard in the **GREEN BIN (Biodegradable/Compost)** (or **BLACK BIN** if heavily coated/laminated). Oil ruins paper recycling pulp!"
        )

    # 5. Household / general separation guide
    if any(k in lower for k in ("separate", "segregate", "household", "bins", "color", "colour", "how should i sort")):
        lines = ["**Quick 4-Stream Segregation Guide:**"]
        for slug, label in [
            ("organic", "Green Bin (Wet / Organic)"),
            ("recyclable", "Blue Bin (Dry Recyclables — Plastic, Paper, Metal)"),
            ("glass", "Teal / Glass Bin (Glass Bottles & Jars)"),
            ("hazardous", "Red Bin (Hazardous — Batteries, Bulbs, Meds)"),
            ("ewaste", "Purple E-Waste Drop-Off (Electronics & Cables)"),
            ("non_recyclable", "Black/Grey Bin (Non-Recyclable General Trash)"),
        ]:
            cat = cat_by_slug.get(slug)
            ex = cat["examples"] if cat else ""
            lines.append(f"• **{label}:** {ex}")
        lines.append("\nTip: Rinse food containers lightly and keep wet waste strictly away from dry recyclables!")
        return "\n".join(lines)

    # 6. Schedule / collection timing
    if any(k in lower for k in ("schedule", "when", "collect", "pickup", "timing", "drop off", "drop-off", "location")):
        if not schedules:
            return "No collection schedules are currently configured. Ask an admin to add schedules in the Admin Panel."
        lines = ["**Current Waste Collection Schedules:**"]
        for s in schedules:
            lines.append(f"• **{s['waste_type']}** ({s['zone_name']}): {s['collection_days']} | {s['time_window']} — *{s['drop_off_location']}*")
        return "\n".join(lines)

    # 7. Specific material keyword match against DB categories
    keyword_map = [
        (["plastic", "pet", "hdpe", "polythene", "wrapper", "straw", "cup", "bottle"], "plastic"),
        (["glass", "jar", "mirror", "wine", "ceramic"], "glass"),
        (["metal", "can", "tin", "aluminum", "aluminium", "foil", "steel", "iron"], "metal"),
        (["paper", "cardboard", "newspaper", "book", "magazine", "box", "carton"], "paper"),
        (["food", "fruit", "vegetable", "peel", "coffee", "tea", "leftover", "banana", "apple"], "organic"),
        (["leaf", "leaves", "garden", "wood", "compost", "biodegradable", "bamboo"], "biodegradable"),
        (["bulb", "cfl", "paint", "medicine", "syringe", "chemical", "aerosol", "pesticide"], "hazardous"),
        (["styrofoam", "thermocol", "diaper", "mask", "chip bag", "chips packet"], "non_recyclable"),
    ]
    for kws, slug in keyword_map:
        if any(re.search(rf"\b{re.escape(k)}\b", lower) or k in lower for k in kws):
            cat = cat_by_slug.get(slug)
            if cat:
                rec = "Yes, recyclable" if cat["is_recyclable"] else "Not recyclable in standard streams"
                return (
                    f"**{cat['name']}** → Place in **{cat['bin_name']}** ({cat['bin_color']})\n\n"
                    f"• **Recyclability:** {rec}\n"
                    f"• **How to separate:** {cat['separation_steps']}\n"
                    f"• **Disposal instructions:** {cat['disposal_instructions']}\n"
                    f"• **Environmental impact:** {cat['environmental_benefits']}\n"
                    f"• **Local note:** {cat['local_rule_notes']}"
                )

    # 8. Default helpful fallback
    return (
        "I can help you with waste sorting, recyclability, reuse ideas, and campus collection schedules! Try asking:\n"
        "• *\"Where should I dispose of batteries or an old phone?\"*\n"
        "• *\"Can I recycle a greasy pizza box or glass jar?\"*\n"
        "• *\"How can I reuse plastic bottles?\"*\n"
        "• *\"How should I separate household waste?\"*\n"
        "• *\"What is the e-waste collection schedule?\"*\n\n"
        "Or upload a photo in **Smart Camera Detection** to let the AI classify your item automatically!"
    )

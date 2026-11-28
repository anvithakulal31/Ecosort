import csv
import hashlib
import io
import os
import re
import secrets
import tempfile
import time
import uuid
from datetime import date, datetime, timedelta
from functools import wraps
from pathlib import Path

from flask import (
    Flask,
    Response,
    jsonify,
    redirect,
    render_template,
    request,
    send_from_directory,
    session,
    url_for,
)
from PIL import Image
from werkzeug.security import check_password_hash, generate_password_hash
from werkzeug.utils import secure_filename

from ai_engine import (
    ALL_TEN_CATEGORIES,
    HAS_LOCAL_TF,
    InferenceNotConfiguredError,
    classify_waste_image,
    load_models,
)
from assistant_engine import generate_assistant_reply
from database import get_connection, init_db

BASE_DIR = Path(__file__).resolve().parent
IS_VERCEL = bool(os.environ.get("VERCEL"))
TMP_DIR = Path(tempfile.gettempdir())
UPLOAD_FOLDER = (TMP_DIR / "ecosort_uploads") if IS_VERCEL else (BASE_DIR / "static" / "uploads")
UPLOAD_FOLDER.mkdir(parents=True, exist_ok=True)
SECRET_KEY_FILE = (TMP_DIR / ".secret_key") if IS_VERCEL else (BASE_DIR / ".secret_key")


def _load_secret_key() -> str:
    env_key = os.environ.get("FLASK_SECRET_KEY", "").strip()
    if env_key:
        return env_key
    if SECRET_KEY_FILE.exists():
        return SECRET_KEY_FILE.read_text(encoding="utf-8").strip()
    generated = secrets.token_hex(32)
    try:
        SECRET_KEY_FILE.write_text(generated, encoding="utf-8")
    except OSError:
        pass
    return generated


app = Flask(__name__)
app.config["SECRET_KEY"] = _load_secret_key()
app.config["UPLOAD_FOLDER"] = str(UPLOAD_FOLDER)
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024  # 10 MB
app.config["SESSION_COOKIE_HTTPONLY"] = True
app.config["SESSION_COOKIE_SAMESITE"] = "Lax"
app.config["SEND_FILE_MAX_AGE_DEFAULT"] = 86400

ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
EMAIL_REGEX = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")

# Initialize / migrate database safely on startup
try:
    init_db()
except Exception as exc:
    print("Database initialization warning:", exc)

# Preload AI models only when local TensorFlow runtime is present
if HAS_LOCAL_TF:
    try:
        load_models()
        print("EcoSort Hybrid AI Models Loaded Successfully!")
    except Exception as exc:
        print("AI model preload warning:", exc)


# ---------------------------------------------------------------------------
# Helpers: Levels, Auth Decorators, Gamification & Challenge Progression
# ---------------------------------------------------------------------------

LEVEL_THRESHOLDS = [
    (0, 1, "Eco Seedling", "#10b981"),
    (50, 2, "Green Sprout", "#059669"),
    (150, 3, "Waste Warrior", "#0284c7"),
    (350, 4, "Recycling Guardian", "#7c3aed"),
    (700, 5, "Sustainability Champion", "#d97706"),
]


def compute_user_level(points: int) -> dict:
    points = int(points or 0)
    current = LEVEL_THRESHOLDS[0]
    next_threshold = LEVEL_THRESHOLDS[1][0]
    for idx, lvl in enumerate(LEVEL_THRESHOLDS):
        if points >= lvl[0]:
            current = lvl
            next_threshold = LEVEL_THRESHOLDS[idx + 1][0] if idx + 1 < len(LEVEL_THRESHOLDS) else None

    if next_threshold is None:
        progress_pct = 100
        points_to_next = 0
    else:
        span = max(1, next_threshold - current[0])
        progress_pct = min(100, round(((points - current[0]) / span) * 100))
        points_to_next = max(0, next_threshold - points)

    return {
        "level": current[1],
        "title": current[2],
        "badge_color": current[3],
        "current_points": points,
        "next_level_points": next_threshold,
        "points_to_next": points_to_next,
        "progress_pct": progress_pct,
    }


def _current_period_key(challenge_type: str) -> str:
    today = date.today()
    if challenge_type == "daily":
        return today.strftime("%Y-%m-%d")
    if challenge_type == "weekly":
        iso = today.isocalendar()
        return f"{iso.year}-W{iso.week:02d}"
    return "special"


def _challenge_matches_category(target_category: str, category_slug: str) -> bool:
    t = (target_category or "any").lower()
    s = (category_slug or "").lower()
    if t == "any":
        return True
    if t == s:
        return True
    if t == "organic" and s in ("organic", "biodegradable"):
        return True
    if t == "ewaste" and s in ("ewaste", "hazardous"):
        return True
    if t == "recyclable" and s in ("recyclable", "plastic", "paper", "metal", "glass"):
        return True
    return False


def _add_notification(cursor, student_id: int, title: str, message: str, notif_type: str = "info"):
    cursor.execute(
        """
        INSERT INTO notifications (student_id, title, message, notif_type)
        VALUES (%s, %s, %s, %s)
        """,
        (student_id, title[:120], message, notif_type),
    )


_TTL_CACHE = {}


def _cache_get(key: str):
    entry = _TTL_CACHE.get(key)
    if entry and time.time() < entry[0]:
        return entry[1]
    return None


def _cache_set(key: str, val, ttl: int = 120):
    _TTL_CACHE[key] = (time.time() + ttl, val)
    return val


def _cache_clear(*keys):
    for k in keys:
        _TTL_CACHE.pop(k, None)


@app.before_request
def _start_timer():
    request._ecosort_t0 = time.perf_counter()


@app.after_request
def _add_timing_header(response):
    t0 = getattr(request, "_ecosort_t0", None)
    if t0 is not None:
        dur_ms = round((time.perf_counter() - t0) * 1000, 1)
        response.headers["Server-Timing"] = f"app;dur={dur_ms}"
    return response


def _evaluate_achievements(cursor, student_id: int) -> list:
    """Check user's verified database totals and award any newly met badges."""
    cursor.execute(
        """
        SELECT
            (SELECT eco_points FROM students WHERE student_id = %s) AS eco_points,
            (SELECT COUNT(*) FROM waste_records WHERE student_id = %s AND is_uncertain = 0) AS total_detections,
            (SELECT COALESCE(SUM(CASE WHEN COALESCE(category_slug, waste_category) IN ('recyclable', 'plastic', 'paper', 'metal', 'glass', 'cardboard') THEN 1 ELSE 0 END), 0)
             FROM waste_records WHERE student_id = %s AND is_uncertain = 0) AS recyclable_count,
            (SELECT COALESCE(SUM(CASE WHEN COALESCE(category_slug, waste_category) IN ('ewaste', 'hazardous') THEN 1 ELSE 0 END), 0)
             FROM waste_records WHERE student_id = %s AND is_uncertain = 0) AS ewaste_hazardous_count,
            (SELECT COALESCE(SUM(CASE WHEN COALESCE(category_slug, waste_category) IN ('organic', 'biodegradable') THEN 1 ELSE 0 END), 0)
             FROM waste_records WHERE student_id = %s AND is_uncertain = 0) AS organic_count,
            (SELECT COUNT(*) FROM user_challenges WHERE student_id = %s AND status = 'completed') AS challenges_completed
        """,
        (student_id, student_id, student_id, student_id, student_id, student_id),
    )
    row = cursor.fetchone() or (0, 0, 0, 0, 0, 0)
    metrics = {
        "eco_points": int(row[0] or 0),
        "total_detections": int(row[1] or 0),
        "recyclable_count": int(row[2] or 0),
        "ewaste_hazardous_count": int(row[3] or 0),
        "organic_count": int(row[4] or 0),
        "challenges_completed": int(row[5] or 0),
    }

    all_achievements = _cache_get("achievements_list")
    if all_achievements is None:
        cursor.execute("SELECT achievement_id, code, title, description, icon, badge_color, criteria_type, criteria_value FROM achievements")
        all_achievements = _cache_set("achievements_list", cursor.fetchall(), 300)

    cursor.execute("SELECT achievement_id FROM user_achievements WHERE student_id = %s", (student_id,))
    earned_ids = {r[0] for r in cursor.fetchall()}

    newly_unlocked = []
    for ach_id, code, title, desc, icon, color, c_type, c_val in all_achievements:
        if ach_id in earned_ids:
            continue
        if metrics.get(c_type, 0) >= int(c_val):
            cursor.execute(
                "INSERT IGNORE INTO user_achievements (student_id, achievement_id) VALUES (%s, %s)",
                (student_id, ach_id),
            )
            newly_unlocked.append({"code": code, "title": title, "description": desc, "icon": icon, "color": color})
            _add_notification(
                cursor,
                student_id,
                f"Badge Unlocked: {title}",
                desc,
                "achievement",
            )
    return newly_unlocked


def _advance_challenges(cursor, student_id: int, category_slug: str) -> list:
    """Increment joined active challenges matching the classified category."""
    cursor.execute(
        """
        SELECT uc.id, uc.progress_count, uc.period_key, c.challenge_id, c.title, c.challenge_type,
               c.target_category, c.target_count, c.bonus_points
        FROM user_challenges uc
        JOIN challenges c ON c.challenge_id = uc.challenge_id
        WHERE uc.student_id = %s AND uc.status = 'joined' AND c.is_active = 1
        """,
        (student_id,),
    )
    rows = cursor.fetchall()
    completed_list = []

    for uc_id, progress_count, period_key, ch_id, title, ch_type, target_cat, target_cnt, bonus_pts in rows:
        expected_period = _current_period_key(ch_type)
        if period_key != expected_period:
            continue
        if not _challenge_matches_category(target_cat, category_slug):
            continue

        new_progress = min(int(target_cnt), int(progress_count) + 1)
        if new_progress >= int(target_cnt):
            cursor.execute(
                """
                UPDATE user_challenges
                SET progress_count = %s, status = 'completed', completed_at = NOW()
                WHERE id = %s
                """,
                (new_progress, uc_id),
            )
            cursor.execute(
                "UPDATE students SET eco_points = eco_points + %s WHERE student_id = %s",
                (int(bonus_pts), student_id),
            )
            cursor.execute(
                """
                INSERT INTO points_transactions (student_id, points_delta, tx_type, reference_id, description)
                VALUES (%s, %s, 'challenge', %s, %s)
                """,
                (student_id, int(bonus_pts), ch_id, f"Completed challenge: {title}"),
            )
            _add_notification(
                cursor,
                student_id,
                f"Challenge Completed: {title}",
                f"You earned +{bonus_pts} bonus Eco-Points!",
                "challenge",
            )
            completed_list.append({"challenge_id": ch_id, "title": title, "bonus_points": int(bonus_pts)})
        else:
            cursor.execute(
                "UPDATE user_challenges SET progress_count = %s WHERE id = %s",
                (new_progress, uc_id),
            )
    return completed_list


def _get_category_row(cursor, category_name: str):
    cursor.execute(
        """
        SELECT category_id, name, slug, bin_name, bin_color, bin_hex, icon,
               examples, where_it_belongs, separation_steps, recycling_possibilities,
               environmental_benefits, disposal_instructions, is_recyclable, is_reusable,
               points_value, impact_kg_per_item, local_rule_notes
        FROM waste_categories
        WHERE LOWER(name) = LOWER(%s) OR LOWER(slug) = LOWER(%s)
        LIMIT 1
        """,
        (category_name, category_name),
    )
    row = cursor.fetchone()
    if not row:
        return None
    if isinstance(row, dict):
        return row
    cols = [
        "category_id", "name", "slug", "bin_name", "bin_color", "bin_hex", "icon",
        "examples", "where_it_belongs", "separation_steps", "recycling_possibilities",
        "environmental_benefits", "disposal_instructions", "is_recyclable", "is_reusable",
        "points_value", "impact_kg_per_item", "local_rule_notes",
    ]
    return dict(zip(cols, row))


def _resolve_active_student_id():
    if session.get("user_id"):
        return int(session["user_id"])
    return None


def login_required(fn):
    @wraps(fn)
    def wrapper(*args, **kwargs):
        if not session.get("user_id") and session.get("role") != "admin":
            if request.path.startswith("/api/") or request.is_json or request.method == "POST":
                return jsonify({"message": "Authentication required. Please login first."}), 401
            return redirect(url_for("login_page"))
        return fn(*args, **kwargs)
    return wrapper


def admin_required(fn):
    @wraps(fn)
    def wrapper(*args, **kwargs):
        if session.get("role") != "admin":
            if request.path.startswith("/api/") or request.is_json or request.method in ("POST", "PUT", "PATCH", "DELETE"):
                return jsonify({"message": "Administrator privileges required."}), 403
            return redirect(url_for("admin_login_page"))
        return fn(*args, **kwargs)
    return wrapper


# ---------------------------------------------------------------------------
# Public Pages & Auth Routes
# ---------------------------------------------------------------------------

@app.route("/static/uploads/<path:filename>")
def serve_uploaded_file(filename):
    """Serve uploaded images from /tmp on Vercel serverless or static/uploads locally."""
    return send_from_directory(UPLOAD_FOLDER, filename)


@app.route("/")
def home():
    cached = _cache_get("home_stats")
    if cached is not None:
        return render_template("index.html", stats=cached)

    stats = {"total_detections": 0, "total_users": 0, "categories_count": 10, "active_challenges": 5}
    try:
        db = get_connection()
        if db:
            cur = db.cursor()
            try:
                cur.execute(
                    """
                    SELECT
                        (SELECT COUNT(*) FROM waste_records),
                        (SELECT COUNT(*) FROM students),
                        (SELECT COUNT(*) FROM waste_categories WHERE is_active = 1),
                        (SELECT COUNT(*) FROM challenges WHERE is_active = 1)
                    """
                )
                row = cur.fetchone()
                if row:
                    stats = {
                        "total_detections": row[0],
                        "total_users": row[1],
                        "categories_count": row[2],
                        "active_challenges": row[3],
                    }
                    _cache_set("home_stats", stats, 60)
            finally:
                cur.close()
                db.close()
    except Exception:
        pass
    return render_template("index.html", stats=stats)


@app.route("/test-db")
def test_db():
    try:
        t0 = time.perf_counter()
        db = get_connection()
        if db:
            cur = db.cursor()
            cur.execute("SELECT 1")
            cur.fetchone()
            cur.close()
            db.close()
            return jsonify({"message": "Database connected successfully!", "db_ms": round((time.perf_counter() - t0) * 1000, 1)})
    except Exception as exc:
        return jsonify({"message": f"Database connection failed: {exc}"}), 500
    return jsonify({"message": "Database connection failed!"}), 500


@app.route("/api/health")
def api_health():
    info = {
        "status": "ok",
        "vercel": IS_VERCEL,
        "has_local_tf": HAS_LOCAL_TF,
        "gemini_configured": bool(os.environ.get("GEMINI_API_KEY", "").strip()),
        "gemini_model": os.environ.get("GEMINI_MODEL", "").strip() or "gemini-3.8-flash",
        "inference_url_configured": bool(os.environ.get("ECOSORT_INFERENCE_URL", "").strip()),
        "hf_configured": bool(os.environ.get("HF_API_TOKEN", "").strip()),
    }
    if request.args.get("db") == "1":
        t0 = time.perf_counter()
        try:
            db = get_connection()
            cur = db.cursor()
            cur.execute("SELECT 1")
            cur.fetchone()
            cur.close()
            db.close()
            info["db_ms"] = round((time.perf_counter() - t0) * 1000, 1)
        except Exception as exc:
            info["db_error"] = str(exc)
    return jsonify(info)


@app.route("/register-page")
def register_page():
    return render_template("register.html")


@app.route("/login-page")
def login_page():
    return render_template("login.html")


@app.route("/admin/login")
def admin_login_page():
    return render_template("admin_login.html")


@app.route("/register", methods=["POST"])
def register():
    data = request.get_json(silent=True) or {}
    name = data.get("name", "").strip()
    email = data.get("email", "").strip().lower()
    password = data.get("password", "")

    if not name or not email or not password:
        return jsonify({"message": "All fields are required"}), 400
    if not EMAIL_REGEX.match(email):
        return jsonify({"message": "Please enter a valid email address"}), 400
    if len(password) < 8:
        return jsonify({"message": "Password must contain at least 8 characters"}), 400

    db = get_connection()
    cursor = db.cursor()
    try:
        hashed_password = generate_password_hash(password)
        cursor.execute(
            """
            INSERT INTO students (name, email, password, role, status)
            VALUES (%s, %s, %s, 'student', 'active')
            """,
            (name, email, hashed_password),
        )
        new_id = cursor.lastrowid
        _add_notification(
            cursor,
            new_id,
            "Welcome to EcoSort AI!",
            "Scan your first waste item with the Smart Camera to earn Eco-Points and unlock your first badge.",
            "welcome",
        )
        db.commit()
        return jsonify({"message": "Student registered successfully!", "student_id": new_id}), 201
    except Exception:
        db.rollback()
        return jsonify({"message": "Email may already be registered"}), 409
    finally:
        cursor.close()
        db.close()


@app.route("/login", methods=["POST"])
def login():
    data = request.get_json(silent=True) or {}
    email = data.get("email", "").strip().lower()
    password = data.get("password", "")

    if not email or not password:
        return jsonify({"message": "Email and password are required"}), 400

    db = get_connection()
    cursor = db.cursor()
    try:
        cursor.execute(
            """
            SELECT student_id, name, password, eco_points, role, status
            FROM students
            WHERE email = %s
            """,
            (email,),
        )
        student = cursor.fetchone()

        if student and check_password_hash(student[2], password):
            if student[5] != "active":
                return jsonify({"message": "This account is suspended. Contact an administrator."}), 403

            session.clear()
            session["user_id"] = student[0]
            session["user_name"] = student[1]
            session["user_email"] = email
            session["role"] = student[4] or "student"
            session["eco_points"] = int(student[3] or 0)

            return jsonify({
                "message": "Login successful!",
                "student_id": student[0],
                "name": student[1],
                "role": session["role"],
                "eco_points": student[3] or 0,
            })

        return jsonify({"message": "Invalid email or password"}), 401
    finally:
        cursor.close()
        db.close()


@app.route("/admin/login", methods=["POST"])
def admin_login():
    data = request.get_json(silent=True) or {}
    username = data.get("username", "").strip()
    password = data.get("password", "")

    if not username or not password:
        return jsonify({"message": "Username and password are required"}), 400

    db = get_connection()
    cursor = db.cursor()
    try:
        cursor.execute(
            """
            SELECT admin_id, username, password, full_name
            FROM admins
            WHERE username = %s OR email = %s
            """,
            (username, username),
        )
        admin = cursor.fetchone()

        if admin and check_password_hash(admin[2], password):
            session.clear()
            session["admin_id"] = admin[0]
            session["user_name"] = admin[3] or admin[1]
            session["role"] = "admin"
            return jsonify({
                "message": "Admin login successful!",
                "admin_id": admin[0],
                "name": session["user_name"],
                "role": "admin",
            })

        # Also support student accounts promoted to role='admin'
        cursor.execute(
            """
            SELECT student_id, name, password, role, status
            FROM students
            WHERE email = %s AND role = 'admin'
            """,
            (username.lower(),),
        )
        promoted = cursor.fetchone()
        if promoted and promoted[4] == "active" and check_password_hash(promoted[2], password):
            session.clear()
            session["user_id"] = promoted[0]
            session["admin_id"] = promoted[0]
            session["user_name"] = promoted[1]
            session["role"] = "admin"
            return jsonify({
                "message": "Admin login successful!",
                "admin_id": promoted[0],
                "name": promoted[1],
                "role": "admin",
            })

        return jsonify({"message": "Invalid administrator credentials"}), 401
    finally:
        cursor.close()
        db.close()


@app.route("/api/me")
def api_me():
    if not session.get("user_id") and session.get("role") != "admin":
        return jsonify({"authenticated": False}), 401

    sid = session.get("user_id")
    eco_points = session.get("eco_points")
    if sid and eco_points is None:
        db = get_connection()
        cur = db.cursor()
        try:
            cur.execute("SELECT eco_points FROM students WHERE student_id = %s", (sid,))
            row = cur.fetchone()
            eco_points = int(row[0] or 0) if row else 0
            session["eco_points"] = eco_points
        finally:
            cur.close()
            db.close()

    eco_points = int(eco_points or 0)
    return jsonify({
        "authenticated": True,
        "student_id": sid,
        "admin_id": session.get("admin_id"),
        "name": session.get("user_name"),
        "role": session.get("role", "student"),
        "eco_points": eco_points,
        "level": compute_user_level(eco_points),
    })


@app.route("/logout")
def logout():
    session.clear()
    return render_template("logout.html")


# ---------------------------------------------------------------------------
# Authenticated User Page Routes
# ---------------------------------------------------------------------------

@app.route("/dashboard")
@login_required
def dashboard():
    if session.get("role") == "admin" and not session.get("user_id"):
        return redirect(url_for("admin_panel"))
    return render_template("dashboard.html")


@app.route("/detect")
@login_required
def detect():
    return render_template("detect.html", categories=ALL_TEN_CATEGORIES)


@app.route("/disposal-guide")
@login_required
def disposal_guide():
    return render_template("disposal_guide.html")


@app.route("/my-points")
@login_required
def my_points():
    return render_template("points.html")


@app.route("/challenges")
@login_required
def challenges_page():
    return render_template("challenges.html")


@app.route("/leaderboard")
@login_required
def leaderboard_page():
    return render_template("leaderboard.html")


@app.route("/history")
@login_required
def history():
    return render_template("history.html")


@app.route("/assistant")
@login_required
def assistant_page():
    return render_template("assistant.html")


@app.route("/collections")
@login_required
def collections_page():
    return render_template("collections.html")


@app.route("/awareness")
@login_required
def awareness():
    return render_template("awareness.html")


@app.route("/admin")
@admin_required
def admin_panel():
    return render_template("admin.html")


# ---------------------------------------------------------------------------
# Smart AI Waste Detection API
# ---------------------------------------------------------------------------

@app.route("/predict", methods=["POST"])
def predict():
    if "image" not in request.files:
        return jsonify({"message": "Please upload or capture an image"}), 400

    image_file = request.files["image"]
    student_id = _resolve_active_student_id()

    if not student_id:
        form_sid = request.form.get("student_id")
        if form_sid and str(form_sid).isdigit() and session.get("role") == "admin":
            student_id = int(form_sid)
        else:
            return jsonify({"message": "Please login first"}), 401

    if image_file.filename == "":
        return jsonify({"message": "No image selected"}), 400

    filename = secure_filename(image_file.filename) or "capture.jpg"
    extension = Path(filename).suffix.lower() or ".jpg"
    if extension not in ALLOWED_EXTENSIONS:
        return jsonify({"message": "Please upload JPG, PNG, or WEBP images"}), 400

    raw_bytes = image_file.read()
    if not raw_bytes:
        return jsonify({"message": "Uploaded image is empty"}), 400
    if len(raw_bytes) > 10 * 1024 * 1024:
        return jsonify({"message": "Image exceeds 10 MB size limit"}), 400

    # Verify actual image integrity
    try:
        with Image.open(io.BytesIO(raw_bytes)) as test_img:
            test_img.verify()
    except Exception:
        return jsonify({"message": "Invalid or corrupted image file"}), 400

    image_hash = hashlib.sha256(raw_bytes).hexdigest()
    source_type = request.form.get("source_type", "upload")
    if source_type not in ("upload", "camera"):
        source_type = "upload"

    saved_filename = f"{uuid.uuid4()}{extension}"
    image_path = UPLOAD_FOLDER / saved_filename
    image_path.write_bytes(raw_bytes)

    db = get_connection()
    cursor = db.cursor()
    try:
        cursor.execute("SELECT student_id, eco_points, last_detection_date, streak_days FROM students WHERE student_id = %s", (student_id,))
        student = cursor.fetchone()
        if not student:
            return jsonify({"message": "Student account not found"}), 404

        # Anti-duplicate submission check (same user, same image hash already rewarded)
        cursor.execute(
            """
            SELECT COUNT(*) FROM waste_records
            WHERE student_id = %s AND image_hash = %s AND points_awarded > 0
            """,
            (student_id, image_hash),
        )
        is_duplicate = cursor.fetchone()[0] > 0

        # Run AI classification
        ai_result = classify_waste_image(image_path)
        category_name = ai_result["category"]
        cat_info = _get_category_row(cursor, category_name)

        if not cat_info:
            cat_info = {
                "slug": "non_recyclable",
                "bin_name": "CHECK LOCAL BIN",
                "bin_color": "Slate",
                "bin_hex": "#475569",
                "disposal_instructions": "Check your local waste segregation guidelines.",
                "separation_steps": "Keep wet and dry waste separate.",
                "recycling_possibilities": "Varies by local facility.",
                "environmental_benefits": "Proper sorting prevents cross-contamination.",
                "is_recyclable": 0,
                "is_reusable": 0,
                "points_value": 10,
                "impact_kg_per_item": 0.1,
                "local_rule_notes": "",
            }

        is_uncertain = bool(ai_result["is_uncertain"])

        # Award points ONLY if confident and NOT a duplicate submission
        if is_uncertain or is_duplicate:
            earned_points = 0
        else:
            earned_points = int(cat_info["points_value"])

        cursor.execute(
            """
            INSERT INTO waste_records (
                student_id, image_name, waste_category, confidence, disposal_tip,
                detected_item, category_slug, bin_name, bin_color, points_awarded,
                image_hash, is_uncertain, source_type, recyclable, reusable,
                environmental_impact, model_source
            )
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
            """,
            (
                student_id,
                saved_filename,
                category_name,
                float(ai_result["confidence"]),
                cat_info["disposal_instructions"],
                ai_result["detected_item"],
                cat_info["slug"],
                cat_info["bin_name"],
                cat_info["bin_color"],
                earned_points,
                image_hash,
                1 if is_uncertain else 0,
                source_type,
                int(cat_info["is_recyclable"]),
                int(cat_info["is_reusable"]),
                cat_info["environmental_benefits"],
                ai_result["model_source"],
            ),
        )
        record_id = cursor.lastrowid

        newly_unlocked = []
        completed_challenges = []

        if earned_points > 0:
            today = date.today()
            last_date = student[2]
            streak = int(student[3] or 0)
            if last_date is None:
                streak = 1
            elif last_date == today - timedelta(days=1):
                streak += 1
            elif last_date != today:
                streak = 1

            cursor.execute(
                """
                UPDATE students
                SET eco_points = eco_points + %s, streak_days = %s, last_detection_date = %s
                WHERE student_id = %s
                """,
                (earned_points, streak, today, student_id),
            )
            cursor.execute(
                """
                INSERT INTO points_transactions (student_id, points_delta, tx_type, reference_id, description)
                VALUES (%s, %s, 'detection', %s, %s)
                """,
                (student_id, earned_points, record_id, f"Classified {ai_result['detected_item']} ({category_name})"),
            )
            completed_challenges = _advance_challenges(cursor, student_id, cat_info["slug"])
            newly_unlocked = _evaluate_achievements(cursor, student_id)

        db.commit()

        bonus_pts = sum(int(c.get("bonus_points", 0)) for c in completed_challenges)
        total_points = int(student[1] or 0) + earned_points + bonus_pts
        if session.get("user_id") == student_id:
            session["eco_points"] = total_points

        return jsonify({
            "message": (
                "Low confidence prediction — please capture another clearer image or confirm the category manually."
                if is_uncertain
                else ("Duplicate image detected — classification shown, 0 bonus points awarded." if is_duplicate else "Waste detected successfully!")
            ),
            "record_id": record_id,
            "detected_item": ai_result["detected_item"],
            "category": category_name,
            "category_slug": cat_info["slug"],
            "confidence": ai_result["confidence"],
            "is_uncertain": is_uncertain,
            "is_duplicate": is_duplicate,
            "top_candidates": ai_result["top_candidates"],
            "model_source": ai_result["model_source"],
            "bin_name": cat_info["bin_name"],
            "bin_color": cat_info["bin_color"],
            "bin_hex": cat_info["bin_hex"],
            "disposal_tip": cat_info["disposal_instructions"],
            "separation_steps": cat_info["separation_steps"],
            "recycling_possibilities": cat_info["recycling_possibilities"],
            "environmental_impact": cat_info["environmental_benefits"],
            "local_rule_notes": cat_info["local_rule_notes"],
            "recyclable": bool(cat_info["is_recyclable"]),
            "reusable": bool(cat_info["is_reusable"]),
            "earned_points": earned_points,
            "total_points": total_points,
            "level": compute_user_level(total_points),
            "newly_unlocked_badges": newly_unlocked,
            "completed_challenges": completed_challenges,
            "image_url": f"/static/uploads/{saved_filename}",
        })
    except InferenceNotConfiguredError as exc:
        db.rollback()
        return jsonify({"message": str(exc)}), 503
    except Exception as exc:
        db.rollback()
        return jsonify({"message": f"Detection failed: {exc}"}), 500
    finally:
        cursor.close()
        db.close()


@app.route("/api/detections/<int:record_id>/confirm-category", methods=["POST"])
@login_required
def confirm_manual_category(record_id):
    data = request.get_json(silent=True) or {}
    selected_category = data.get("category", "").strip()
    if selected_category not in ALL_TEN_CATEGORIES:
        return jsonify({"message": "Please select a valid waste category"}), 400

    student_id = _resolve_active_student_id()
    db = get_connection()
    cursor = db.cursor(dictionary=True)
    try:
        cursor.execute("SELECT * FROM waste_records WHERE record_id = %s", (record_id,))
        rec = cursor.fetchone()
        if not rec:
            return jsonify({"message": "Detection record not found"}), 404
        if session.get("role") != "admin" and rec["student_id"] != student_id:
            return jsonify({"message": "Unauthorized"}), 403

        target_sid = rec["student_id"]
        cat_info = _get_category_row(cursor, selected_category)
        if not cat_info:
            return jsonify({"message": "Category metadata not found"}), 404

        # Prevent duplicate image abuse even on manual confirmation
        cursor.execute(
            """
            SELECT COUNT(*) AS cnt FROM waste_records
            WHERE student_id = %s AND image_hash = %s AND points_awarded > 0 AND record_id != %s
            """,
            (target_sid, rec.get("image_hash"), record_id),
        )
        is_duplicate = cursor.fetchone()["cnt"] > 0

        earned_points = 0
        if rec["points_awarded"] == 0 and not is_duplicate:
            earned_points = int(cat_info["points_value"])

        cursor.execute(
            """
            UPDATE waste_records
            SET waste_category = %s,
                manual_category = %s,
                category_slug = %s,
                bin_name = %s,
                bin_color = %s,
                disposal_tip = %s,
                environmental_impact = %s,
                recyclable = %s,
                reusable = %s,
                is_uncertain = 0,
                points_awarded = points_awarded + %s
            WHERE record_id = %s
            """,
            (
                selected_category,
                selected_category,
                cat_info["slug"],
                cat_info["bin_name"],
                cat_info["bin_color"],
                cat_info["disposal_instructions"],
                cat_info["environmental_benefits"],
                int(cat_info["is_recyclable"]),
                int(cat_info["is_reusable"]),
                earned_points,
                record_id,
            ),
        )

        # Use non-dict cursor for gamification helpers
        plain_cur = db.cursor()
        newly_unlocked = []
        completed_challenges = []
        if earned_points > 0:
            plain_cur.execute(
                "UPDATE students SET eco_points = eco_points + %s WHERE student_id = %s",
                (earned_points, target_sid),
            )
            plain_cur.execute(
                """
                INSERT INTO points_transactions (student_id, points_delta, tx_type, reference_id, description)
                VALUES (%s, %s, 'manual_classification', %s, %s)
                """,
                (target_sid, earned_points, record_id, f"Confirmed category: {selected_category}"),
            )
            completed_challenges = _advance_challenges(plain_cur, target_sid, cat_info["slug"])
            newly_unlocked = _evaluate_achievements(plain_cur, target_sid)
        plain_cur.close()

        db.commit()

        cursor.execute("SELECT eco_points FROM students WHERE student_id = %s", (target_sid,))
        total_points = int(cursor.fetchone()["eco_points"] or 0)
        if session.get("user_id") == target_sid:
            session["eco_points"] = total_points

        return jsonify({
            "message": (
                "Category confirmed! Duplicate image detected so 0 extra points awarded."
                if is_duplicate and earned_points == 0
                else f"Category confirmed as {selected_category}!"
            ),
            "category": selected_category,
            "bin_name": cat_info["bin_name"],
            "bin_color": cat_info["bin_color"],
            "bin_hex": cat_info["bin_hex"],
            "disposal_tip": cat_info["disposal_instructions"],
            "separation_steps": cat_info["separation_steps"],
            "recycling_possibilities": cat_info["recycling_possibilities"],
            "environmental_impact": cat_info["environmental_benefits"],
            "recyclable": bool(cat_info["is_recyclable"]),
            "reusable": bool(cat_info["is_reusable"]),
            "earned_points": earned_points,
            "total_points": total_points,
            "newly_unlocked_badges": newly_unlocked,
            "completed_challenges": completed_challenges,
        })
    except Exception as exc:
        db.rollback()
        return jsonify({"message": str(exc)}), 500
    finally:
        cursor.close()
        db.close()


# ---------------------------------------------------------------------------
# User Dashboard, Points, History, Categories, Challenges & Rewards APIs
# ---------------------------------------------------------------------------

@app.route("/student-points/<int:student_id>")
def student_points(student_id):
    db = get_connection()
    cursor = db.cursor()
    try:
        cursor.execute("SELECT eco_points, name FROM students WHERE student_id = %s", (student_id,))
        row = cursor.fetchone()
        if not row:
            return jsonify({"message": "Student not found"}), 404
        pts = int(row[0] or 0)
        return jsonify({
            "total_points": pts,
            "eco_points": pts,
            "name": row[1],
            "level": compute_user_level(pts),
        })
    finally:
        cursor.close()
        db.close()


@app.route("/api/dashboard-stats")
@login_required
def api_dashboard_stats():
    student_id = _resolve_active_student_id()
    if not student_id:
        return jsonify({"message": "Student session required"}), 400

    db = get_connection()
    cursor = db.cursor(dictionary=True)
    try:
        cursor.execute(
            "SELECT student_id, name, email, eco_points, streak_days, created_at FROM students WHERE student_id = %s",
            (student_id,),
        )
        user = cursor.fetchone()
        if not user:
            return jsonify({"message": "User not found"}), 404

        eco_points = int(user["eco_points"] or 0)

        # Category counts & transparent weight calculation from waste_categories.impact_kg_per_item
        cursor.execute(
            """
            SELECT
                COUNT(*) AS total_classified,
                SUM(CASE WHEN COALESCE(wr.category_slug, LOWER(wr.waste_category)) IN ('recyclable', 'plastic', 'paper', 'metal', 'glass', 'cardboard') THEN 1 ELSE 0 END) AS recyclable_count,
                SUM(CASE WHEN COALESCE(wr.category_slug, LOWER(wr.waste_category)) IN ('organic', 'biodegradable') THEN 1 ELSE 0 END) AS biodegradable_count,
                SUM(CASE WHEN COALESCE(wr.category_slug, LOWER(wr.waste_category)) IN ('ewaste', 'hazardous') THEN 1 ELSE 0 END) AS ewaste_hazardous_count,
                SUM(CASE WHEN COALESCE(wr.category_slug, LOWER(wr.waste_category)) IN ('non_recyclable', 'trash') THEN 1 ELSE 0 END) AS non_recyclable_count,
                SUM(CASE WHEN wr.is_uncertain = 0 THEN COALESCE(wc.impact_kg_per_item, 0.2) ELSE 0 END) AS estimated_sorted_kg,
                SUM(CASE WHEN wr.is_uncertain = 0 AND COALESCE(wr.category_slug, LOWER(wr.waste_category)) IN ('recyclable', 'plastic', 'paper', 'metal', 'glass', 'cardboard') THEN COALESCE(wc.impact_kg_per_item, 0.2) ELSE 0 END) AS recyclable_kg
            FROM waste_records wr
            LEFT JOIN waste_categories wc
              ON LOWER(wc.name) = LOWER(wr.waste_category) OR LOWER(wc.slug) = LOWER(wr.category_slug)
            WHERE wr.student_id = %s
            """,
            (student_id,),
        )
        agg = cursor.fetchone()

        # Breakdown by category
        cursor.execute(
            """
            SELECT waste_category, COUNT(*) AS count
            FROM waste_records
            WHERE student_id = %s
            GROUP BY waste_category
            ORDER BY count DESC
            """,
            (student_id,),
        )
        category_breakdown = cursor.fetchall()

        # Weekly activity (last 7 days)
        cursor.execute(
            """
            SELECT DATE(created_at) AS day_date, COUNT(*) AS scans, COALESCE(SUM(points_awarded), 0) AS points
            FROM waste_records
            WHERE student_id = %s AND created_at >= DATE_SUB(CURDATE(), INTERVAL 6 DAY)
            GROUP BY DATE(created_at)
            ORDER BY day_date ASC
            """,
            (student_id,),
        )
        weekly_map = {str(r["day_date"]): {"scans": int(r["scans"]), "points": int(r["points"])} for r in cursor.fetchall()}
        weekly_activity = []
        for i in range(6, -1, -1):
            d = date.today() - timedelta(days=i)
            key = d.strftime("%Y-%m-%d")
            entry = weekly_map.get(key, {"scans": 0, "points": 0})
            weekly_activity.append({"label": d.strftime("%a %d"), "date": key, **entry})

        # Monthly activity (last 6 months)
        cursor.execute(
            """
            SELECT DATE_FORMAT(created_at, '%Y-%m') AS ym, COUNT(*) AS scans, COALESCE(SUM(points_awarded), 0) AS points
            FROM waste_records
            WHERE student_id = %s AND created_at >= DATE_SUB(CURDATE(), INTERVAL 6 MONTH)
            GROUP BY ym
            ORDER BY ym ASC
            """,
            (student_id,),
        )
        monthly_activity = [
            {"label": r["ym"], "scans": int(r["scans"]), "points": int(r["points"])}
            for r in cursor.fetchall()
        ]

        # Recent detections
        cursor.execute(
            """
            SELECT record_id, image_name, detected_item, waste_category, confidence,
                   bin_name, bin_color, disposal_tip, points_awarded, is_uncertain, source_type, created_at
            FROM waste_records
            WHERE student_id = %s
            ORDER BY created_at DESC
            LIMIT 6
            """,
            (student_id,),
        )
        recent_records = cursor.fetchall()
        for r in recent_records:
            r["created_at"] = str(r["created_at"])
            r["image_url"] = f"/static/uploads/{r['image_name']}" if r["image_name"] else None

        # Achievements
        cursor.execute(
            """
            SELECT a.achievement_id, a.code, a.title, a.description, a.icon, a.badge_color,
                   ua.earned_at IS NOT NULL AS unlocked, ua.earned_at
            FROM achievements a
            LEFT JOIN user_achievements ua ON ua.achievement_id = a.achievement_id AND ua.student_id = %s
            ORDER BY unlocked DESC, a.achievement_id ASC
            """,
            (student_id,),
        )
        achievements = cursor.fetchall()
        for a in achievements:
            a["unlocked"] = bool(a["unlocked"])
            a["earned_at"] = str(a["earned_at"]) if a["earned_at"] else None

        # Unread notifications
        cursor.execute(
            """
            SELECT notification_id, title, message, notif_type, is_read, created_at
            FROM notifications
            WHERE student_id = %s
            ORDER BY created_at DESC
            LIMIT 8
            """,
            (student_id,),
        )
        notifications = cursor.fetchall()
        for n in notifications:
            n["is_read"] = bool(n["is_read"])
            n["created_at"] = str(n["created_at"])

        total_sorted_kg = round(float(agg["estimated_sorted_kg"] or 0.0), 2)
        recyclable_kg = round(float(agg["recyclable_kg"] or 0.0), 2)

        return jsonify({
            "user": {
                "student_id": user["student_id"],
                "name": user["name"],
                "email": user["email"],
                "eco_points": eco_points,
                "streak_days": int(user["streak_days"] or 0),
                "level": compute_user_level(eco_points),
            },
            "metrics": {
                "total_classified": int(agg["total_classified"] or 0),
                "recyclable_count": int(agg["recyclable_count"] or 0),
                "biodegradable_count": int(agg["biodegradable_count"] or 0),
                "ewaste_hazardous_count": int(agg["ewaste_hazardous_count"] or 0),
                "non_recyclable_count": int(agg["non_recyclable_count"] or 0),
            },
            "impact": {
                "total_sorted_kg": total_sorted_kg,
                "recyclable_kg": recyclable_kg,
                "formula_note": "Calculated transparently by summing each verified classification against its configured per-item average weight (waste_categories.impact_kg_per_item). Uncertain scans are excluded.",
            },
            "category_breakdown": category_breakdown,
            "weekly_activity": weekly_activity,
            "monthly_activity": monthly_activity,
            "recent_records": recent_records,
            "achievements": achievements,
            "notifications": notifications,
        })
    finally:
        cursor.close()
        db.close()


@app.route("/api/categories")
def api_categories():
    cached = _cache_get("categories_list")
    if cached is not None:
        return jsonify(cached)
    db = get_connection()
    cursor = db.cursor(dictionary=True)
    try:
        cursor.execute(
            "SELECT * FROM waste_categories WHERE is_active = 1 ORDER BY category_id ASC"
        )
        return jsonify(_cache_set("categories_list", cursor.fetchall(), 120))
    finally:
        cursor.close()
        db.close()


@app.route("/api/history")
@app.route("/api/history/<int:student_id>")
def get_history(student_id=None):
    session_sid = _resolve_active_student_id()
    if session.get("role") == "admin" and student_id is not None:
        target_sid = student_id
    elif session_sid is not None:
        target_sid = session_sid
    elif student_id is not None:
        return jsonify({"message": "Please login to view detection history"}), 401
    else:
        return jsonify({"message": "Authentication required"}), 401

    q = request.args.get("q", "").strip()
    category = request.args.get("category", "").strip()
    source = request.args.get("source", "").strip()

    db = get_connection()
    cursor = db.cursor(dictionary=True)
    try:
        sql = """
            SELECT record_id, student_id, image_name, detected_item, waste_category,
                   category_slug, confidence, bin_name, bin_color, disposal_tip,
                   environmental_impact, recyclable, reusable, points_awarded,
                   is_uncertain, manual_category, source_type, model_source, created_at
            FROM waste_records
            WHERE student_id = %s
        """
        params = [target_sid]

        if category:
            sql += " AND LOWER(waste_category) = LOWER(%s)"
            params.append(category)
        if source in ("upload", "camera"):
            sql += " AND source_type = %s"
            params.append(source)
        if q:
            sql += " AND (waste_category LIKE %s OR detected_item LIKE %s OR disposal_tip LIKE %s)"
            like_q = f"%{q}%"
            params.extend([like_q, like_q, like_q])

        sql += " ORDER BY created_at DESC"
        cursor.execute(sql, tuple(params))
        records = cursor.fetchall()

        for record in records:
            record["created_at"] = str(record["created_at"])
            record["image_url"] = f"/static/uploads/{record['image_name']}" if record["image_name"] else None
            record["is_uncertain"] = bool(record["is_uncertain"])
            record["recyclable"] = bool(record["recyclable"])
            record["reusable"] = bool(record["reusable"])

        return jsonify(records)
    finally:
        cursor.close()
        db.close()


@app.route("/api/history/record/<int:record_id>", methods=["DELETE"])
@login_required
def delete_history_record(record_id):
    student_id = _resolve_active_student_id()
    db = get_connection()
    cursor = db.cursor(dictionary=True)
    try:
        cursor.execute("SELECT record_id, student_id, image_name FROM waste_records WHERE record_id = %s", (record_id,))
        rec = cursor.fetchone()
        if not rec:
            return jsonify({"message": "Record not found"}), 404
        if session.get("role") != "admin" and rec["student_id"] != student_id:
            return jsonify({"message": "You can only delete your own records"}), 403

        cursor.execute("DELETE FROM waste_records WHERE record_id = %s", (record_id,))

        if rec["image_name"]:
            cursor.execute("SELECT COUNT(*) AS cnt FROM waste_records WHERE image_name = %s", (rec["image_name"],))
            if cursor.fetchone()["cnt"] == 0:
                img_path = UPLOAD_FOLDER / rec["image_name"]
                if img_path.exists():
                    img_path.unlink(missing_ok=True)

        db.commit()
        return jsonify({"message": "Detection record deleted successfully."})
    except Exception as exc:
        db.rollback()
        return jsonify({"message": str(exc)}), 500
    finally:
        cursor.close()
        db.close()


@app.route("/api/gamification")
@login_required
def api_gamification():
    student_id = _resolve_active_student_id()
    db = get_connection()
    cursor = db.cursor(dictionary=True)
    try:
        user_info = {"eco_points": 0, "name": session.get("user_name", "User"), "level": compute_user_level(0)}
        transactions = []
        redemptions = []
        achievements = []
        user_ch_map = {}

        if student_id:
            cursor.execute("SELECT eco_points, name, streak_days FROM students WHERE student_id = %s", (student_id,))
            u = cursor.fetchone()
            if u:
                pts = int(u["eco_points"] or 0)
                user_info = {
                    "student_id": student_id,
                    "name": u["name"],
                    "eco_points": pts,
                    "streak_days": int(u["streak_days"] or 0),
                    "level": compute_user_level(pts),
                }

            cursor.execute(
                """
                SELECT tx_id, points_delta, tx_type, description, created_at
                FROM points_transactions
                WHERE student_id = %s
                ORDER BY created_at DESC
                LIMIT 25
                """,
                (student_id,),
            )
            transactions = cursor.fetchall()
            for t in transactions:
                t["created_at"] = str(t["created_at"])

            cursor.execute(
                """
                SELECT rr.redemption_id, rr.points_spent, rr.redemption_code, rr.status, rr.created_at,
                       r.title, r.category
                FROM reward_redemptions rr
                JOIN rewards r ON r.reward_id = rr.reward_id
                WHERE rr.student_id = %s
                ORDER BY rr.created_at DESC
                """,
                (student_id,),
            )
            redemptions = cursor.fetchall()
            for rd in redemptions:
                rd["created_at"] = str(rd["created_at"])

            cursor.execute(
                """
                SELECT a.*, ua.earned_at IS NOT NULL AS unlocked, ua.earned_at
                FROM achievements a
                LEFT JOIN user_achievements ua ON ua.achievement_id = a.achievement_id AND ua.student_id = %s
                ORDER BY unlocked DESC, a.achievement_id ASC
                """,
                (student_id,),
            )
            achievements = cursor.fetchall()
            for a in achievements:
                a["unlocked"] = bool(a["unlocked"])
                a["earned_at"] = str(a["earned_at"]) if a["earned_at"] else None

            cursor.execute("SELECT challenge_id, period_key, progress_count, status FROM user_challenges WHERE student_id = %s", (student_id,))
            for uc in cursor.fetchall():
                user_ch_map[(uc["challenge_id"], uc["period_key"])] = uc

        cursor.execute("SELECT * FROM challenges WHERE is_active = 1 ORDER BY challenge_type ASC, challenge_id ASC")
        challenges = cursor.fetchall()
        for c in challenges:
            p_key = _current_period_key(c["challenge_type"])
            uc = user_ch_map.get((c["challenge_id"], p_key))
            c["period_key"] = p_key
            c["joined"] = uc is not None
            c["progress_count"] = int(uc["progress_count"]) if uc else 0
            c["user_status"] = uc["status"] if uc else "not_joined"
            c["created_at"] = str(c["created_at"])

        cursor.execute("SELECT * FROM rewards WHERE is_active = 1 ORDER BY points_cost ASC")
        rewards = cursor.fetchall()
        for rw in rewards:
            rw["created_at"] = str(rw["created_at"])

        cursor.execute(
            """
            SELECT s.student_id, s.name, s.eco_points,
                   COUNT(DISTINCT CASE WHEN wr.is_uncertain = 0 THEN wr.record_id END) AS verified_scans,
                   COUNT(DISTINCT ua.achievement_id) AS badge_count
            FROM students s
            LEFT JOIN waste_records wr ON wr.student_id = s.student_id
            LEFT JOIN user_achievements ua ON ua.student_id = s.student_id
            WHERE s.status = 'active'
            GROUP BY s.student_id, s.name, s.eco_points
            ORDER BY s.eco_points DESC, verified_scans DESC
            LIMIT 20
            """
        )
        leaderboard = cursor.fetchall()
        for idx, row in enumerate(leaderboard, start=1):
            row["rank"] = idx
            row["level"] = compute_user_level(row["eco_points"])

        return jsonify({
            "user": user_info,
            "transactions": transactions,
            "redemptions": redemptions,
            "achievements": achievements,
            "challenges": challenges,
            "rewards": rewards,
            "leaderboard": leaderboard,
        })
    finally:
        cursor.close()
        db.close()


@app.route("/api/challenges/<int:challenge_id>/join", methods=["POST"])
@login_required
def join_challenge(challenge_id):
    student_id = _resolve_active_student_id()
    if not student_id:
        return jsonify({"message": "Student login required"}), 401

    db = get_connection()
    cursor = db.cursor(dictionary=True)
    try:
        cursor.execute("SELECT * FROM challenges WHERE challenge_id = %s AND is_active = 1", (challenge_id,))
        ch = cursor.fetchone()
        if not ch:
            return jsonify({"message": "Challenge not found or inactive"}), 404

        period_key = _current_period_key(ch["challenge_type"])
        cursor.execute(
            """
            INSERT IGNORE INTO user_challenges (student_id, challenge_id, progress_count, status, period_key)
            VALUES (%s, %s, 0, 'joined', %s)
            """,
            (student_id, challenge_id, period_key),
        )
        db.commit()
        return jsonify({"message": f"Joined challenge: {ch['title']}", "period_key": period_key})
    except Exception as exc:
        db.rollback()
        return jsonify({"message": str(exc)}), 500
    finally:
        cursor.close()
        db.close()


@app.route("/api/rewards/<int:reward_id>/redeem", methods=["POST"])
@login_required
def redeem_reward(reward_id):
    student_id = _resolve_active_student_id()
    if not student_id:
        return jsonify({"message": "Student login required"}), 401

    db = get_connection()
    cursor = db.cursor(dictionary=True)
    try:
        cursor.execute("SELECT * FROM rewards WHERE reward_id = %s AND is_active = 1 FOR UPDATE", (reward_id,))
        reward = cursor.fetchone()
        if not reward:
            return jsonify({"message": "Reward not found"}), 404
        if int(reward["stock"]) <= 0:
            return jsonify({"message": "This reward is currently out of stock"}), 400

        cursor.execute("SELECT eco_points FROM students WHERE student_id = %s FOR UPDATE", (student_id,))
        student = cursor.fetchone()
        if not student:
            return jsonify({"message": "Student not found"}), 404

        cost = int(reward["points_cost"])
        if int(student["eco_points"] or 0) < cost:
            return jsonify({"message": f"You need {cost} Eco-Points to redeem this reward."}), 400

        code = "ECO-" + secrets.token_hex(4).upper()
        cursor.execute("UPDATE students SET eco_points = eco_points - %s WHERE student_id = %s", (cost, student_id))
        cursor.execute("UPDATE rewards SET stock = stock - 1 WHERE reward_id = %s", (reward_id,))
        cursor.execute(
            """
            INSERT INTO reward_redemptions (student_id, reward_id, points_spent, redemption_code, status)
            VALUES (%s, %s, %s, %s, 'redeemed')
            """,
            (student_id, reward_id, cost, code),
        )
        redemption_id = cursor.lastrowid
        cursor.execute(
            """
            INSERT INTO points_transactions (student_id, points_delta, tx_type, reference_id, description)
            VALUES (%s, %s, 'redemption', %s, %s)
            """,
            (student_id, -cost, redemption_id, f"Redeemed reward: {reward['title']}"),
        )

        plain_cur = db.cursor()
        _add_notification(
            plain_cur,
            student_id,
            f"Reward Redeemed: {reward['title']}",
            f"Your voucher code is {code}. Present it at the EcoSort campus desk.",
            "reward",
        )
        plain_cur.close()
        db.commit()

        cursor.execute("SELECT eco_points FROM students WHERE student_id = %s", (student_id,))
        remaining = int(cursor.fetchone()["eco_points"] or 0)
        if session.get("user_id") == student_id:
            session["eco_points"] = remaining

        return jsonify({
            "message": f"Successfully redeemed {reward['title']}!",
            "redemption_code": code,
            "remaining_points": remaining,
        })
    except Exception as exc:
        db.rollback()
        return jsonify({"message": str(exc)}), 500
    finally:
        cursor.close()
        db.close()


@app.route("/api/collections")
def api_collections():
    cached = _cache_get("collections_list")
    if cached is not None:
        return jsonify(cached)
    db = get_connection()
    cursor = db.cursor(dictionary=True)
    try:
        cursor.execute("SELECT * FROM collection_schedules WHERE is_active = 1 ORDER BY schedule_id ASC")
        rows = cursor.fetchall()
        for r in rows:
            r["updated_at"] = str(r["updated_at"])
        return jsonify(_cache_set("collections_list", rows, 120))
    finally:
        cursor.close()
        db.close()


@app.route("/api/notifications/read", methods=["POST"])
@login_required
def mark_notifications_read():
    student_id = _resolve_active_student_id()
    if not student_id:
        return jsonify({"ok": True})
    db = get_connection()
    cursor = db.cursor()
    try:
        cursor.execute("UPDATE notifications SET is_read = 1 WHERE student_id = %s", (student_id,))
        db.commit()
        return jsonify({"ok": True})
    finally:
        cursor.close()
        db.close()


# ---------------------------------------------------------------------------
# AI Recycling Assistant API
# ---------------------------------------------------------------------------

@app.route("/api/assistant/history")
@login_required
def assistant_history():
    student_id = _resolve_active_student_id()
    if not student_id:
        return jsonify([])
    db = get_connection()
    cursor = db.cursor(dictionary=True)
    try:
        cursor.execute(
            """
            SELECT chat_id, user_message, bot_reply, created_at
            FROM chat_logs
            WHERE student_id = %s
            ORDER BY created_at DESC
            LIMIT 20
            """,
            (student_id,),
        )
        rows = cursor.fetchall()
        rows.reverse()
        for r in rows:
            r["created_at"] = str(r["created_at"])
        return jsonify(rows)
    finally:
        cursor.close()
        db.close()


@app.route("/api/assistant/chat", methods=["POST"])
@login_required
def assistant_chat():
    data = request.get_json(silent=True) or {}
    message = data.get("message", "").strip()
    if not message:
        return jsonify({"message": "Please enter a question"}), 400

    student_id = _resolve_active_student_id()
    db = get_connection()
    cursor = db.cursor(dictionary=True)
    try:
        cursor.execute("SELECT * FROM waste_categories WHERE is_active = 1")
        categories = cursor.fetchall()
        cursor.execute("SELECT * FROM collection_schedules WHERE is_active = 1")
        schedules = cursor.fetchall()

        user_stats = {"name": session.get("user_name", "User"), "eco_points": 0, "total_detections": 0, "level_title": "Eco Seedling"}
        if student_id:
            cursor.execute("SELECT name, eco_points FROM students WHERE student_id = %s", (student_id,))
            u = cursor.fetchone()
            cursor.execute("SELECT COUNT(*) AS cnt FROM waste_records WHERE student_id = %s", (student_id,))
            cnt = cursor.fetchone()["cnt"]
            if u:
                pts = int(u["eco_points"] or 0)
                user_stats = {
                    "name": u["name"],
                    "eco_points": pts,
                    "total_detections": int(cnt or 0),
                    "level_title": compute_user_level(pts)["title"],
                }

        reply = generate_assistant_reply(message, categories, schedules, user_stats)

        if student_id:
            cursor.execute(
                "INSERT INTO chat_logs (student_id, user_message, bot_reply) VALUES (%s, %s, %s)",
                (student_id, message, reply),
            )
            db.commit()

        return jsonify({"reply": reply, "timestamp": datetime.now().strftime("%H:%M")})
    finally:
        cursor.close()
        db.close()


# ---------------------------------------------------------------------------
# Admin Panel APIs (RBAC Protected)
# ---------------------------------------------------------------------------

@app.route("/api/admin/overview")
@admin_required
def admin_overview():
    db = get_connection()
    cursor = db.cursor(dictionary=True)
    try:
        cursor.execute("SELECT COUNT(*) AS total_users FROM students")
        total_users = cursor.fetchone()["total_users"]

        cursor.execute("SELECT COUNT(*) AS total_detections, SUM(CASE WHEN is_uncertain = 1 THEN 1 ELSE 0 END) AS uncertain_count FROM waste_records")
        det = cursor.fetchone()

        cursor.execute("SELECT COALESCE(SUM(eco_points), 0) AS total_points FROM students")
        total_points = int(cursor.fetchone()["total_points"] or 0)

        cursor.execute("SELECT COUNT(*) AS total_redemptions FROM reward_redemptions")
        total_redemptions = cursor.fetchone()["total_redemptions"]

        cursor.execute(
            """
            SELECT waste_category, COUNT(*) AS count, ROUND(AVG(confidence), 1) AS avg_conf
            FROM waste_records
            GROUP BY waste_category
            ORDER BY count DESC
            """
        )
        category_stats = cursor.fetchall()

        cursor.execute(
            """
            SELECT DATE(created_at) AS day_date, COUNT(*) AS count
            FROM waste_records
            WHERE created_at >= DATE_SUB(CURDATE(), INTERVAL 13 DAY)
            GROUP BY DATE(created_at)
            ORDER BY day_date ASC
            """
        )
        daily_trend = [{"date": str(r["day_date"]), "count": int(r["count"])} for r in cursor.fetchall()]

        cursor.execute("SELECT student_id, name, email, eco_points, role, status, created_at FROM students ORDER BY eco_points DESC LIMIT 10")
        top_users = cursor.fetchall()
        for u in top_users:
            u["created_at"] = str(u["created_at"])

        return jsonify({
            "kpis": {
                "total_users": int(total_users),
                "total_detections": int(det["total_detections"] or 0),
                "uncertain_count": int(det["uncertain_count"] or 0),
                "total_points": total_points,
                "total_redemptions": int(total_redemptions),
            },
            "category_stats": category_stats,
            "daily_trend": daily_trend,
            "top_users": top_users,
        })
    finally:
        cursor.close()
        db.close()


@app.route("/api/admin/users")
@admin_required
def admin_users():
    db = get_connection()
    cursor = db.cursor(dictionary=True)
    try:
        cursor.execute(
            """
            SELECT s.student_id, s.name, s.email, s.eco_points, s.role, s.status, s.streak_days, s.created_at,
                   COUNT(wr.record_id) AS scan_count
            FROM students s
            LEFT JOIN waste_records wr ON wr.student_id = s.student_id
            GROUP BY s.student_id, s.name, s.email, s.eco_points, s.role, s.status, s.streak_days, s.created_at
            ORDER BY s.created_at DESC
            """
        )
        rows = cursor.fetchall()
        for r in rows:
            r["created_at"] = str(r["created_at"])
        return jsonify(rows)
    finally:
        cursor.close()
        db.close()


@app.route("/api/admin/users/<int:student_id>", methods=["PATCH"])
@admin_required
def admin_update_user(student_id):
    data = request.get_json(silent=True) or {}
    db = get_connection()
    cursor = db.cursor()
    try:
        if "status" in data and data["status"] in ("active", "suspended"):
            cursor.execute("UPDATE students SET status = %s WHERE student_id = %s", (data["status"], student_id))
        if "role" in data and data["role"] in ("student", "admin"):
            cursor.execute("UPDATE students SET role = %s WHERE student_id = %s", (data["role"], student_id))
        if "points_delta" in data:
            delta = int(data["points_delta"])
            if delta != 0:
                cursor.execute("UPDATE students SET eco_points = GREATEST(0, eco_points + %s) WHERE student_id = %s", (delta, student_id))
                cursor.execute(
                    "INSERT INTO points_transactions (student_id, points_delta, tx_type, description) VALUES (%s, %s, 'admin_adjustment', %s)",
                    (student_id, delta, data.get("reason", "Admin points adjustment")),
                )
        db.commit()
        return jsonify({"message": "User updated successfully"})
    except Exception as exc:
        db.rollback()
        return jsonify({"message": str(exc)}), 500
    finally:
        cursor.close()
        db.close()


@app.route("/api/admin/detections")
@admin_required
def admin_detections():
    db = get_connection()
    cursor = db.cursor(dictionary=True)
    try:
        cursor.execute(
            """
            SELECT wr.*, s.name AS student_name, s.email AS student_email
            FROM waste_records wr
            LEFT JOIN students s ON s.student_id = wr.student_id
            ORDER BY wr.created_at DESC
            LIMIT 100
            """
        )
        rows = cursor.fetchall()
        for r in rows:
            r["created_at"] = str(r["created_at"])
            r["image_url"] = f"/static/uploads/{r['image_name']}" if r["image_name"] else None
            r["is_uncertain"] = bool(r["is_uncertain"])
        return jsonify(rows)
    finally:
        cursor.close()
        db.close()


@app.route("/api/admin/categories/<int:category_id>", methods=["PUT"])
@admin_required
def admin_update_category(category_id):
    data = request.get_json(silent=True) or {}
    db = get_connection()
    cursor = db.cursor()
    try:
        cursor.execute(
            """
            UPDATE waste_categories
            SET bin_name = %s, bin_color = %s, disposal_instructions = %s,
                local_rule_notes = %s, points_value = %s
            WHERE category_id = %s
            """,
            (
                data.get("bin_name", "BLUE BIN"),
                data.get("bin_color", "Blue"),
                data.get("disposal_instructions", ""),
                data.get("local_rule_notes", ""),
                int(data.get("points_value", 10)),
                category_id,
            ),
        )
        db.commit()
        _cache_clear("categories_list")
        return jsonify({"message": "Category disposal rule updated!"})
    except Exception as exc:
        db.rollback()
        return jsonify({"message": str(exc)}), 500
    finally:
        cursor.close()
        db.close()


@app.route("/api/admin/challenges", methods=["GET", "POST"])
@admin_required
def admin_challenges():
    db = get_connection()
    cursor = db.cursor(dictionary=True)
    try:
        if request.method == "GET":
            cursor.execute("SELECT * FROM challenges ORDER BY challenge_id DESC")
            rows = cursor.fetchall()
            for r in rows:
                r["created_at"] = str(r["created_at"])
                r["is_active"] = bool(r["is_active"])
            return jsonify(rows)

        data = request.get_json(silent=True) or {}
        cursor.execute(
            """
            INSERT INTO challenges (title, description, challenge_type, target_category, target_count, bonus_points, icon, is_active)
            VALUES (%s, %s, %s, %s, %s, %s, %s, 1)
            """,
            (
                data.get("title", "New Eco Challenge"),
                data.get("description", ""),
                data.get("challenge_type", "daily"),
                data.get("target_category", "any"),
                int(data.get("target_count", 3)),
                int(data.get("bonus_points", 30)),
                data.get("icon", "target"),
            ),
        )
        db.commit()
        return jsonify({"message": "Challenge created!"}), 201
    finally:
        cursor.close()
        db.close()


@app.route("/api/admin/challenges/<int:challenge_id>", methods=["PATCH", "DELETE"])
@admin_required
def admin_challenge_item(challenge_id):
    db = get_connection()
    cursor = db.cursor()
    try:
        if request.method == "DELETE":
            cursor.execute("DELETE FROM challenges WHERE challenge_id = %s", (challenge_id,))
        else:
            data = request.get_json(silent=True) or {}
            cursor.execute("UPDATE challenges SET is_active = %s WHERE challenge_id = %s", (1 if data.get("is_active") else 0, challenge_id))
        db.commit()
        return jsonify({"message": "Challenge updated"})
    finally:
        cursor.close()
        db.close()


@app.route("/api/admin/rewards", methods=["GET", "POST"])
@admin_required
def admin_rewards():
    db = get_connection()
    cursor = db.cursor(dictionary=True)
    try:
        if request.method == "GET":
            cursor.execute("SELECT * FROM rewards ORDER BY reward_id DESC")
            rows = cursor.fetchall()
            for r in rows:
                r["created_at"] = str(r["created_at"])
                r["is_active"] = bool(r["is_active"])
            return jsonify(rows)

        data = request.get_json(silent=True) or {}
        cursor.execute(
            """
            INSERT INTO rewards (title, description, points_cost, category, stock, icon, is_active)
            VALUES (%s, %s, %s, %s, %s, %s, 1)
            """,
            (
                data.get("title", "Eco Reward"),
                data.get("description", ""),
                int(data.get("points_cost", 100)),
                data.get("category", "Voucher"),
                int(data.get("stock", 20)),
                data.get("icon", "gift"),
            ),
        )
        db.commit()
        return jsonify({"message": "Reward created!"}), 201
    finally:
        cursor.close()
        db.close()


@app.route("/api/admin/rewards/<int:reward_id>", methods=["PATCH", "DELETE"])
@admin_required
def admin_reward_item(reward_id):
    db = get_connection()
    cursor = db.cursor()
    try:
        if request.method == "DELETE":
            cursor.execute("DELETE FROM rewards WHERE reward_id = %s", (reward_id,))
        else:
            data = request.get_json(silent=True) or {}
            if "is_active" in data:
                cursor.execute("UPDATE rewards SET is_active = %s WHERE reward_id = %s", (1 if data["is_active"] else 0, reward_id))
            if "stock" in data:
                cursor.execute("UPDATE rewards SET stock = %s WHERE reward_id = %s", (int(data["stock"]), reward_id))
        db.commit()
        return jsonify({"message": "Reward updated"})
    finally:
        cursor.close()
        db.close()


@app.route("/api/admin/schedules", methods=["GET", "POST"])
@admin_required
def admin_schedules():
    db = get_connection()
    cursor = db.cursor(dictionary=True)
    try:
        if request.method == "GET":
            cursor.execute("SELECT * FROM collection_schedules ORDER BY schedule_id DESC")
            rows = cursor.fetchall()
            for r in rows:
                r["updated_at"] = str(r["updated_at"])
                r["is_active"] = bool(r["is_active"])
            return jsonify(rows)

        data = request.get_json(silent=True) or {}
        cursor.execute(
            """
            INSERT INTO collection_schedules (zone_name, waste_type, bin_name, collection_days, time_window, drop_off_location, notes, is_active)
            VALUES (%s, %s, %s, %s, %s, %s, %s, 1)
            """,
            (
                data.get("zone_name", ""),
                data.get("waste_type", ""),
                data.get("bin_name", "BLUE BIN"),
                data.get("collection_days", ""),
                data.get("time_window", ""),
                data.get("drop_off_location", ""),
                data.get("notes", ""),
            ),
        )
        db.commit()
        _cache_clear("collections_list")
        return jsonify({"message": "Collection schedule added!"}), 201
    finally:
        cursor.close()
        db.close()


@app.route("/api/admin/schedules/<int:schedule_id>", methods=["DELETE"])
@admin_required
def admin_delete_schedule(schedule_id):
    db = get_connection()
    cursor = db.cursor()
    try:
        cursor.execute("DELETE FROM collection_schedules WHERE schedule_id = %s", (schedule_id,))
        db.commit()
        _cache_clear("collections_list")
        return jsonify({"message": "Schedule deleted"})
    finally:
        cursor.close()
        db.close()


@app.route("/api/admin/export-report")
@admin_required
def admin_export_report():
    db = get_connection()
    cursor = db.cursor()
    try:
        cursor.execute(
            """
            SELECT wr.record_id, s.name, s.email, wr.detected_item, wr.waste_category,
                   wr.confidence, wr.bin_name, wr.points_awarded, wr.source_type, wr.created_at
            FROM waste_records wr
            LEFT JOIN students s ON s.student_id = wr.student_id
            ORDER BY wr.created_at DESC
            """
        )
        rows = cursor.fetchall()
        output = io.StringIO()
        writer = csv.writer(output)
        writer.writerow(["Record ID", "User Name", "Email", "Detected Item", "Category", "Confidence %", "Bin", "Points", "Source", "Timestamp"])
        writer.writerows(rows)
        return Response(
            output.getvalue(),
            mimetype="text/csv",
            headers={"Content-Disposition": "attachment; filename=ecosort_waste_report.csv"},
        )
    finally:
        cursor.close()
        db.close()


if __name__ == "__main__":
    app.run(debug=True)


import os
import tempfile
from pathlib import Path
import mysql.connector
from mysql.connector import pooling
from werkzeug.security import generate_password_hash

_DB_POOL = None


def _resolve_ssl_ca() -> str:
    ssl_ca = os.environ.get("ECOSORT_DB_SSL_CA", "").strip()
    if ssl_ca:
        ca_path = Path(ssl_ca)
        if not ca_path.is_absolute():
            local_ca = Path(__file__).resolve().parent / ca_path
            if local_ca.exists():
                return str(local_ca)
        return ssl_ca

    pem_content = os.environ.get("ECOSORT_DB_SSL_CA_PEM", "").strip()
    if pem_content:
        tmp_ca = Path(tempfile.gettempdir()) / "ecosort_db_ca.pem"
        tmp_ca.write_text(pem_content.replace("\\n", "\n"), encoding="utf-8")
        return str(tmp_ca)

    default_ca = Path(__file__).resolve().parent / "certs" / "ca.pem"
    if default_ca.exists() and os.environ.get("ECOSORT_DB_HOST", "localhost") != "localhost":
        return str(default_ca)
    return ""


def _build_conn_kwargs() -> dict:
    kwargs = {
        "host": os.environ.get("ECOSORT_DB_HOST", "localhost"),
        "port": int(os.environ.get("ECOSORT_DB_PORT", "3306")),
        "user": os.environ.get("ECOSORT_DB_USER", "root"),
        "password": os.environ.get("ECOSORT_DB_PASSWORD", "anu@2006"),
        "database": os.environ.get("ECOSORT_DB_NAME", "ecosort_db"),
        "connection_timeout": 10,
    }
    ssl_ca = _resolve_ssl_ca()
    if ssl_ca:
        kwargs["ssl_ca"] = ssl_ca
    elif os.environ.get("ECOSORT_DB_SSL", "").lower() in ("1", "true", "yes"):
        kwargs["ssl_disabled"] = False
    return kwargs


def get_connection():
    """Return a pooled MySQL connection to ecosort_db (fast reuse across warm requests)."""
    global _DB_POOL
    if _DB_POOL is None:
        _DB_POOL = pooling.MySQLConnectionPool(
            pool_name="ecosort_pool",
            pool_size=int(os.environ.get("ECOSORT_DB_POOL_SIZE", "5")),
            pool_reset_session=True,
            **_build_conn_kwargs(),
        )
    conn = _DB_POOL.get_connection()
    if not conn.is_connected():
        conn.reconnect(attempts=2, delay=0.2)
    return conn


def _column_exists(cursor, table_name, column_name):
    cursor.execute(
        """
        SELECT COUNT(*)
        FROM INFORMATION_SCHEMA.COLUMNS
        WHERE TABLE_SCHEMA = DATABASE()
          AND TABLE_NAME = %s
          AND COLUMN_NAME = %s
        """,
        (table_name, column_name),
    )
    return cursor.fetchone()[0] > 0


def _ensure_column(cursor, table_name, column_name, ddl):
    if not _column_exists(cursor, table_name, column_name):
        cursor.execute(f"ALTER TABLE `{table_name}` ADD COLUMN `{column_name}` {ddl}")


def _seed_waste_categories(cursor):
    categories = [
        (
            "Biodegradable waste",
            "biodegradable",
            "GREEN BIN",
            "Green",
            "#16a34a",
            "leaf",
            "Garden trimmings, dry leaves, untreated wood, paper napkins, bamboo cutlery, natural fiber waste",
            "Green Compost / Wet-Biodegradable Bin or campus composting unit",
            "Remove any plastic stickers, tape, or synthetic wraps; keep free from metals and glass; place loose or in certified compostable liners.",
            "Can be converted into nutrient-rich compost or biogas via aerobic composting and anaerobic digestion.",
            "Diverts methane-producing organic matter from landfills and returns nutrients to campus gardens and soil.",
            "Shake off excess liquid and deposit into the Green Biodegradable Bin. Do not mix coated or laminated paper.",
            1,
            1,
            12,
            0.35,
            "Accepted in campus compost pits and municipal wet-waste collection.",
        ),
        (
            "Organic waste",
            "organic",
            "GREEN BIN",
            "Green",
            "#15803d",
            "sprout",
            "Fruit peels, vegetable scraps, coffee grounds, tea leaves, leftover food, eggshells",
            "Green Wet / Organic Waste Bin",
            "Drain excess liquids or oils; separate food scraps from packaging, foil, and plastic wrappers before disposal.",
            "Processed into organic compost, vermicompost, or biogas energy for clean cooking and electricity.",
            "Reduces landfill greenhouse gas emissions and replaces synthetic chemical fertilizers with natural compost.",
            "Empty food containers cleanly and place organic scraps directly into the Green Organic Bin.",
            1,
            0,
            12,
            0.30,
            "Collected daily before 10:00 AM to prevent odor and pests.",
        ),
        (
            "Recyclable waste",
            "recyclable",
            "BLUE BIN",
            "Blue",
            "#2563eb",
            "recycle",
            "Clean mixed dry recyclables, corrugated shipping boxes, clean multi-layer cartons, mixed dry packaging",
            "Blue Dry Recyclable Bin",
            "Empty, rinse lightly if soiled with food, flatten boxes to save space, and keep completely dry.",
            "Sorted at Material Recovery Facilities (MRF) into paper pulp, plastic pellets, glass cullet, and scrap metal.",
            "Conserves virgin raw materials, cuts industrial energy use, and reduces landfill volume.",
            "Ensure items are clean and dry, flatten bulky packaging, and place in the Blue Dry Recyclable Bin.",
            1,
            1,
            10,
            0.25,
            "Contaminated or wet items cannot be recycled — keep dry waste separate.",
        ),
        (
            "Plastic waste",
            "plastic",
            "BLUE BIN",
            "Blue",
            "#0284c7",
            "bottle",
            "PET water bottles, HDPE milk jugs, clean food tubs, shampoo bottles, rigid plastic containers",
            "Blue Dry Recyclable Bin (Plastic Stream)",
            "Empty contents, rinse residue, crush bottles to save space, and keep caps attached if locally accepted.",
            "Shredded, washed, and extruded into recycled PET fibers, new containers, benches, or eco-bricks.",
            "Prevents centuries-long plastic persistence in waterways and reduces petroleum demand for virgin plastics.",
            "Rinse and crush clean plastic bottles/containers before placing them in the Blue Recyclable Bin.",
            1,
            1,
            10,
            0.12,
            "Single-use thin films/wrappers with food grease go to Non-recyclable unless clean film drop-off exists.",
        ),
        (
            "Paper waste",
            "paper",
            "BLUE BIN",
            "Blue",
            "#1d4ed8",
            "file-text",
            "Notebooks, office paper, newspapers, magazines, cardboard boxes, envelopes, paper bags",
            "Blue Dry Recyclable Bin (Paper & Cardboard Stream)",
            "Keep dry and oil-free; remove plastic windows, metal spirals, or heavy tape; flatten cardboard boxes.",
            "Repulped into recycled copy paper, tissue, packaging cartons, and molded fiber trays.",
            "Saves mature trees, cuts water consumption by ~50%, and reduces paper-mill energy usage.",
            "Keep paper and cardboard flat, dry, and unsoiled, then place in the Blue Recyclable Bin.",
            1,
            1,
            10,
            0.18,
            "Greasy pizza boxes or wet tissues belong in Compost/Biodegradable or General Waste, not Blue Paper recycling.",
        ),
        (
            "Metal waste",
            "metal",
            "BLUE BIN",
            "Blue",
            "#0369a1",
            "wrench",
            "Aluminum soda cans, tin food cans, clean foil trays, metal bottle caps, scrap steel utensils",
            "Blue Dry Recyclable Bin (Metal Stream)",
            "Rinse food cans thoroughly, drain liquids, and be careful with sharp lid edges; keep aerosols separate if pressurized.",
            "Infinitely recyclable without quality loss — melted and cast into new cans, automotive parts, and structural metal.",
            "Recycling aluminum saves up to 95% of the energy required to produce virgin aluminum from bauxite ore.",
            "Rinse cans cleanly, crush gently if safe, and place in the Blue Recyclable Bin.",
            1,
            1,
            15,
            0.15,
            "Pressurized spray cans or paint tins with residue must go to Hazardous Waste.",
        ),
        (
            "Glass waste",
            "glass",
            "GREEN / GLASS BIN",
            "Teal",
            "#0d9488",
            "wine",
            "Glass beverage bottles, jam jars, sauce bottles, clear or colored glass containers",
            "Dedicated Glass / Blue-Teal Recyclable Bin",
            "Empty and rinse jars; remove metal or plastic lids; wrap broken glass securely in thick paper and label it.",
            "100% endlessly recyclable into new bottles, jars, fiberglass insulation, and construction aggregate.",
            "Reduces sand mining and lowers glass furnace melting temperatures, saving energy and emissions.",
            "Rinse glass bottles/jars and deposit carefully without shattering. Never mix ceramics, mirrors, or bulbs.",
            1,
            1,
            12,
            0.32,
            "Window panes, mirrors, and light bulbs are NOT regular container glass.",
        ),
        (
            "Electronic waste",
            "ewaste",
            "E-WASTE COLLECTION",
            "Purple",
            "#7c3aed",
            "cpu",
            "Smartphones, laptops, keyboards, mice, chargers, cables, circuit boards, power banks, small appliances",
            "Dedicated E-Waste Collection Drop-Off Box (Admin Block / Tech Hub)",
            "Never throw in regular or wet bins; back up and wipe personal data; keep lithium batteries intact and tape exposed terminals.",
            "Authorized e-waste recyclers recover gold, copper, palladium, rare earths, and safely neutralize toxic components.",
            "Prevents lead, mercury, and cadmium leaching into groundwater while recovering scarce critical minerals.",
            "Take electronics and accessories to the Purple E-Waste Drop-Off Station. Do not crush or dismantle batteries.",
            1,
            1,
            25,
            0.60,
            "Authorized e-waste collection drive runs every 1st and 3rd Friday; drop boxes open daily.",
        ),
        (
            "Hazardous waste",
            "hazardous",
            "RED BIN",
            "Red",
            "#dc2626",
            "alert-triangle",
            "Batteries, CFL/fluorescent bulbs, expired medicines, syringes, paint cans, pesticides, chemical cleaners, aerosols",
            "Red Hazardous Waste Containment Bin / Certified Drop-Off Counter",
            "Keep in original sealed container if possible; never mix chemicals; tape battery terminals; keep away from heat and moisture.",
            "Requires specialized neutralization, high-temperature controlled treatment, or closed-loop battery recovery.",
            "Protects sanitation workers from injury and prevents toxic heavy metals and pathogens from contaminating soil and water.",
            "Place carefully in the Red Hazardous Waste Bin or hand over to the Safety/Facility desk.",
            0,
            0,
            20,
            0.25,
            "Strictly prohibited in general trash or drains. Follow campus safety handling protocol.",
        ),
        (
            "Non-recyclable waste",
            "non_recyclable",
            "BLACK / GREY BIN",
            "Slate",
            "#475569",
            "trash-2",
            "Soiled tissues, chip packets, styrofoam, broken ceramics, used masks, multi-layer laminated wrappers",
            "Black / Grey General Non-Recyclable Bin",
            "Keep dry and bagged securely; double-check that no recyclable plastic, metal, paper, or e-waste is mixed inside.",
            "Sent to sanitary landfill or controlled waste-to-energy recovery where available; minimal material recovery.",
            "Keeping non-recyclables strictly isolated prevents contamination of high-value recyclable and compostable batches.",
            "Seal soiled or composite non-recyclable items in the Black/Grey General Waste Bin.",
            0,
            0,
            5,
            0.05,
            "Aim to reduce non-recyclables by switching to reusable bottles, bags, and lunchboxes.",
        ),
    ]

    for cat in categories:
        cursor.execute(
            """
            INSERT INTO waste_categories (
                name, slug, bin_name, bin_color, bin_hex, icon,
                examples, where_it_belongs, separation_steps,
                recycling_possibilities, environmental_benefits,
                disposal_instructions, is_recyclable, is_reusable,
                points_value, impact_kg_per_item, local_rule_notes
            )
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
            ON DUPLICATE KEY UPDATE
                bin_name = VALUES(bin_name),
                bin_color = VALUES(bin_color),
                bin_hex = VALUES(bin_hex),
                icon = VALUES(icon),
                examples = VALUES(examples),
                where_it_belongs = VALUES(where_it_belongs),
                separation_steps = VALUES(separation_steps),
                recycling_possibilities = VALUES(recycling_possibilities),
                environmental_benefits = VALUES(environmental_benefits),
                disposal_instructions = VALUES(disposal_instructions),
                is_recyclable = VALUES(is_recyclable),
                is_reusable = VALUES(is_reusable),
                points_value = VALUES(points_value),
                impact_kg_per_item = VALUES(impact_kg_per_item),
                local_rule_notes = VALUES(local_rule_notes)
            """,
            cat,
        )


def _seed_defaults(cursor):
    # 1. Seed default admin if none exists (existing DB has 0 admins)
    cursor.execute("SELECT COUNT(*) FROM admins")
    if cursor.fetchone()[0] == 0:
        cursor.execute(
            """
            INSERT INTO admins (username, password, full_name, email)
            VALUES (%s, %s, %s, %s)
            """,
            (
                "admin",
                generate_password_hash("Admin@EcoSort2026"),
                "EcoSort System Admin",
                "admin@ecosort.local",
            ),
        )

    # 2. Seed waste categories
    _seed_waste_categories(cursor)

    # 3. Seed achievements if empty
    cursor.execute("SELECT COUNT(*) FROM achievements")
    if cursor.fetchone()[0] == 0:
        achievements = [
            ("first_scan", "First Eco Scan", "Complete your very first waste classification.", "sparkles", "#10b981", "total_detections", 1),
            ("five_scans", "Segregation Starter", "Classify 5 waste items accurately.", "award", "#059669", "total_detections", 5),
            ("twenty_scans", "Waste Warrior", "Reach 20 verified waste classifications.", "shield", "#0284c7", "total_detections", 20),
            ("recycle_pro", "Recycling Guardian", "Classify 10 recyclable items (Plastic, Paper, Metal, Glass).", "recycle", "#2563eb", "recyclable_count", 10),
            ("ewaste_hero", "E-Waste Protector", "Identify at least 1 electronic or hazardous waste item safely.", "cpu", "#7c3aed", "ewaste_hazardous_count", 1),
            ("organic_keeper", "Compost Champion", "Classify 3 organic or biodegradable items.", "leaf", "#16a34a", "organic_count", 3),
            ("century_club", "Century Eco Points", "Earn 100 or more verified Eco-Points.", "trophy", "#d97706", "eco_points", 100),
            ("challenge_finisher", "Challenge Finisher", "Complete at least 1 Eco Challenge.", "flame", "#ea580c", "challenges_completed", 1),
        ]
        cursor.executemany(
            """
            INSERT INTO achievements (code, title, description, icon, badge_color, criteria_type, criteria_value)
            VALUES (%s, %s, %s, %s, %s, %s, %s)
            """,
            achievements,
        )

    # 4. Seed challenges if empty
    cursor.execute("SELECT COUNT(*) FROM challenges")
    if cursor.fetchone()[0] == 0:
        challenges = [
            (
                "Proper Waste Segregation Sprint",
                "Classify and properly sort 3 waste items today using the Smart Camera or upload scanner.",
                "daily",
                "any",
                3,
                30,
                "target",
            ),
            (
                "Plastic-Free & Clean PET Day",
                "Identify 2 plastic waste items and verify clean recycling bin placement.",
                "daily",
                "plastic",
                2,
                25,
                "droplet",
            ),
            (
                "Paper Recycling Challenge",
                "Scan and sort 4 clean paper or cardboard items into the Blue Bin this week.",
                "weekly",
                "paper",
                4,
                50,
                "file-text",
            ),
            (
                "E-Waste & Battery Awareness",
                "Identify 1 electronic waste or hazardous item to keep heavy metals out of landfills.",
                "weekly",
                "ewaste",
                1,
                40,
                "cpu",
            ),
            (
                "Green Compost Champion",
                "Sort 3 organic or biodegradable food/plant scraps into the Green Compost Bin this week.",
                "weekly",
                "organic",
                3,
                35,
                "leaf",
            ),
        ]
        cursor.executemany(
            """
            INSERT INTO challenges (title, description, challenge_type, target_category, target_count, bonus_points, icon)
            VALUES (%s, %s, %s, %s, %s, %s, %s)
            """,
            challenges,
        )

    # 5. Seed rewards if empty
    cursor.execute("SELECT COUNT(*) FROM rewards")
    if cursor.fetchone()[0] == 0:
        rewards = [
            ("Campus Canteen Eco-Voucher (₹50)", "Redeemable discount voucher at participating campus green eateries.", 80, "Voucher", 50, "coffee"),
            ("Reusable Stainless Steel Straw Kit", "Pocket-sized steel straw with cleaning brush and cotton pouch.", 120, "Eco Gear", 30, "sparkles"),
            ("Organic Canvas Eco Tote Bag", "Heavy-duty washable tote bag to replace single-use plastic bags.", 150, "Eco Gear", 25, "shopping-bag"),
            ("Plant a Sapling Certificate", "Sponsor 1 native sapling planted during the campus green drive.", 200, "Impact", 100, "tree-pine"),
            ("Bamboo Insulated Flask", "Double-wall eco bottle for plastic-free hydration on campus.", 350, "Premium Gear", 15, "award"),
        ]
        cursor.executemany(
            """
            INSERT INTO rewards (title, description, points_cost, category, stock, icon)
            VALUES (%s, %s, %s, %s, %s, %s)
            """,
            rewards,
        )

    # 6. Seed collection schedules if empty
    cursor.execute("SELECT COUNT(*) FROM collection_schedules")
    if cursor.fetchone()[0] == 0:
        schedules = [
            ("Academic Block A & Library", "Paper & Dry Recyclables", "BLUE BIN", "Mon, Wed, Fri", "08:30 AM - 10:30 AM", "Ground Floor North Corridor Bay", "Flatten cardboard boxes before placement."),
            ("Campus Canteen & Hostels", "Organic & Biodegradable Wet Waste", "GREEN BIN", "Daily (Mon - Sun)", "07:00 AM - 09:30 AM", "Rear Composting Courtyard", "Drain liquids; keep plastic cutlery out."),
            ("Engineering Labs & Admin Wing", "Electronic Waste (E-Waste)", "E-WASTE COLLECTION", "1st & 3rd Friday", "11:00 AM - 03:00 PM", "Admin Lobby Purple Drop-Off Kiosk", "Tape battery terminals; wipe personal data."),
            ("Chemistry Labs & Medical Room", "Hazardous Waste", "RED BIN", "Every Tuesday & Friday", "02:00 PM - 04:00 PM", "Safety Containment Desk (Block C)", "Do not mix chemical containers; keep sealed."),
            ("All Campus Zones", "Glass & Metal Containers", "GREEN / BLUE BIN", "Tue, Thu, Sat", "09:00 AM - 12:00 PM", "Central MRF Sorting Yard", "Rinse jars and aluminum cans before drop-off."),
            ("Residential & Common Areas", "Non-Recyclable General Waste", "BLACK / GREY BIN", "Daily (Mon - Sat)", "04:00 PM - 06:00 PM", "Zone Utility Enclosures", "Bag securely; keep recyclables separate."),
        ]
        cursor.executemany(
            """
            INSERT INTO collection_schedules (zone_name, waste_type, bin_name, collection_days, time_window, drop_off_location, notes)
            VALUES (%s, %s, %s, %s, %s, %s, %s)
            """,
            schedules,
        )

    # 7. Backfill points_transactions for existing students who already have eco_points
    cursor.execute("SELECT COUNT(*) FROM points_transactions")
    if cursor.fetchone()[0] == 0:
        cursor.execute("SELECT student_id, eco_points FROM students WHERE eco_points > 0")
        for sid, pts in cursor.fetchall():
            cursor.execute(
                """
                INSERT INTO points_transactions (student_id, points_delta, tx_type, description)
                VALUES (%s, %s, 'bonus', 'Existing Eco-Points balance preserved during Smart Upgrade')
                """,
                (sid, pts),
            )


def init_db(force: bool = False):
    """Safely upgrade existing tables and create missing Smart Waste Management tables."""
    db = get_connection()
    cursor = db.cursor()
    try:
        # Fast-path check: avoid 50+ remote DDL/seed round trips on every serverless cold start
        if not force:
            try:
                cursor.execute(
                    """
                    SELECT
                        (SELECT COUNT(*) FROM INFORMATION_SCHEMA.TABLES
                         WHERE TABLE_SCHEMA = DATABASE() AND TABLE_NAME = 'chat_logs') AS has_chat,
                        (SELECT COUNT(*) FROM INFORMATION_SCHEMA.COLUMNS
                         WHERE TABLE_SCHEMA = DATABASE() AND TABLE_NAME = 'waste_records' AND COLUMN_NAME = 'model_source') AS has_col,
                        (SELECT COUNT(*) FROM waste_categories) AS cat_cnt,
                        (SELECT COUNT(*) FROM admins) AS adm_cnt
                    """
                )
                has_chat, has_col, cat_cnt, adm_cnt = cursor.fetchone()
                if has_chat and has_col and cat_cnt >= 10 and adm_cnt >= 1:
                    return
            except Exception:
                pass

        # Preserve and extend existing students table
        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS students (
                student_id INT NOT NULL AUTO_INCREMENT,
                name VARCHAR(100) NOT NULL,
                email VARCHAR(100) NOT NULL UNIQUE,
                password VARCHAR(255) NOT NULL,
                eco_points INT DEFAULT 0,
                created_at TIMESTAMP NULL DEFAULT CURRENT_TIMESTAMP,
                PRIMARY KEY (student_id)
            ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4
            """
        )
        _ensure_column(cursor, "students", "role", "VARCHAR(20) NOT NULL DEFAULT 'student'")
        _ensure_column(cursor, "students", "status", "VARCHAR(20) NOT NULL DEFAULT 'active'")
        _ensure_column(cursor, "students", "streak_days", "INT NOT NULL DEFAULT 0")
        _ensure_column(cursor, "students", "last_detection_date", "DATE NULL")

        # Preserve and extend existing admins table
        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS admins (
                admin_id INT NOT NULL AUTO_INCREMENT,
                username VARCHAR(100) UNIQUE,
                password VARCHAR(255),
                PRIMARY KEY (admin_id)
            ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4
            """
        )
        _ensure_column(cursor, "admins", "full_name", "VARCHAR(100) NULL")
        _ensure_column(cursor, "admins", "email", "VARCHAR(120) NULL")
        _ensure_column(cursor, "admins", "created_at", "TIMESTAMP NULL DEFAULT CURRENT_TIMESTAMP")

        # Waste categories table (configurable local disposal guide)
        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS waste_categories (
                category_id INT NOT NULL AUTO_INCREMENT,
                name VARCHAR(80) NOT NULL,
                slug VARCHAR(50) NOT NULL UNIQUE,
                bin_name VARCHAR(80) NOT NULL,
                bin_color VARCHAR(30) NOT NULL,
                bin_hex VARCHAR(20) NOT NULL DEFAULT '#16a34a',
                icon VARCHAR(40) NOT NULL DEFAULT 'recycle',
                examples TEXT,
                where_it_belongs TEXT,
                separation_steps TEXT,
                recycling_possibilities TEXT,
                environmental_benefits TEXT,
                disposal_instructions TEXT,
                is_recyclable TINYINT(1) NOT NULL DEFAULT 1,
                is_reusable TINYINT(1) NOT NULL DEFAULT 0,
                points_value INT NOT NULL DEFAULT 10,
                impact_kg_per_item FLOAT NOT NULL DEFAULT 0.2,
                local_rule_notes TEXT,
                is_active TINYINT(1) NOT NULL DEFAULT 1,
                PRIMARY KEY (category_id)
            ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4
            """
        )

        # Preserve and extend existing waste_records table
        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS waste_records (
                record_id INT NOT NULL AUTO_INCREMENT,
                student_id INT DEFAULT NULL,
                image_name VARCHAR(255) DEFAULT NULL,
                waste_category VARCHAR(50) DEFAULT NULL,
                confidence FLOAT DEFAULT NULL,
                disposal_tip TEXT,
                created_at TIMESTAMP NULL DEFAULT CURRENT_TIMESTAMP,
                PRIMARY KEY (record_id),
                KEY student_id (student_id),
                CONSTRAINT waste_records_ibfk_1 FOREIGN KEY (student_id) REFERENCES students (student_id) ON DELETE CASCADE
            ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4
            """
        )
        _ensure_column(cursor, "waste_records", "detected_item", "VARCHAR(120) NULL")
        _ensure_column(cursor, "waste_records", "category_slug", "VARCHAR(50) NULL")
        _ensure_column(cursor, "waste_records", "bin_name", "VARCHAR(80) NULL")
        _ensure_column(cursor, "waste_records", "bin_color", "VARCHAR(30) NULL")
        _ensure_column(cursor, "waste_records", "points_awarded", "INT NOT NULL DEFAULT 10")
        _ensure_column(cursor, "waste_records", "image_hash", "VARCHAR(64) NULL")
        _ensure_column(cursor, "waste_records", "is_uncertain", "TINYINT(1) NOT NULL DEFAULT 0")
        _ensure_column(cursor, "waste_records", "manual_category", "VARCHAR(80) NULL")
        _ensure_column(cursor, "waste_records", "source_type", "VARCHAR(20) NOT NULL DEFAULT 'upload'")
        _ensure_column(cursor, "waste_records", "recyclable", "TINYINT(1) NOT NULL DEFAULT 1")
        _ensure_column(cursor, "waste_records", "reusable", "TINYINT(1) NOT NULL DEFAULT 0")
        _ensure_column(cursor, "waste_records", "environmental_impact", "TEXT NULL")
        _ensure_column(cursor, "waste_records", "model_source", "VARCHAR(60) NULL")

        # Points transactions
        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS points_transactions (
                tx_id INT NOT NULL AUTO_INCREMENT,
                student_id INT NOT NULL,
                points_delta INT NOT NULL,
                tx_type VARCHAR(40) NOT NULL,
                reference_id INT NULL,
                description VARCHAR(255) NOT NULL,
                created_at TIMESTAMP NULL DEFAULT CURRENT_TIMESTAMP,
                PRIMARY KEY (tx_id),
                KEY idx_pt_student (student_id),
                CONSTRAINT fk_pt_student FOREIGN KEY (student_id) REFERENCES students (student_id) ON DELETE CASCADE
            ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4
            """
        )

        # Rewards & Redemptions
        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS rewards (
                reward_id INT NOT NULL AUTO_INCREMENT,
                title VARCHAR(120) NOT NULL,
                description TEXT,
                points_cost INT NOT NULL,
                category VARCHAR(50) DEFAULT 'Voucher',
                stock INT NOT NULL DEFAULT 25,
                icon VARCHAR(40) DEFAULT 'gift',
                is_active TINYINT(1) NOT NULL DEFAULT 1,
                created_at TIMESTAMP NULL DEFAULT CURRENT_TIMESTAMP,
                PRIMARY KEY (reward_id)
            ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4
            """
        )

        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS reward_redemptions (
                redemption_id INT NOT NULL AUTO_INCREMENT,
                student_id INT NOT NULL,
                reward_id INT NOT NULL,
                points_spent INT NOT NULL,
                redemption_code VARCHAR(32) NOT NULL UNIQUE,
                status VARCHAR(30) NOT NULL DEFAULT 'redeemed',
                created_at TIMESTAMP NULL DEFAULT CURRENT_TIMESTAMP,
                PRIMARY KEY (redemption_id),
                KEY idx_rr_student (student_id),
                CONSTRAINT fk_rr_student FOREIGN KEY (student_id) REFERENCES students (student_id) ON DELETE CASCADE,
                CONSTRAINT fk_rr_reward FOREIGN KEY (reward_id) REFERENCES rewards (reward_id) ON DELETE CASCADE
            ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4
            """
        )

        # Achievements & User Achievements
        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS achievements (
                achievement_id INT NOT NULL AUTO_INCREMENT,
                code VARCHAR(50) NOT NULL UNIQUE,
                title VARCHAR(100) NOT NULL,
                description VARCHAR(255) NOT NULL,
                icon VARCHAR(40) DEFAULT 'award',
                badge_color VARCHAR(20) DEFAULT '#10b981',
                criteria_type VARCHAR(50) NOT NULL,
                criteria_value INT NOT NULL DEFAULT 1,
                PRIMARY KEY (achievement_id)
            ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4
            """
        )

        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS user_achievements (
                id INT NOT NULL AUTO_INCREMENT,
                student_id INT NOT NULL,
                achievement_id INT NOT NULL,
                earned_at TIMESTAMP NULL DEFAULT CURRENT_TIMESTAMP,
                PRIMARY KEY (id),
                UNIQUE KEY uq_user_ach (student_id, achievement_id),
                CONSTRAINT fk_ua_student FOREIGN KEY (student_id) REFERENCES students (student_id) ON DELETE CASCADE,
                CONSTRAINT fk_ua_ach FOREIGN KEY (achievement_id) REFERENCES achievements (achievement_id) ON DELETE CASCADE
            ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4
            """
        )

        # Challenges & Participation
        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS challenges (
                challenge_id INT NOT NULL AUTO_INCREMENT,
                title VARCHAR(120) NOT NULL,
                description TEXT,
                challenge_type VARCHAR(20) NOT NULL DEFAULT 'daily',
                target_category VARCHAR(50) NOT NULL DEFAULT 'any',
                target_count INT NOT NULL DEFAULT 3,
                bonus_points INT NOT NULL DEFAULT 25,
                icon VARCHAR(40) DEFAULT 'target',
                is_active TINYINT(1) NOT NULL DEFAULT 1,
                created_at TIMESTAMP NULL DEFAULT CURRENT_TIMESTAMP,
                PRIMARY KEY (challenge_id)
            ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4
            """
        )

        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS user_challenges (
                id INT NOT NULL AUTO_INCREMENT,
                student_id INT NOT NULL,
                challenge_id INT NOT NULL,
                progress_count INT NOT NULL DEFAULT 0,
                status VARCHAR(20) NOT NULL DEFAULT 'joined',
                period_key VARCHAR(20) NOT NULL,
                joined_at TIMESTAMP NULL DEFAULT CURRENT_TIMESTAMP,
                completed_at TIMESTAMP NULL,
                PRIMARY KEY (id),
                UNIQUE KEY uq_user_challenge_period (student_id, challenge_id, period_key),
                CONSTRAINT fk_uc_student FOREIGN KEY (student_id) REFERENCES students (student_id) ON DELETE CASCADE,
                CONSTRAINT fk_uc_challenge FOREIGN KEY (challenge_id) REFERENCES challenges (challenge_id) ON DELETE CASCADE
            ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4
            """
        )

        # Collection schedules (configurable smart collection info)
        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS collection_schedules (
                schedule_id INT NOT NULL AUTO_INCREMENT,
                zone_name VARCHAR(120) NOT NULL,
                waste_type VARCHAR(100) NOT NULL,
                bin_name VARCHAR(60) NOT NULL,
                collection_days VARCHAR(80) NOT NULL,
                time_window VARCHAR(80) NOT NULL,
                drop_off_location VARCHAR(150) NOT NULL,
                notes TEXT,
                is_active TINYINT(1) NOT NULL DEFAULT 1,
                updated_at TIMESTAMP NULL DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
                PRIMARY KEY (schedule_id)
            ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4
            """
        )

        # Notifications
        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS notifications (
                notification_id INT NOT NULL AUTO_INCREMENT,
                student_id INT NOT NULL,
                title VARCHAR(120) NOT NULL,
                message TEXT NOT NULL,
                notif_type VARCHAR(30) DEFAULT 'info',
                is_read TINYINT(1) NOT NULL DEFAULT 0,
                created_at TIMESTAMP NULL DEFAULT CURRENT_TIMESTAMP,
                PRIMARY KEY (notification_id),
                KEY idx_notif_student (student_id),
                CONSTRAINT fk_notif_student FOREIGN KEY (student_id) REFERENCES students (student_id) ON DELETE CASCADE
            ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4
            """
        )

        # AI Recycling Assistant chat logs
        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS chat_logs (
                chat_id INT NOT NULL AUTO_INCREMENT,
                student_id INT NOT NULL,
                user_message TEXT NOT NULL,
                bot_reply TEXT NOT NULL,
                created_at TIMESTAMP NULL DEFAULT CURRENT_TIMESTAMP,
                PRIMARY KEY (chat_id),
                KEY idx_chat_student (student_id),
                CONSTRAINT fk_chat_student FOREIGN KEY (student_id) REFERENCES students (student_id) ON DELETE CASCADE
            ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4
            """
        )

        _seed_defaults(cursor)
        db.commit()
    except Exception:
        db.rollback()
        raise
    finally:
        cursor.close()
        db.close()


if __name__ == "__main__":
    init_db()
    print("EcoSort Smart Waste Management Database Initialized Successfully!")

/* EcoSort AI — Shared Frontend Helpers */

window.EcoSort = {
    binColorHex(colorName) {
        const c = (colorName || "").toLowerCase();
        if (c.includes("green")) return "#16a34a";
        if (c.includes("blue")) return "#2563eb";
        if (c.includes("red")) return "#dc2626";
        if (c.includes("purple")) return "#7c3aed";
        if (c.includes("teal")) return "#0d9488";
        if (c.includes("amber")) return "#d97706";
        return "#475569";
    },

    binBadgeClass(colorName) {
        const c = (colorName || "").toLowerCase();
        if (c.includes("green")) return "badge-green";
        if (c.includes("blue")) return "badge-blue";
        if (c.includes("red")) return "badge-red";
        if (c.includes("purple")) return "badge-purple";
        if (c.includes("teal")) return "badge-teal";
        if (c.includes("amber")) return "badge-amber";
        return "badge-slate";
    },

    toast(message) {
        let container = document.getElementById("toastContainer");
        if (!container) {
            container = document.createElement("div");
            container.id = "toastContainer";
            container.className = "toast-container";
            document.body.appendChild(container);
        }
        const el = document.createElement("div");
        el.className = "toast";
        el.textContent = message;
        container.appendChild(el);
        setTimeout(() => {
            el.style.opacity = "0";
            el.style.transition = "opacity 0.25s";
            setTimeout(() => el.remove(), 260);
        }, 3400);
    },

    formatMarkdown(text) {
        // Safe lightweight markdown formatter for assistant replies (escapes HTML first)
        const div = document.createElement("div");
        div.textContent = text || "";
        let safe = div.innerHTML;
        safe = safe.replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>");
        safe = safe.replace(/\*(.+?)\*/g, "<em>$1</em>");
        safe = safe.replace(/\n/g, "<br>");
        return safe;
    },

    applyShellState(me) {
        if (!me) return;
        if (me.student_id) {
            sessionStorage.setItem("student_id", me.student_id);
            sessionStorage.setItem("student_name", me.name || "");
        }
        const nameEl = document.getElementById("shellUserName");
        if (nameEl && me.name) nameEl.textContent = me.name;

        const roleEl = document.getElementById("shellUserRole");
        if (roleEl) roleEl.textContent = me.role === "admin" ? "Administrator" : "Eco Member";

        if (me.role === "admin") {
            const adminLink = document.getElementById("navAdminLink");
            if (adminLink) adminLink.style.display = "flex";
        }

        if (typeof me.eco_points === "number") {
            const pill = document.getElementById("topbarPointsValue");
            if (pill) pill.textContent = me.eco_points;
            const lvl = document.getElementById("shellUserLevel");
            if (lvl && me.level) lvl.textContent = "Lv." + me.level.level + " • " + me.level.title;
        }
    },

    async syncShell() {
        try {
            const cached = sessionStorage.getItem("ecosort_shell");
            if (cached) {
                this.applyShellState(JSON.parse(cached));
            }
            const res = await fetch("/api/me");
            if (!res.ok) return;
            const me = await res.json();
            sessionStorage.setItem("ecosort_shell", JSON.stringify(me));
            this.applyShellState(me);
        } catch (err) {
            console.warn("Shell sync skipped:", err);
        }
    }
};

document.addEventListener("DOMContentLoaded", () => {
    const sidebar = document.getElementById("appSidebar");
    const menuBtn = document.getElementById("mobileMenuBtn");
    if (menuBtn && sidebar) {
        menuBtn.addEventListener("click", () => sidebar.classList.toggle("open"));
        document.addEventListener("click", (e) => {
            if (window.innerWidth <= 1024 && sidebar.classList.contains("open")) {
                if (!sidebar.contains(e.target) && !menuBtn.contains(e.target)) {
                    sidebar.classList.remove("open");
                }
            }
        });
    }

    const notifBtn = document.getElementById("notifBtn");
    const notifMenu = document.getElementById("notifDropdown");
    if (notifBtn && notifMenu) {
        notifBtn.addEventListener("click", async (e) => {
            e.stopPropagation();
            notifMenu.classList.toggle("open");
            if (notifMenu.classList.contains("open")) {
                await fetch("/api/notifications/read", { method: "POST" });
                const dot = document.getElementById("notifDot");
                if (dot) dot.style.display = "none";
            }
        });
        document.addEventListener("click", (e) => {
            if (!notifMenu.contains(e.target) && !notifBtn.contains(e.target)) {
                notifMenu.classList.remove("open");
            }
        });
    }

    window.EcoSort.syncShell();
});

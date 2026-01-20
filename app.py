# app.py (OPTIMIZED: RULE BASED + GROQ REPORT + FIRESTORE SAVE + STUDENT NAME PATH + ADMIN FETCH) - FIXED
# ✅ UPDATED: STRONG RISK FORMULA + HEAVY PENALTY WHEN WRONG > 4 (WITHOUT AFFECTING OTHER FEATURES)

import os
import json
import time
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeout

from flask import Flask, request, jsonify
from flask_cors import CORS

# Optional dotenv
try:
    from dotenv import load_dotenv
    load_dotenv()
except Exception:
    pass

# KEEP SAME IMPORT NAME
from gemini_report import generate_teacher_report

# ---------------------------
# Flask init
# ---------------------------
app = Flask(__name__)
CORS(app)

# ---------------------------
# Paths
# ---------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
LOG_DIR = os.path.join(BASE_DIR, "logs")
os.makedirs(LOG_DIR, exist_ok=True)

# ---------------------------
# Config
# ---------------------------
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "").strip()
GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile").strip()
GROQ_TIMEOUT_SEC = int(os.getenv("GROQ_TIMEOUT_SEC", "6"))

FIREBASE_COLLECTION = os.getenv("FIREBASE_COLLECTION", "screening_sessions").strip()
FIREBASE_CRED = os.getenv("FIREBASE_CRED", "").strip()

print("\n✅ Backend starting...")
print("✅ GROQ_MODEL:", GROQ_MODEL)
print("✅ GROQ_TIMEOUT_SEC:", GROQ_TIMEOUT_SEC)
print("✅ FIREBASE_COLLECTION:", FIREBASE_COLLECTION)

# ---------------------------
# Firebase Firestore init
# ---------------------------
db = None
_firestore_status = "not initialized"
_firestore_project_id = None

try:
    import firebase_admin
    from firebase_admin import credentials, firestore

    if FIREBASE_CRED and not os.path.isabs(FIREBASE_CRED):
        FIREBASE_CRED = os.path.join(BASE_DIR, FIREBASE_CRED)

    print("✅ FIREBASE_CRED PATH:", FIREBASE_CRED)

    if FIREBASE_CRED and os.path.exists(FIREBASE_CRED):
        with open(FIREBASE_CRED, "r", encoding="utf-8") as f:
            cred_json = json.load(f)
            _firestore_project_id = cred_json.get("project_id")

        if not firebase_admin._apps:
            cred = credentials.Certificate(FIREBASE_CRED)
            firebase_admin.initialize_app(cred)

        db = firestore.client()
        _firestore_status = "connected"
        print("✅ Firestore connected | project:", _firestore_project_id)
    else:
        _firestore_status = "missing FIREBASE_CRED file"
        print("⚠️ Firestore disabled:", _firestore_status)

except Exception as e:
    _firestore_status = f"init failed: {repr(e)}"
    db = None
    print("❌ Firestore init error:", _firestore_status)

# ---------------------------
# Background executor (DB save)
# ---------------------------
background_executor = ThreadPoolExecutor(max_workers=2)

# ---------------------------
# Helpers
# ---------------------------
def now_iso():
    return datetime.utcnow().isoformat() + "Z"


def firestore_safe_id(x: str) -> str:
    """Make Firestore-safe document IDs (no spaces, no slashes)."""
    if not x:
        return "UNKNOWN"
    t = str(x).strip()
    t = t.replace("/", "_").replace("\\", "_")
    t = "_".join(t.split())
    return t[:120]


def save_payload(session_id: str, payload: dict):
    path = os.path.join(LOG_DIR, f"{session_id}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


# ---------------------------
# ✅ Risk Band (slightly stricter)
# ---------------------------
def risk_band_from_score(score: int) -> str:
    if score >= 75:
        return "HIGH"
    if score >= 50:
        return "MEDIUM"
    return "LOW"


def build_recommendations(risk_band: str):
    if risk_band == "HIGH":
        return [
            "Recommend teacher-led intervention for number sense foundations.",
            "Use number line games and magnitude comparison practice daily.",
            "Follow up screening in 2 weeks.",
            "If risk persists, refer for professional evaluation.",
        ]
    if risk_band == "MEDIUM":
        return [
            "Target practice in arithmetic fluency and operator understanding.",
            "Reduce time pressure and focus on correctness.",
            "Follow up screening in 1 month.",
        ]
    return [
        "Continue learning activities.",
        "Use fun math games to strengthen number sense.",
        "Re-screen after 2–3 months.",
    ]


def fallback_teacher_report(risk_band, evidence, recommendations):
    return {
        "teacher_summary": (
            f"This is a screening report (not a diagnosis). "
            f"The student falls under {risk_band} risk band. "
            f"Key evidence: {', '.join(evidence[:3]) if evidence else 'None'}"
        ),
        "strengths": ["Shows ability to attempt tasks consistently."],
        "weaknesses": ["Needs targeted support based on detected patterns."],
        "tutor_plan": recommendations[:4],
    }


# ---------------------------
# ✅ UPDATED Risk scoring: heavy penalty when wrong > 4
# ---------------------------
def compute_rule_based_risk(responses):
    responses = responses or []
    total = len(responses)
    if total == 0:
        return 0, 0.0, ["No responses received."]

    correct = sum(1 for r in responses if r.get("is_correct") == 1)
    wrong = total - correct

    slow = sum(1 for r in responses if float(r.get("response_time_ms", 0) or 0) > 4000)
    changed = sum(1 for r in responses if r.get("changed_answer") == 1)

    accuracy = correct / total
    slow_ratio = slow / total
    changed_ratio = changed / total

    # ✅ stronger accuracy weight (max 70 points)
    risk = (1 - accuracy) * 70

    # ✅ behavior penalty
    risk += slow_ratio * 20
    risk += changed_ratio * 10

    # ✅ heavy penalty after 4 mistakes
    if wrong > 4:
        risk += 15 + (wrong - 4) * 8
    elif wrong > 2:
        risk += (wrong - 2) * 4

    # ✅ double verification thresholds: force minimum risk by wrong count
    if wrong >= 6:
        risk = max(risk, 80)   # always HIGH
    elif wrong >= 5:
        risk = max(risk, 70)   # likely HIGH
    elif wrong >= 4:
        risk = max(risk, 55)   # at least MEDIUM

    risk_score = int(max(0, min(100, round(risk))))

    # Confidence
    confidence = min(1.0, 0.45 + (total / 10.0) * 0.55)

    evidence = []
    evidence.append(f"Correct: {correct}/{total} | Wrong: {wrong}")

    if wrong >= 4:
        evidence.append("High mistake count detected (>=4 wrong).")
    if accuracy < 0.6:
        evidence.append("Low accuracy detected.")
    if slow_ratio > 0.3:
        evidence.append("Slow response pattern detected.")
    if changed_ratio > 0.2:
        evidence.append("Frequent answer changes detected.")

    if len(evidence) == 1:
        evidence.append("No strong risk signals detected.")

    return risk_score, round(confidence, 3), evidence


# ---------------------------
# Firestore Save (MAIN FIX)
# ---------------------------
def save_session_to_firestore(session_id: str, input_payload: dict, output: dict):
    """
    ✅ Writes to:
      1) screening_sessions/{session_id}
      2) students/{studentName}/screening_sessions/{session_id}
    """
    if db is None:
        return False, f"Firestore not initialized ({_firestore_status})"

    student = input_payload.get("student", {})
    if not isinstance(student, dict):
        student = {}

    student_name = str(student.get("student_name", "")).strip()
    safe_student_name = firestore_safe_id(student_name) if student_name else None

    created_at = now_iso()

    doc = {
        "session_id": session_id,
        "doc_id": session_id,
        "created_at": created_at,
        "grade": input_payload.get("grade", None),
        "student": student,
        "responses": input_payload.get("responses", []),
        "report": output,
    }

    # --- MAIN ADMIN SAVE ---
    db.collection(FIREBASE_COLLECTION).document(session_id).set(doc)

    # --- STUDENT VIEW SAVE ---
    if safe_student_name:
        db.collection("students").document(safe_student_name).set(
            {"student_name": student_name, "updated_at": created_at},
            merge=True,
        )

        db.collection("students") \
            .document(safe_student_name) \
            .collection(FIREBASE_COLLECTION) \
            .document(session_id) \
            .set(doc)

    return True, f"Saved: {FIREBASE_COLLECTION}/{session_id}"


def async_firestore_save(session_id, data, output):
    try:
        ok, msg = save_session_to_firestore(session_id, data, output)
        print(f"✅ Firestore SAVE DONE: ok={ok} | {msg}")
    except Exception as e:
        print("❌ Firestore SAVE FAILED:", repr(e))


# ---------------------------
# Routes
# ---------------------------
@app.route("/health", methods=["GET"])
def health():
    return jsonify({
        "status": "ok",
        "timestamp": now_iso(),
        "mode": "RULE_BASED + GROQ_REPORT + FIRESTORE_SAVE + ADMIN_FETCH",
        "groq_key_loaded": bool(GROQ_API_KEY),
        "groq_model": GROQ_MODEL,
        "groq_timeout_sec": GROQ_TIMEOUT_SEC,
        "firestore_enabled": bool(db),
        "firestore_status": _firestore_status,
        "firestore_project_id": _firestore_project_id,
        "firestore_collection": FIREBASE_COLLECTION,
    })


# ✅ ADMIN ROUTE: get all sessions
@app.route("/sessions", methods=["GET"])
def sessions():
    if db is None:
        return jsonify({"ok": False, "error": f"Firestore not enabled ({_firestore_status})"}), 500

    try:
        docs = (
            db.collection(FIREBASE_COLLECTION)
            .order_by("created_at", direction="DESCENDING")
            .stream()
        )

        out = []
        for d in docs:
            x = d.to_dict() or {}
            x["doc_id"] = d.id
            out.append(x)

        return jsonify({"ok": True, "count": len(out), "sessions": out})

    except Exception as e:
        return jsonify({"ok": False, "error": str(e)}), 500


# ✅ ADMIN ROUTE: filter sessions by student
@app.route("/sessions/<student_name>", methods=["GET"])
def sessions_by_student(student_name):
    if db is None:
        return jsonify({"ok": False, "error": f"Firestore not enabled ({_firestore_status})"}), 500

    safe_name = firestore_safe_id(student_name)

    try:
        docs = (
            db.collection("students")
            .document(safe_name)
            .collection(FIREBASE_COLLECTION)
            .order_by("created_at", direction="DESCENDING")
            .stream()
        )

        out = []
        for d in docs:
            x = d.to_dict() or {}
            x["doc_id"] = d.id
            out.append(x)

        return jsonify({"ok": True, "student_name": student_name, "count": len(out), "sessions": out})

    except Exception as e:
        return jsonify({"ok": False, "error": str(e)}), 500


@app.route("/predict", methods=["POST"])
def predict():
    start = time.time()

    try:
        data = request.get_json(force=True)
    except Exception as e:
        return jsonify({"error": "Invalid JSON payload", "message": str(e)}), 400

    session_id = str(data.get("session_id") or f"NS_{int(time.time()*1000)}")
    grade = data.get("grade")
    student = data.get("student", {}) if isinstance(data.get("student", {}), dict) else {}
    responses = data.get("responses", []) or []

    # local save
    try:
        save_payload(session_id, data)
    except Exception as e:
        print("⚠️ local log save failed:", repr(e))

    # ✅ UPDATED rule based risk
    risk_score, confidence, evidence = compute_rule_based_risk(responses)
    risk_band = risk_band_from_score(risk_score)
    recommendations = build_recommendations(risk_band)

    # base output
    output = {
        "session_id": session_id,
        "grade": grade,
        "student": student,
        "risk_band": risk_band,
        "risk_score": risk_score,
        "confidence": confidence,
        "evidence": evidence,
        "recommendations": recommendations,
    }

    # fallback always
    output.update(fallback_teacher_report(risk_band, evidence, recommendations))
    output["genai_status"] = "fallback"
    output["genai_error"] = ""

    # Groq generation
    if GROQ_API_KEY:
        try:
            with ThreadPoolExecutor(max_workers=1) as ex:
                fut = ex.submit(
                    generate_teacher_report,
                    student=student,
                    grade=grade,
                    risk_band=risk_band,
                    risk_score=risk_score,
                    evidence=evidence,
                    recommendations=recommendations,
                    summary_stats={},
                )
                llm_report = fut.result(timeout=GROQ_TIMEOUT_SEC)

            if isinstance(llm_report, dict) and llm_report:
                output.update(llm_report)
                output["genai_status"] = "ok"

        except FuturesTimeout:
            output["genai_status"] = "timeout"
            output["genai_error"] = f"Groq timed out > {GROQ_TIMEOUT_SEC}s"

        except Exception as e:
            output["genai_status"] = "failed"
            output["genai_error"] = str(e)

    else:
        output["genai_status"] = "failed"
        output["genai_error"] = "GROQ_API_KEY missing"

    # Firestore save (sync)
    output["db_saved"] = False
    output["db_status"] = "not attempted"

    if db is None:
        output["db_saved"] = False
        output["db_status"] = f"Firestore disabled ({_firestore_status})"
    else:
        try:
            ok, msg = save_session_to_firestore(session_id, data, output)
            output["db_saved"] = ok
            output["db_status"] = msg
        except Exception as e:
            output["db_saved"] = False
            output["db_status"] = f"save failed: {repr(e)}"

    output["server_time_ms"] = int((time.time() - start) * 1000)

    print(
        f"✅ /predict responded in {output['server_time_ms']}ms | "
        f"genai={output['genai_status']} | db={output['db_status']} | "
        f"risk={risk_score} band={risk_band}"
    )

    return jsonify(output)


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True)

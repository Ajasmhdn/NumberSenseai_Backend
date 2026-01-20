# gemini_report.py (GROQ BASED REPORT GENERATOR)
import os
import json
from groq import Groq


def generate_teacher_report(student, grade, risk_band, risk_score, evidence, recommendations, summary_stats):
    GROQ_API_KEY = os.getenv("GROQ_API_KEY", "").strip()
    if not GROQ_API_KEY:
        raise RuntimeError("GROQ_API_KEY missing")

    MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile").strip()

    client = Groq(api_key=GROQ_API_KEY)

    student_name = ""
    age = ""
    school = ""
    if isinstance(student, dict):
        student_name = student.get("student_name", "")
        age = student.get("age", "")
        school = student.get("school", "")

    sys_prompt = """
You are an expert educational assistant generating a NumberSense screening report.

STRICT RULES:
- This is ONLY a screening tool output, NOT a diagnosis.
- Do NOT claim medical certainty.
- Keep language teacher-friendly and supportive.
- Use only the provided evidence and stats.
- Return ONLY VALID JSON.
- JSON keys MUST be exactly:
  teacher_summary (string),
  strengths (array of strings),
  weaknesses (array of strings),
  tutor_plan (array of strings)
"""

    payload = {
        "student_name": student_name,
        "age": age,
        "school": school,
        "grade": grade,
        "risk_band": risk_band,
        "risk_score": risk_score,
        "evidence": evidence,
        "recommendations": recommendations,
        "summary_stats": summary_stats,
    }

    user_prompt = f"""
Generate teacher report from this data:
{json.dumps(payload, indent=2)}
"""

    resp = client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": sys_prompt.strip()},
            {"role": "user", "content": user_prompt.strip()},
        ],
        temperature=0.35,
        max_tokens=900,
    )

    raw = resp.choices[0].message.content.strip()

    # ---- strict JSON extraction ----
    try:
        start = raw.find("{")
        end = raw.rfind("}")
        cleaned = raw[start:end + 1]
        data = json.loads(cleaned)
    except Exception:
        raise RuntimeError(f"LLM returned non-JSON output: {raw[:400]}")

    # ---- validation ----
    for k in ["teacher_summary", "strengths", "weaknesses", "tutor_plan"]:
        if k not in data:
            raise RuntimeError(f"Missing key in LLM JSON: {k}")

    # ensure correct types
    if not isinstance(data["strengths"], list):
        data["strengths"] = [str(data["strengths"])]
    if not isinstance(data["weaknesses"], list):
        data["weaknesses"] = [str(data["weaknesses"])]
    if not isinstance(data["tutor_plan"], list):
        data["tutor_plan"] = [str(data["tutor_plan"])]

    return data

# report_generator.py
import os
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas


def generate_pdf_report(session_id, student, prediction, out_dir="reports"):
    os.makedirs(out_dir, exist_ok=True)
    pdf_path = os.path.join(out_dir, f"{session_id}.pdf")

    c = canvas.Canvas(pdf_path, pagesize=letter)
    width, height = letter
    y = height - 50

    c.setFont("Helvetica-Bold", 18)
    c.drawString(50, y, "NumberSenseAI - Screening Report")
    y -= 30

    c.setFont("Helvetica", 12)
    c.drawString(50, y, f"Session ID: {session_id}")
    y -= 20

    # Student info
    c.setFont("Helvetica-Bold", 13)
    c.drawString(50, y, "Student Information")
    y -= 20
    c.setFont("Helvetica", 12)
    c.drawString(60, y, f"Name: {student.get('student_name', '')}")
    y -= 18
    c.drawString(60, y, f"Student ID: {student.get('student_id', '')}")
    y -= 18
    c.drawString(60, y, f"Age: {student.get('age', '')}")
    y -= 18
    c.drawString(60, y, f"School: {student.get('school', '')}")
    y -= 30

    # Prediction
    c.setFont("Helvetica-Bold", 13)
    c.drawString(50, y, "AI Risk Summary")
    y -= 20

    c.setFont("Helvetica", 12)
    c.drawString(60, y, f"Risk Band: {prediction.get('risk_band', 'N/A')}")
    y -= 18
    c.drawString(60, y, f"Risk Score: {prediction.get('risk_score', 'N/A')}")
    y -= 18
    c.drawString(60, y, f"Confidence: {prediction.get('confidence', 'N/A')}")
    y -= 30

    # Evidence
    c.setFont("Helvetica-Bold", 13)
    c.drawString(50, y, "Evidence (Explainability)")
    y -= 20
    c.setFont("Helvetica", 12)
    for ev in prediction.get("evidence", [])[:8]:
        c.drawString(60, y, f"- {ev}")
        y -= 16

    y -= 15
    c.setFont("Helvetica-Bold", 13)
    c.drawString(50, y, "Recommendations")
    y -= 20
    c.setFont("Helvetica", 12)
    for rec in prediction.get("recommendations", [])[:8]:
        c.drawString(60, y, f"- {rec}")
        y -= 16

    c.showPage()
    c.save()
    return pdf_path

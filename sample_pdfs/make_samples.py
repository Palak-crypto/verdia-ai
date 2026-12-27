"""Creates the fictional test PDFs:  python sample_pdfs/make_samples.py  (needs requirements-dev)."""
from pathlib import Path

from reportlab.lib.pagesizes import A4
from reportlab.lib.pdfencrypt import StandardEncryption
from reportlab.pdfgen import canvas

HERE = Path(__file__).resolve().parent


def make(name, pages, **options):
    pdf = canvas.Canvas(str(HERE / name), pagesize=A4, **options)
    for lines in pages:
        y = 780
        for line in lines:
            pdf.drawString(60, y, line)
            y -= 18
        if not lines:
            pdf.rect(60, 300, 400, 400, fill=1)  # a picture with no text, like a scan
        pdf.showPage()
    pdf.save()


make("employee_handbook.pdf", [
    ["Bluefern Labs Employee Handbook", "", "Annual Leave",
     "Full-time employees receive 24 days of paid annual leave per calendar year.",
     "Up to 5 unused days may be carried into the next year.",
     "Carried days expire on 31 March."],
    ["Remote Work Policy", "",
     "Employees may work remotely up to 3 days per week.",
     "Tuesday is the mandatory in-office day.",
     "A one-time home office allowance of 15000 rupees is available."],
])
make("project_orion.pdf", [
    ["Project Orion Status Report", "", "Budget Summary",
     "The approved budget for Project Orion is 4.2 million rupees.",
     "Spending to date is 1.9 million rupees."],
    ["Delivery Timeline", "",
     "The pilot launch is scheduled for 14 June.",
     "The project lead is Meera Nair."],
])
make("scanned_example.pdf", [[]])
make("password_protected.pdf", [["Secret content"]],
     encrypt=StandardEncryption("secret", ownerPassword="owner"))
(HERE / "corrupted_example.pdf").write_bytes(b"%PDF-1.7\nthis file is deliberately broken")
(HERE / "empty_example.pdf").write_bytes(b"")
print("Sample PDFs written to", HERE)

"""
export_report — Compiles query results and analysis into a PDF summary.
"""

from fpdf import FPDF
from fpdf.enums import XPos, YPos
from pathlib import Path
import datetime
import pandas as pd

REPORTS_DIR = Path(__file__).parent.parent.parent / "reports"
REPORTS_DIR.mkdir(exist_ok=True)


class _PDF(FPDF):
    def header(self):
        self.set_font("Helvetica", "B", 14)
        self.set_fill_color(30, 58, 138)  # dark blue
        self.set_text_color(255, 255, 255)
        self.cell(0, 12, "DataLens AI  |  Analytics Report", new_x=XPos.LMARGIN, new_y=YPos.NEXT, fill=True, align="C")
        self.set_text_color(0, 0, 0)
        self.ln(4)

    def footer(self):
        self.set_y(-12)
        self.set_font("Helvetica", "I", 8)
        self.set_text_color(120, 120, 120)
        self.cell(0, 8, f"Generated {datetime.datetime.now().strftime('%Y-%m-%d %H:%M')}  |  Page {self.page_no()}", align="C")


def export_report(
    title: str,
    question: str,
    summary: str,
    sql: str,
    rows: list[dict],
    filename: str = "report",
) -> dict:
    """
    Generate a PDF report.

    Args:
        title:    report title
        question: the original user question
        summary:  Claude's narrative analysis / key findings
        sql:      the SQL that was run
        rows:     query result rows (list of dicts)
        filename: base filename (no extension)

    Returns:
        {"success": bool, "path": str, "error": str | None}
    """
    try:
        pdf = _PDF()
        pdf.set_auto_page_break(auto=True, margin=15)
        pdf.add_page()

        # Title block
        pdf.set_font("Helvetica", "B", 16)
        pdf.set_text_color(30, 58, 138)
        pdf.multi_cell(0, 10, title, align="C")
        pdf.ln(2)

        # Question
        pdf.set_font("Helvetica", "B", 11)
        pdf.set_text_color(60, 60, 60)
        pdf.cell(0, 8, "Question", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        pdf.set_font("Helvetica", "", 10)
        pdf.set_text_color(0, 0, 0)
        pdf.multi_cell(0, 7, question)
        pdf.ln(4)

        # Key Findings
        pdf.set_font("Helvetica", "B", 11)
        pdf.set_text_color(60, 60, 60)
        pdf.cell(0, 8, "Key Findings", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        pdf.set_font("Helvetica", "", 10)
        pdf.set_text_color(0, 0, 0)
        pdf.multi_cell(0, 7, summary)
        pdf.ln(4)

        # SQL query
        pdf.set_font("Helvetica", "B", 11)
        pdf.set_text_color(60, 60, 60)
        pdf.cell(0, 8, "SQL Query", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        pdf.set_fill_color(240, 240, 240)
        pdf.set_font("Courier", "", 8)
        pdf.set_text_color(40, 40, 40)
        pdf.multi_cell(0, 6, sql.strip(), fill=True)
        pdf.ln(4)

        # Data table (first 20 rows)
        if rows:
            df = pd.DataFrame(rows).head(20)
            cols = list(df.columns)
            col_w = min(180 // len(cols), 50)

            pdf.set_font("Helvetica", "B", 11)
            pdf.set_text_color(60, 60, 60)
            pdf.cell(0, 8, f"Results (top {len(df)} rows)", new_x=XPos.LMARGIN, new_y=YPos.NEXT)

            # Header row
            pdf.set_fill_color(30, 58, 138)
            pdf.set_text_color(255, 255, 255)
            pdf.set_font("Helvetica", "B", 8)
            for c in cols:
                pdf.cell(col_w, 7, str(c)[:18], border=1, fill=True)
            pdf.ln()

            # Data rows
            pdf.set_text_color(0, 0, 0)
            pdf.set_font("Helvetica", "", 8)
            for i, row in enumerate(df.to_dict(orient="records")):
                fill = i % 2 == 0
                pdf.set_fill_color(245, 247, 255) if fill else pdf.set_fill_color(255, 255, 255)
                for c in cols:
                    pdf.cell(col_w, 6, str(row[c])[:18], border=1, fill=fill)
                pdf.ln()

        out_path = REPORTS_DIR / f"{filename}.pdf"
        pdf.output(str(out_path))

        return {"success": True, "path": str(out_path), "error": None}
    except Exception as e:
        return {"success": False, "path": None, "error": str(e)}

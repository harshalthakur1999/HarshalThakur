"""Generates realistic enterprise financial & business sample datasets and PDF reports."""

from pathlib import Path
import random
import math
from datetime import datetime, timedelta


def _build_minimal_pdf(pages_text: list[str], output_path: Path) -> None:
    """Create a valid PDF file containing the supplied text pages without external dependencies."""
    objects: list[bytes] = []

    def add_obj(body: bytes) -> int:
        objects.append(body)
        return len(objects)

    catalog_id = add_obj(b"")  # placeholder 1
    pages_id = add_obj(b"")    # placeholder 2
    font_id = add_obj(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")

    page_ids: list[int] = []
    for page_text in pages_text:
        lines = []
        for raw_line in page_text.splitlines():
            safe = raw_line.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
            lines.append(safe)

        stream_cmds = ["BT", "/F1 11 Tf", "50 750 Td", "15 TL"]
        for line in lines:
            stream_cmds.append(f"({line}) Tj T*")
        stream_cmds.append("ET")
        stream_bytes = "\n".join(stream_cmds).encode("latin-1", errors="replace")

        content_id = add_obj(
            f"<< /Length {len(stream_bytes)} >>\nstream\n".encode("ascii")
            + stream_bytes
            + b"\nendstream"
        )
        page_id = add_obj(
            f"<< /Type /Page /Parent {pages_id} 0 R /MediaBox [0 0 612 792] "
            f"/Resources << /Font << /F1 {font_id} 0 R >> >> "
            f"/Contents {content_id} 0 R >>".encode("ascii")
        )
        page_ids.append(page_id)

    kids_str = " ".join(f"{pid} 0 R" for pid in page_ids)
    objects[catalog_id - 1] = f"<< /Type /Catalog /Pages {pages_id} 0 R >>".encode("ascii")
    objects[pages_id - 1] = f"<< /Type /Pages /Kids [{kids_str}] /Count {len(page_ids)} >>".encode("ascii")

    pdf_parts = [b"%PDF-1.4\n"]
    offsets = [0]
    for idx, obj in enumerate(objects, start=1):
        offsets.append(sum(len(p) for p in pdf_parts))
        pdf_parts.append(f"{idx} 0 obj\n".encode("ascii") + obj + b"\nendobj\n")

    xref_offset = sum(len(p) for p in pdf_parts)
    xref_lines = [f"xref\n0 {len(objects) + 1}\n", "0000000000 65535 f \n"]
    for off in offsets[1:]:
        xref_lines.append(f"{off:010d} 00000 n \n")

    trailer = (
        f"trailer\n<< /Size {len(objects) + 1} /Root {catalog_id} 0 R >>\n"
        f"startxref\n{xref_offset}\n%%EOF\n"
    )
    pdf_parts.append("".join(xref_lines).encode("ascii"))
    pdf_parts.append(trailer.encode("ascii"))
    output_path.write_bytes(b"".join(pdf_parts))


def ensure_sample_assets(sample_dir: Path) -> dict[str, Path]:
    """Ensure sample enterprise CSV and PDF report exist on disk."""
    sample_dir.mkdir(parents=True, exist_ok=True)
    csv_path = sample_dir / "enterprise_financial_data.csv"
    pdf_path = sample_dir / "hmt_enterprise_strategy_report.pdf"

    if not csv_path.exists():
        rng = random.Random(42)
        regions = ["North America", "Europe", "APAC", "India", "LATAM"]
        segments = ["Enterprise", "Mid-Market", "SMB", "Startup"]
        categories = ["AI Cloud Suite", "Data Warehouse", "ML Ops Platform", "GenAI Copilot", "Analytics Pro"]
        start_date = datetime(2025, 1, 1)

        rows: list[list[str]] = []
        header = [
            "Record_ID", "Date", "Quarter", "Region", "Customer_Segment", "Product_Category",
            "Revenue", "Operating_Cost", "Profit", "Marketing_Spend",
            "Customer_Tenure_Months", "Support_Tickets", "Monthly_Active_Users", "Churned"
        ]

        for i in range(1, 241):
            dt = start_date + timedelta(days=int(i * 2.8))
            quarter = f"Q{((dt.month - 1) // 3) + 1}-{dt.year}"
            region = regions[i % len(regions)]
            seg = segments[(i * 3) % len(segments)]
            cat = categories[(i * 7) % len(categories)]

            seg_mult = {"Enterprise": 2.4, "Mid-Market": 1.4, "SMB": 0.85, "Startup": 0.55}[seg]
            seasonal = 1.0 + 0.18 * math.sin(i / 18.0) + (i / 600.0)
            marketing = round(rng.uniform(4500, 32000) * seg_mult, 2)
            tenure = rng.randint(2, 60)
            tickets = rng.randint(0, 12)
            mau = int(rng.randint(80, 1800) * seg_mult)

            revenue = round((22000 * seg_mult * seasonal) + (marketing * 2.35) + (mau * 14.5) + rng.gauss(0, 4200), 2)
            revenue = max(8500.0, revenue)
            cost = round(revenue * rng.uniform(0.46, 0.72), 2)
            profit = round(revenue - cost, 2)

            churn_score = (tickets * 0.45) - (tenure * 0.08) - (profit / 25000.0) + rng.gauss(0, 0.6)
            churned = 1 if churn_score > 0.35 else 0

            row = [
                f"HMT-{1000 + i}",
                dt.strftime("%Y-%m-%d"),
                quarter,
                region,
                seg,
                cat,
                f"{revenue:.2f}",
                f"{cost:.2f}",
                f"{profit:.2f}",
                "" if i in (17, 63, 118, 175) else f"{marketing:.2f}",
                str(tenure),
                "" if i in (29, 94, 152) else str(tickets),
                str(mau),
                str(churned),
            ]
            rows.append(row)

        # Inject 4 realistic duplicate rows for data cleaning demonstration
        rows.append(rows[4])
        rows.append(rows[25])
        rows.append(rows[80])
        rows.append(rows[120])

        lines = [",".join(header)] + [",".join(r) for r in rows]
        csv_path.write_text("\n".join(lines), encoding="utf-8")

    if not pdf_path.exists():
        pages = [
            "\n".join([
                "HMT ENTERPRISE AI INTELLIGENCE & DECISION PLATFORM",
                "FY 2026 Financial Performance & Strategic AI Outlook Report",
                "",
                "1. Executive Financial Summary",
                "HMT Enterprise recorded 24.8% year-over-year revenue acceleration across",
                "North America, India, and APAC regions. GenAI Copilot and ML Ops Platform",
                "led gross margin expansion with average operating margins reaching 37.4%.",
                "Enterprise segment accounts contribute 54% of recurring annual revenue.",
                "",
                "2. Customer Retention & Risk Findings",
                "Customers opening more than 6 support tickets per quarter show a 3.2x",
                "higher churn probability when tenure is under 12 months. Proactive",
                "onboarding and automated RAG self-service reduced ticket load by 28%.",
            ]),
            "\n".join([
                "3. AI/ML & Generative AI Investment Roadmap",
                "Key strategic priorities for Q1-Q4:",
                "- Deploy LangGraph multi-agent workflows for automated financial variance triage.",
                "- Scale PyTorch deep learning revenue forecasting across regional P&L units.",
                "- Expand ChromaDB and FAISS semantic search across compliance and audit PDFs.",
                "- Enforce continuous model evaluation covering F1, ROC-AUC, RMSE, and RAG grounding.",
                "",
                "4. Decision Recommendations",
                "Reallocate 15% of low-ROI SMB ad spend toward Enterprise AI Cloud Suite renewals.",
                "Prioritize APAC and India mid-market expansion where LTV/CAC exceeds 4.6x.",
            ]),
        ]
        _build_minimal_pdf(pages, pdf_path)

    return {"csv": csv_path, "pdf": pdf_path}

"""Build the results figure, update the README results block, and render report/report.pdf.

Inputs : data/assignment_results/metrics.json, retrieval_diagnostics.json,
         option_count_baseline.json (python -m kg_rag.pipeline.baseline),
         report/report.md (narrative; `{{placeholders}}` are filled from the metrics)
Outputs: report/accuracy.png, report/report.pdf, README.md (RESULTS block)

    python scripts/make_report.py
"""
import json
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from kg_rag.pipeline.evaluate import to_markdown  # noqa: E402

RESULTS = ROOT / "data" / "assignment_results"
REPORT = ROOT / "report"
LABELS = {0: "KG-RAG (baseline)", 1: "I. JSON context", 2: "II. Prior knowledge",
          3: "III. JSON + prior", 4: "Option-aware + III (extra)",
          5: "Always-pick instruction only", 6: "Hints only", 7: "Option-aware + II", 8: "No context"}
INK, INK2, GRID, BLUE, GRAY = "#0b0b0b", "#52514e", "#e4e3df", "#2a78d6", "#a3a29b"


def figure(metrics: dict, option_count: dict) -> Path:
    modes = sorted(metrics)
    bars = [(option_count["accuracy"], option_count["ci95"])]
    bars += [(metrics[m]["robust_accuracy"], metrics[m]["robust_ci95"]) for m in modes]
    acc = [a for a, _ in bars]
    lo = [a - ci[0] for a, ci in bars]
    hi = [ci[1] - a for a, ci in bars]
    fig, ax = plt.subplots(figsize=(7.2, 0.5 * len(bars) + 1.0), dpi=200)
    y = list(range(len(bars)))[::-1]
    colors = [GRAY] + [GRAY if m == 0 else BLUE for m in modes]
    ax.barh(y, acc, height=0.55, color=colors, zorder=2)
    ax.errorbar(acc, y, xerr=[lo, hi], fmt="none", ecolor=INK2, elinewidth=1, capsize=3, zorder=3)
    for yi, a, h in zip(y, acc, hi):
        ax.text(a + h + 1.0, yi, f"{a:.1f}%", va="center", fontsize=9, color=INK)
    ax.set_yticks(y, ["Option count (no answer LLM)"] + [LABELS[m] for m in modes], fontsize=9, color=INK)
    ax.set_xlim(0, 100)
    ax.set_xlabel("Accuracy on 306 BiomixQA MCQs (%) - bars: 95% Wilson CI", fontsize=8.5, color=INK2)
    ax.grid(axis="x", color=GRID, linewidth=0.8, zorder=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(axis="x", colors=INK2, labelsize=8)
    ax.tick_params(axis="y", length=0)
    fig.tight_layout()
    REPORT.mkdir(exist_ok=True)
    out = REPORT / "accuracy.png"
    fig.savefig(out, facecolor="white")
    plt.close(fig)
    return out


def fill(template: str, metrics: dict, diag: dict, option_count: dict) -> str:
    values = {f"acc{m}": f"{r['robust_accuracy']:.1f}" for m, r in metrics.items()}
    values.update({f"strict{m}": f"{r['strict_accuracy']:.1f}" for m, r in metrics.items()})
    values.update({f"delta{m}": f"{r.get('delta_vs_baseline', 0):+.1f}" for m, r in metrics.items()})
    values.update({f"p{m}": f"{r.get('mcnemar_p_vs_baseline', 1):.3g}" for m, r in metrics.items()})
    values.update({f"recall{m}": f"{r.get('context_answer_recall', 0):.1f}" for m, r in metrics.items()})
    values.update({f"pair_p{m}": f"{r.get('pair_level_p_vs_baseline', 1):.2g}" for m, r in metrics.items()})
    values.update({k: str(v) for k, v in diag.items()})
    values["count_acc"] = f"{option_count['accuracy']:.1f}"
    for m, r in option_count["modes_vs_option_count"].items():
        values[f"count_delta{m}"] = f"{r['delta']:+.1f}"
        values[f"count_p{m}"] = f"{r['pair_level_p']:.2g}"
    values["table"] = to_markdown(metrics)
    values["model"] = metrics[min(metrics)]["file"].split("_kg_rag")[0].replace("_", "-")
    return re.sub(r"\{\{(\w[\w%\-]*)\}\}", lambda m: values.get(m.group(1), m.group(0)), template)


def update_readme(metrics: dict, model: str, option_count: dict):
    best = max((m for m in metrics if m != 0), key=lambda m: metrics[m]["robust_accuracy"])
    block = (
        f"### Results ({model}, 306 questions)\n\n"
        f"![accuracy](report/accuracy.png)\n\n{to_markdown(metrics)}\n\n"
        f"Best variant: **{LABELS[best]}**, {metrics[best]['robust_accuracy']:.1f}% vs "
        f"{metrics[0]['robust_accuracy']:.1f}% for the KG-RAG baseline. "
        f"A baseline with no answer LLM, which picks the option mentioned by the most matched diseases, "
        f"scores {option_count['accuracy']:.1f}%. "
        f"The full write-up is in [report/report.pdf](report/report.pdf)."
    )
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    readme = re.sub(r"<!-- RESULTS:START -->.*<!-- RESULTS:END -->",
                    lambda _: f"<!-- RESULTS:START -->\n{block}\n<!-- RESULTS:END -->", readme, flags=re.S)
    (ROOT / "README.md").write_text(readme, encoding="utf-8")


def md_to_pdf(md: str, out: Path, image: Path):
    """Tiny Markdown subset -> PDF (headings, paragraphs, bullets, tables, code, images)."""
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import cm
    from reportlab.platypus import (Image, ListFlowable, ListItem, Paragraph, Preformatted, SimpleDocTemplate,
                                    Spacer, Table, TableStyle)

    ss = getSampleStyleSheet()
    body = ParagraphStyle("b", parent=ss["BodyText"], fontName="Times-Roman", fontSize=9.6, leading=12.2,
                          spaceAfter=4, alignment=4)
    h1 = ParagraphStyle("h1", parent=ss["Title"], fontName="Times-Bold", fontSize=15, leading=18, spaceAfter=2)
    h2 = ParagraphStyle("h2", parent=ss["Heading2"], fontName="Times-Bold", fontSize=11.5, spaceBefore=6, spaceAfter=3)
    sub = ParagraphStyle("s", parent=body, alignment=1, fontSize=9.5, textColor=colors.HexColor(INK2))
    cell = ParagraphStyle("c", parent=body, fontSize=8, leading=9.5, alignment=0, spaceAfter=0)
    code = ParagraphStyle("code", parent=ss["Code"], fontSize=7.2, leading=8.6, backColor=colors.HexColor("#f4f4f2"))

    def inline(t):
        t = t.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
        # Times-Roman has no glyphs for these; the built-in Symbol font does
        t = re.sub("([Δα→≈≤≥±])", r"<font face='Symbol'>\1</font>", t)
        t = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", t)
        t = re.sub(r"(?<!\w)\*(.+?)\*(?!\w)", r"<i>\1</i>", t)
        t = re.sub(r"`(.+?)`", r"<font face='Courier'>\1</font>", t)
        return re.sub(r"\[(.+?)\]\((.+?)\)", r"<link href='\2' color='#2a78d6'>\1</link>", t)

    story, lines, i = [], md.splitlines(), 0
    while i < len(lines):
        line = lines[i]
        if line.startswith("# "):
            story.append(Paragraph(inline(line[2:]), h1))
        elif line.startswith("_") and line.endswith("_"):
            story.append(Paragraph(inline(line.strip("_")), sub))
        elif line.startswith("## "):
            story.append(Paragraph(inline(line[3:]), h2))
        elif line.strip() == "[[FIGURE]]":
            img = Image(str(image), width=15 * cm, height=15 * cm * plt.imread(str(image)).shape[0] / plt.imread(str(image)).shape[1])
            story += [img, Spacer(1, 4)]
        elif line.startswith("```"):
            block = []
            i += 1
            while not lines[i].startswith("```"):
                block.append(lines[i])
                i += 1
            story.append(Preformatted("\n".join(block), code))
        elif line.startswith("|"):
            rows = []
            while i < len(lines) and lines[i].startswith("|"):
                if not re.match(r"^\|[-| :]+\|$", lines[i]):
                    rows.append([Paragraph(inline(c.strip()), cell) for c in lines[i].strip("|").split("|")])
                i += 1
            t = Table(rows, repeatRows=1, hAlign="CENTER")
            t.setStyle(TableStyle([("LINEBELOW", (0, 0), (-1, 0), 0.8, colors.black),
                                   ("LINEABOVE", (0, 0), (-1, 0), 0.8, colors.black),
                                   ("LINEBELOW", (0, -1), (-1, -1), 0.8, colors.black),
                                   ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                                   ("TOPPADDING", (0, 0), (-1, -1), 1.5), ("BOTTOMPADDING", (0, 0), (-1, -1), 1.5)]))
            story += [t, Spacer(1, 5)]
            continue
        elif line.startswith("- "):
            items = []
            while i < len(lines) and lines[i].startswith("- "):
                items.append(ListItem(Paragraph(inline(lines[i][2:]), body), leftIndent=10))
                i += 1
            story.append(ListFlowable(items, bulletType="bullet", start="•", leftIndent=10, bulletFontSize=7))
            continue
        elif line.strip():
            para = [line]
            while i + 1 < len(lines) and lines[i + 1].strip() and not re.match(r"^(#|- |\||```|\[\[|_)", lines[i + 1]):
                i += 1
                para.append(lines[i])
            story.append(Paragraph(inline(" ".join(para)), body))
        i += 1
    SimpleDocTemplate(str(out), pagesize=A4, leftMargin=1.8 * cm, rightMargin=1.8 * cm,
                      topMargin=1.5 * cm, bottomMargin=1.5 * cm, title="KG-RAG++ report").build(story)


def main():
    metrics = {int(k): v for k, v in json.loads((RESULTS / "metrics.json").read_text()).items()}
    diag_path = RESULTS / "retrieval_diagnostics.json"
    diag = json.loads(diag_path.read_text()) if diag_path.exists() else {}
    diag = {re.sub(r"\W", "_", k).strip("_"): v for k, v in diag.items()}
    option_count = json.loads((RESULTS / "option_count_baseline.json").read_text(encoding="utf-8"))
    img = figure(metrics, option_count)
    md = fill((REPORT / "report.md").read_text(encoding="utf-8"), metrics, diag, option_count)
    (REPORT / "report_filled.md").write_text(md, encoding="utf-8")
    md_to_pdf(md, REPORT / "report.pdf", img)
    update_readme(metrics, metrics[0]["file"].split("_kg_rag")[0].replace("_", "-"), option_count)
    print("wrote", img, REPORT / "report.pdf")


if __name__ == "__main__":
    main()

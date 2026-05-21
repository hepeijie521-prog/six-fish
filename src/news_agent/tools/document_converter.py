"""文档转换工具：支持 Word 与 PDF 的双向基础转换。"""

from __future__ import annotations

import subprocess
from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from pypdf import PdfReader
from reportlab.lib.pagesizes import A4
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.cidfonts import UnicodeCIDFont
from reportlab.pdfgen import canvas
from docx.shared import Pt


def _ensure_parent(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


def normalize_official_letter_layout(input_path: str, output_path: str) -> str:
    """公函排版修正：标题居中、正文居中、末尾落款右对齐。"""
    src = Path(input_path).expanduser().resolve()
    dst = Path(output_path).expanduser().resolve()
    if src.suffix.lower() != ".docx":
        raise ValueError("输入文件必须是 .docx")
    if not src.exists():
        raise FileNotFoundError(f"文件不存在: {src}")

    doc = Document(str(src))
    non_empty = [p for p in doc.paragraphs if (p.text or "").strip()]
    if not non_empty:
        _ensure_parent(dst)
        doc.save(str(dst))
        return str(dst)

    # 标题：首个非空段落，居中并加大字号。
    title = non_empty[0]
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    for run in title.runs:
        run.bold = True
        run.font.size = Pt(22)

    # 正文默认居中（按用户反馈的视觉要求）。
    body_paragraphs = non_empty[1:]
    for p in body_paragraphs:
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER

    # 落款通常在末尾，默认将最后两个非空段右对齐。
    tail = non_empty[-2:] if len(non_empty) >= 2 else non_empty[-1:]
    for p in tail:
        p.alignment = WD_ALIGN_PARAGRAPH.RIGHT

    _ensure_parent(dst)
    doc.save(str(dst))
    return str(dst)


def compact_docx_remove_page_breaks(input_path: str, output_path: str) -> str:
    """压缩版式：移除硬分页与过多空行，减少被动分页。"""
    src = Path(input_path).expanduser().resolve()
    dst = Path(output_path).expanduser().resolve()
    if src.suffix.lower() != ".docx":
        raise ValueError("输入文件必须是 .docx")
    if not src.exists():
        raise FileNotFoundError(f"文件不存在: {src}")

    doc = Document(str(src))

    # 1) 清理 run 级硬分页 <w:br w:type="page"/>。
    for para in doc.paragraphs:
        for run in para.runs:
            br_nodes = run._element.xpath('.//w:br[@w:type="page"]')
            for br in br_nodes:
                br.getparent().remove(br)

    # 2) 清理连续空段（保留最多 1 个空段）。
    empty_streak = 0
    to_remove = []
    for para in doc.paragraphs:
        text = (para.text or "").strip()
        if not text:
            empty_streak += 1
            if empty_streak >= 2:
                to_remove.append(para)
        else:
            empty_streak = 0

    for para in to_remove:
        p = para._element
        p.getparent().remove(p)

    # 3) 清理段落级分页属性 <w:pageBreakBefore/>。
    for para in doc.paragraphs:
        ppr = para._element.find(qn("w:pPr"))
        if ppr is None:
            continue
        pb = ppr.find(qn("w:pageBreakBefore"))
        if pb is not None:
            ppr.remove(pb)

    _ensure_parent(dst)
    doc.save(str(dst))
    return str(dst)


def _convert_with_libreoffice(input_path: Path, output_path: Path, target_ext: str) -> str:
    """优先使用 LibreOffice 进行版式转换，保留格式能力更好。"""
    _ensure_parent(output_path)
    cmd = [
        "soffice",
        "--headless",
        "--convert-to",
        target_ext,
        "--outdir",
        str(output_path.parent),
        str(input_path),
    ]
    completed = subprocess.run(cmd, capture_output=True, text=True)
    if completed.returncode != 0:
        raise RuntimeError(
            f"LibreOffice 转换失败: {completed.stderr.strip() or completed.stdout.strip()}"
        )

    converted = output_path.parent / f"{input_path.stem}.{target_ext}"
    if not converted.exists():
        raise RuntimeError("LibreOffice 未生成目标文件")
    if converted.resolve() != output_path.resolve():
        converted.replace(output_path)
    return str(output_path)


def convert_docx_to_pdf(input_path: str, output_path: str) -> str:
    """将 docx 转换为 PDF。

    默认优先使用 LibreOffice 保留版式；不可用时回退到基础文本模式。
    """
    src = Path(input_path).expanduser().resolve()
    dst = Path(output_path).expanduser().resolve()
    if src.suffix.lower() != ".docx":
        raise ValueError("输入文件必须是 .docx")
    if not src.exists():
        raise FileNotFoundError(f"文件不存在: {src}")

    # 高保真路径：借助 LibreOffice 渲染引擎尽量保留原始格式。
    try:
        return _convert_with_libreoffice(src, dst, "pdf")
    except Exception:
        # 回退路径：至少保证可用输出。
        pass

    doc = Document(str(src))
    _ensure_parent(dst)

    pdfmetrics.registerFont(UnicodeCIDFont("STSong-Light"))
    c = canvas.Canvas(str(dst), pagesize=A4)
    width, height = A4
    x = 40
    y = height - 50
    line_height = 18

    for p in doc.paragraphs:
        text = (p.text or "").strip()
        if not text:
            y -= line_height
            if y < 50:
                c.showPage()
                c.setFont("STSong-Light", 11)
                y = height - 50
            continue

        c.setFont("STSong-Light", 11)
        chunks = [text[i : i + 48] for i in range(0, len(text), 48)]
        for line in chunks:
            if y < 50:
                c.showPage()
                c.setFont("STSong-Light", 11)
                y = height - 50
            c.drawString(x, y, line)
            y -= line_height

    c.save()
    return str(dst)


def convert_pdf_to_docx(input_path: str, output_path: str) -> str:
    """将 PDF 转换为 docx。

    优先尝试 LibreOffice；失败后回退为文本提取模式。
    """
    src = Path(input_path).expanduser().resolve()
    dst = Path(output_path).expanduser().resolve()
    if src.suffix.lower() != ".pdf":
        raise ValueError("输入文件必须是 .pdf")
    if not src.exists():
        raise FileNotFoundError(f"文件不存在: {src}")

    try:
        return _convert_with_libreoffice(src, dst, "docx")
    except Exception:
        pass

    reader = PdfReader(str(src))
    doc = Document()
    for page in reader.pages:
        text = (page.extract_text() or "").strip()
        if text:
            for para in text.split("\n"):
                doc.add_paragraph(para)
        else:
            doc.add_paragraph("(该页无可提取文本)")

    _ensure_parent(dst)
    doc.save(str(dst))
    return str(dst)

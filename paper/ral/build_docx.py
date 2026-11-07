"""RA-L LaTeX -> editable Word copy (needs pypandoc_binary, python-docx). Usage: python build_docx.py <ral_dir> <work_dir> <out.docx>"""
import re
import subprocess
import sys
from pathlib import Path

import pypandoc
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

ral, work, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
(work / "figures").mkdir(parents=True, exist_ok=True)
tex = (ral / "watfnet_ral.tex").read_text()
aux = (ral / "watfnet_ral.aux").read_text()
labels = dict(re.findall(r"\\newlabel\{([^}]+)\}\{\{([^}]*)\}", aux))
cites = {k: int(v) for k, v in re.findall(r"\\bibcite\{([^}]+)\}\{(\d+)\}", aux)}


def cite(m):
    nums = sorted(cites[k.strip()] for k in m.group(1).split(","))
    groups, run = [], [nums[0]]
    for n in nums[1:]:
        if n == run[-1] + 1:
            run.append(n)
        else:
            groups.append(run)
            run = [n]
    groups.append(run)
    return ", ".join(f"[{g[0]}]--[{g[-1]}]" if len(g) > 2 else ", ".join(f"[{n}]" for n in g) for g in groups)


# body: inline generated table rows, drop layout-only commands
tex = re.sub(r"\\inputrows\{([^}]+)\}", lambda m: (ral / m.group(1)).read_text(), tex)
tex = re.sub(r"\\title\{\\LARGE \\bf\s*", r"\\title{", tex)
for cmd in [r"\\thispagestyle\{empty\}", r"\\pagestyle\{empty\}", r"\\balance", r"\\footnotesize", r"\\scriptsize",
            r"\\IEEEoverridecommandlockouts", r"\\overrideIEEEmargins", r"\\setlength\{\\tabcolsep\}\{[^}]*\}",
            r"\\makeatletter.*?\\makeatother", r"\\cmidrule(\([^)]*\))?\{[^}]*\}"]:
    tex = re.sub(cmd, "", tex)
tex = tex.replace(r"\hfill", " ")
tex = re.sub(r"\\cite\{([^}]+)\}", cite, tex)
tex = re.sub(r"\\ref\{([^}]+)\}", lambda m: labels[m.group(1)], tex)

# number captions as the PDF does
def number_float(m):
    env, block = m.group(1), m.group(0)
    lab = re.search(r"\\label\{([^}]+)\}", block).group(1)
    tag = f"Fig. {labels[lab]}. " if env.startswith("figure") else f"TABLE {labels[lab]}: "
    return block.replace(r"\caption{", r"\caption{" + tag, 1)
tex = re.sub(r"\\begin\{(figure\*?|table)\}.*?\\end\{\1\}", number_float, tex, flags=re.S)

# vector figures -> PNG
def fig(m):
    src = ral / m.group(2)
    if src.suffix == ".pdf":
        png = work / "figures" / src.stem
        subprocess.run(["pdftoppm", "-r", "250", "-png", "-singlefile", str(src), str(png)], check=True)
        return f"\\includegraphics[{m.group(1)}]{{{png}.png}}"
    return f"\\includegraphics[{m.group(1)}]{{{src}}}"
tex = re.sub(r"\\includegraphics\[([^\]]*)\]\{([^}]+)\}", fig, tex)

# keywords and references as plain paragraphs
tex = re.sub(r"\\begin\{keywords\}(.*?)\\end\{keywords\}", r"\\noindent\\textbf{\\emph{Index Terms}---\1}", tex, flags=re.S)
bib = re.findall(r"\\bibitem\{([^}]+)\}\s*(.*?)(?=\\bibitem|\\end\{thebibliography\})", tex, re.S)
refs = "\\section*{References}\n" + "\n\n".join(f"[{cites[k]}] {t.strip()}" for k, t in bib) + "\n"
tex = re.sub(r"\\begin\{thebibliography\}.*?\\end\{thebibliography\}", lambda m: refs, tex, flags=re.S)
(work / "ral_flat.tex").write_text(tex)

pypandoc.convert_file(str(work / "ral_flat.tex"), "docx", format="latex", outputfile=str(out),
                      extra_args=["--resource-path", str(ral)])

# IEEE-like look: Times 10 pt, Letter, 0.75 in margins, numbered section headings
d = Document(str(out))
for s in d.sections:
    s.page_width, s.page_height = Inches(8.5), Inches(11)
    s.left_margin = s.right_margin = s.top_margin = s.bottom_margin = Inches(0.75)
for st in d.styles:
    if st.type == 1:
        st.font.name = "Times New Roman"
        rpr = st.element.get_or_add_rPr()
        rf = rpr.find(qn("w:rFonts"))
        if rf is None:
            rf = OxmlElement("w:rFonts")
        for a in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
            rf.set(qn(a), "Times New Roman")
        for a in ("w:asciiTheme", "w:hAnsiTheme", "w:cstheme", "w:eastAsiaTheme"):
            rf.attrib.pop(qn(a), None)
        if rf.getparent() is None:
            rpr.append(rf)
        if st.font.color is not None and st.font.color.type is not None:
            st.font.color.rgb = RGBColor(0, 0, 0)
for name, size in [("Normal", 10), ("Body Text", 10), ("First Paragraph", 10), ("Compact", 10), ("Title", 22),
                   ("Abstract", 9), ("Heading 1", 10), ("Heading 2", 10), ("Image Caption", 8), ("Table Caption", 8)]:
    if name in [s.name for s in d.styles]:
        st = d.styles[name]
        st.font.size = Pt(size)
        pf = st.paragraph_format
        pf.space_after = Pt(3)
        if name in ("Body Text", "First Paragraph", "Normal"):
            pf.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            pf.space_before = Pt(0)
            pf.line_spacing = 1.0
        if name.startswith("Heading"):
            st.font.bold = name == "Heading 1"
            st.font.italic = name == "Heading 2"
            pf.space_before = Pt(8)
        if name.endswith("Caption"):
            st.font.italic = False
            pf.alignment = WD_ALIGN_PARAGRAPH.CENTER if name == "Table Caption" else WD_ALIGN_PARAGRAPH.JUSTIFY
d.styles["Title"].paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
roman = ["I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X"]
h1 = h2 = 0
for p in d.paragraphs:
    if p.style.name == "Heading 1" and p.text.strip() != "References":
        h1, h2 = h1 + 1, 0
        p.runs[0].text = f"{roman[h1 - 1]}. " + p.runs[0].text
        for r in p.runs:
            r.text = r.text.upper()
    elif p.style.name == "Heading 1":
        p.runs[0].text = "REFERENCES"
    elif p.style.name == "Heading 2":
        h2 += 1
        p.runs[0].text = f"{'ABCDEFGH'[h2 - 1]}. " + p.runs[0].text
    elif p.style.name == "Author":
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    if re.match(r"\[\d+\] ", p.text):
        p.paragraph_format.left_indent, p.paragraph_format.first_line_indent = Inches(0.3), Inches(-0.3)
        for r in p.runs:
            r.font.size = Pt(8)
    if p.text.startswith("Index Terms"):
        for r in p.runs:
            r.font.size = Pt(9)
# tables: centered, full horizontal rules top/bottom, 8 pt text
for t in d.tables:
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for row in t.rows:
        for c in row.cells:
            for p in c.paragraphs:
                p.paragraph_format.space_after = Pt(0)
                for r in p.runs:
                    r.font.size = Pt(8)
    tblPr = t._tbl.tblPr
    borders = OxmlElement("w:tblBorders")
    for edge in ("top", "bottom"):
        e = OxmlElement(f"w:{edge}")
        e.set(qn("w:val"), "single"), e.set(qn("w:sz"), "8"), e.set(qn("w:color"), "000000")
        borders.append(e)
    tblPr.append(borders)
d.core_properties.author = ""
d.core_properties.last_modified_by = ""
d.core_properties.title = "WATF-Net"
d.save(str(out))
print("wrote", out)

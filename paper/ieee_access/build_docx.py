"""
Builds the IEEE Access Word submission (watfnet_access.docx) from watfnet_access.tex, using the
official IEEE Access Word template (Access-Template-2024.docx) and its own paragraph styles.
The LaTeX file stays the single source of the text: run this after every change to it.

  python paper/ieee_access/build_docx.py
"""
import argparse
import re
import shutil
import subprocess
import tempfile
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
TEX = HERE / "watfnet_access.tex"
FIG = HERE.parent / "figures"

TEXT_W = 10040          # twips between the template's margins (11520 - 2 * 740)
COL_W = (TEXT_W - 400) // 2
EMU_PER_TWIP = 635
RID_HEADER, RID_FOOTER = "rId12", "rId13"   # template's running header and footer
HEADER_TEXT = "N. Vishnoi: Weather-and-Time-of-Day FiLM Network on BDD100K"
YEAR = "2026"


def esc(s):
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


# ---------------------------------------------------------------- LaTeX -> runs
MATH_SYM = {r"\times": "×", r"\alpha": "α", r"\beta": "β", r"\gamma": "γ", r"\delta": "δ",
            r"\sigma": "σ", r"\sim": "∼", r"\leftarrow": "←", r"\odot": "⊙", r"\dagger": "†"}


def math_runs(m, fmt):
    """Inline math -> runs: Latin letters italic, digits and symbols upright, _ and ^ as sub/superscript."""
    m = m.replace(r"\!", "").replace("{=}", "=").replace(r"{\times}", r"\times").replace(r"{\sim}", r"\sim")
    out, i = [], 0
    while i < len(m):
        c = m[i]
        if c == "\\":
            name = re.match(r"\\[a-zA-Z]+", m[i:]).group(0)
            out.append((MATH_SYM[name], fmt))
            i += len(name)
        elif c in "_^":
            i += 1
            if m[i] == "{":
                j = m.index("}", i)
                arg, i = m[i + 1:j], j + 1
            else:
                arg, i = m[i], i + 1
            vf = dict(fmt, va="subscript" if c == "_" else "superscript")
            out.extend((t, dict(f, va=vf["va"])) for t, f in math_runs(arg, fmt))
        elif c in "{}":
            i += 1
        elif c.isalpha():
            out.append((c, dict(fmt, i=True)))
            i += 1
        else:
            out.append((c.replace("-", "−"), fmt))
            i += 1
    return out


class Refs:
    def __init__(self):
        self.cite, self.label = {}, {}


def group(s, i):
    """s[i] == '{': return (content, index after the closing brace)."""
    depth, j = 0, i
    while True:
        if s[j] == "{":
            depth += 1
        elif s[j] == "}":
            depth -= 1
            if depth == 0:
                return s[i + 1:j], j + 1
        j += 1


def cite_text(keys, refs):
    nums = sorted(refs.cite[k] for k in keys)
    parts, k = [], 0
    while k < len(nums):
        j = k
        while j + 1 < len(nums) and nums[j + 1] == nums[j] + 1:
            j += 1
        parts.append(f"[{nums[k]}]–[{nums[j]}]" if j - k >= 2 else
                     ", ".join(f"[{n}]" for n in nums[k:j + 1]))
        k = j + 1
    return ", ".join(parts)


def runs(s, refs, fmt=None):
    """LaTeX inline text -> list of (text, fmt) with fmt keys b, i, mono, va."""
    fmt = fmt or {}
    out, buf, i = [], [], 0

    def flush():
        if buf:
            out.append(("".join(buf), fmt))
            buf.clear()

    while i < len(s):
        c = s[i]
        if c == "\\":
            m = re.match(r"\\([a-zA-Z@]+|.)", s[i:])
            name, i = m.group(1), i + len(m.group(0))
            if name in ("textbf", "emph", "texttt", "url", "PARstart"):
                arg, i = group(s, i)
                flush()
                f = dict(fmt, **{"textbf": {"b": True}, "emph": {"i": True}, "texttt": {"mono": True},
                                 "url": {}, "PARstart": {}}[name])
                if name == "url":
                    out.append((arg, f))
                elif name == "PARstart":
                    arg2, i = group(s, i)
                    out.extend(runs(arg + arg2, refs, f))
                else:
                    out.extend(runs(arg, refs, f))
            elif name == "cite":
                arg, i = group(s, i)
                buf.append(cite_text([k.strip() for k in arg.split(",")], refs))
            elif name == "ref":
                arg, i = group(s, i)
                buf.append(refs.label[arg])
            elif name in ("label",):
                _, i = group(s, i)
            elif name in ("protect", "hfill", "centering", "footnotesize", "scriptsize", "small"):
                pass
            elif name == "ttfamily":
                flush()
                fmt = dict(fmt, mono=True)
            elif name == ",":
                buf.append("\u2009")
            elif name == "quad":
                buf.append("\u2003")
            elif name == "ldots":
                buf.append("…")
            elif len(name) == 1 and name in "%&_#{}":
                buf.append(name)
            elif name == "'":
                arg = s[i]
                if arg == "{":
                    arg, i = group(s, i)
                else:
                    i += 1
                buf.append({"e": "é", "a": "á", "o": "ó"}[arg])
            elif name in MATH_SYM:
                buf.append(MATH_SYM[name])
            else:
                raise ValueError(f"unhandled \\{name} in: {s[max(0, i - 60):i + 20]}")
        elif c == "$":
            j = s.index("$", i + 1)
            flush()
            out.extend(math_runs(s[i + 1:j], fmt))
            i = j + 1
        elif c == "{":
            arg, i = group(s, i)
            flush()
            out.extend(runs(arg, refs, fmt))
        elif c == "}":
            i += 1
        elif c == "~":
            buf.append("\u00a0")
            i += 1
        elif s.startswith("---", i):
            buf.append("—")
            i += 3
        elif s.startswith("--", i):
            buf.append("–")
            i += 2
        elif s.startswith("``", i):
            buf.append("“")
            i += 2
        elif s.startswith("''", i):
            buf.append("”")
            i += 2
        elif c == "'":
            buf.append("’")
            i += 1
        elif c in "\n\t":
            buf.append(" ")
            i += 1
        else:
            buf.append(c)
            i += 1
    flush()
    merged = []
    for t, f in out:
        t = re.sub(r" {2,}", " ", t)
        if merged and merged[-1][1] == f:
            merged[-1] = (merged[-1][0] + t, f)
        elif t:
            merged.append((t, f))
    return merged


# ---------------------------------------------------------------- XML builders
def rpr(f, size=None):
    x = ""
    if f.get("mono"):
        x += '<w:rFonts w:ascii="Courier New" w:hAnsi="Courier New" w:cs="Courier New"/>'
    if f.get("b"):
        x += "<w:b/>"
    if f.get("i"):
        x += "<w:i/>"
    if size:
        x += f'<w:sz w:val="{size}"/><w:szCs w:val="{size}"/>'
    if f.get("va"):
        x += f'<w:vertAlign w:val="{f["va"]}"/>'
    return f"<w:rPr>{x}</w:rPr>" if x else ""


def run_xml(rs, size=None):
    return "".join(f'<w:r>{rpr(f, size)}<w:t xml:space="preserve">{esc(t)}</w:t></w:r>' for t, f in rs)


def para(style, rs, extra_ppr="", size=None):
    return f'<w:p><w:pPr><w:pStyle w:val="{style}"/>{extra_ppr}</w:pPr>{run_xml(rs, size)}</w:p>'


def section_break(cols):
    c = '<w:cols w:num="2" w:space="400"/>' if cols == 2 else '<w:cols w:space="720"/>'
    return (f'<w:p><w:pPr><w:spacing w:before="0" w:after="0" w:line="14" w:lineRule="exact"/><w:sectPr>'
            f'<w:headerReference w:type="default" r:id="{RID_HEADER}"/><w:footerReference w:type="default" r:id="{RID_FOOTER}"/>'
            f'<w:type w:val="continuous"/><w:pgSz w:w="11520" w:h="15660" w:code="1"/>'
            f'<w:pgMar w:top="1300" w:right="740" w:bottom="1040" w:left="740" w:header="360" w:footer="640" w:gutter="0"/>'
            f'{c}<w:docGrid w:linePitch="360"/></w:sectPr></w:pPr></w:p>')


class Images:
    def __init__(self):
        self.items = []

    def add(self, path, width_twips):
        from PIL import Image
        rid = f"rIdImg{len(self.items) + 1}"
        name = f"fig{len(self.items) + 1}{path.suffix}"
        w, h = Image.open(path).size
        cx = width_twips * EMU_PER_TWIP
        cy = int(cx * h / w)
        self.items.append((rid, name, path))
        n = len(self.items)
        return (f'<w:r><w:drawing><wp:inline distT="0" distB="0" distL="0" distR="0"><wp:extent cx="{cx}" cy="{cy}"/>'
                f'<wp:docPr id="{100 + n}" name="Figure {n}"/><wp:cNvGraphicFramePr><a:graphicFrameLocks '
                f'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" noChangeAspect="1"/></wp:cNvGraphicFramePr>'
                f'<a:graphic xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"><a:graphicData '
                f'uri="http://schemas.openxmlformats.org/drawingml/2006/picture"><pic:pic '
                f'xmlns:pic="http://schemas.openxmlformats.org/drawingml/2006/picture"><pic:nvPicPr><pic:cNvPr id="0" '
                f'name="{name}"/><pic:cNvPicPr/></pic:nvPicPr><pic:blipFill><a:blip r:embed="{rid}"/><a:stretch>'
                f'<a:fillRect/></a:stretch></pic:blipFill><pic:spPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="{cx}" '
                f'cy="{cy}"/></a:xfrm><a:prstGeom prst="rect"><a:avLst/></a:prstGeom></pic:spPr></pic:pic>'
                f'</a:graphicData></a:graphic></wp:inline></w:drawing></w:r>')


def split_top(s, sep):
    parts, depth, cur, i = [], 0, [], 0
    while i < len(s):
        if s[i] == "{":
            depth += 1
        elif s[i] == "}":
            depth -= 1
        if depth == 0 and s.startswith(sep, i) and not (sep == "&" and i and s[i - 1] == "\\"):
            parts.append("".join(cur))
            cur = []
            i += len(sep)
            continue
        cur.append(s[i])
        i += 1
    parts.append("".join(cur))
    return parts


def table_xml(body, refs):
    """booktabs tabular body -> Word table at 8 pt with the template's horizontal rules."""
    body = re.sub(r"\\inputrows\{([^}]+)\}", lambda m: (HERE / m.group(1)).read_text(), body)
    body = re.sub(r"\\cmidrule(\([^)]*\))?\{[^}]*\}", "", body)
    rows, rule_before, header_end = [], False, None
    for seg in split_top(body, r"\\"):
        seg = seg.strip()
        rule = False
        for r in ("\\toprule", "\\midrule", "\\bottomrule"):
            if r in seg:
                if r == "\\midrule":
                    rule = True
                seg = seg.replace(r, "").strip()
        if rule and header_end is None:
            header_end = len(rows)
            rule = False
        if not seg:
            rule_before = rule_before or rule
            continue
        cells = []
        for c in split_top(seg, "&"):
            c = c.strip()
            m = re.match(r"\\multicolumn\{(\d+)\}\{(\w)\}\{(.*)\}$", c, re.S)
            cells.append((int(m.group(1)), m.group(2), m.group(3)) if m else (1, None, c))
        rows.append((cells, rule_before or rule))
        rule_before = False
    ncol = max(sum(n for n, _, _ in cells) for cells, _ in rows)
    lens, words = [1] * ncol, [1] * ncol
    for cells, _ in rows:
        k = 0
        for n, _, c in cells:
            if n == 1:
                rs = runs(c, refs)
                txt = "".join(t for t, _ in rs)
                wide = 1.5 if any(f.get("mono") for _, f in rs) else 1.0   # monospace is wider than Times
                lens[k] = max(lens[k], int(len(txt) * wide))
                words[k] = max([words[k]] + [int((len(w) + 1) * wide) for w in txt.split()])
            k += n
    # every column fits its longest word; long text columns get up to 24 characters before wrapping
    widths = [max(w, min(l, 24), 6) for w, l in zip(words, lens)]
    widths = [int(w * COL_W / sum(widths)) for w in widths]
    grid = "".join(f'<w:gridCol w:w="{w}"/>' for w in widths)
    xml = (f'<w:tbl><w:tblPr><w:tblW w:w="{sum(widths)}" w:type="dxa"/><w:jc w:val="center"/><w:tblBorders>'
           '<w:top w:val="double" w:sz="6" w:space="0" w:color="auto"/><w:bottom w:val="single" w:sz="6" w:space="0" w:color="auto"/>'
           '</w:tblBorders><w:tblLayout w:type="fixed"/><w:tblCellMar><w:left w:w="40" w:type="dxa"/><w:right w:w="40" w:type="dxa"/>'
           f'</w:tblCellMar></w:tblPr><w:tblGrid>{grid}</w:tblGrid>')
    for r, (cells, rule) in enumerate(rows):
        xml += "<w:tr><w:trPr><w:cantSplit/></w:trPr>"
        k = 0
        for n, align, c in cells:
            w = sum(widths[k:k + n])
            borders = ""
            if rule:
                borders += '<w:top w:val="single" w:sz="4" w:space="0" w:color="auto"/>'
            if header_end is not None and r == header_end - 1:
                borders += '<w:bottom w:val="single" w:sz="6" w:space="0" w:color="auto"/>'
            jc = "left" if (k == 0 and n == 1) or align == "l" else "center"
            span = f'<w:gridSpan w:val="{n}"/>' if n > 1 else ""
            xml += (f'<w:tc><w:tcPr><w:tcW w:w="{w}" w:type="dxa"/>{span}'
                    f'{"<w:tcBorders>" + borders + "</w:tcBorders>" if borders else ""}</w:tcPr>'
                    f'<w:p><w:pPr>{"<w:keepNext/>" if r < len(rows) - 1 else ""}<w:spacing w:before="0" w:after="0"/><w:jc w:val="{jc}"/></w:pPr>'
                    f'{run_xml(runs(c, refs), 16)}</w:p></w:tc>')
            k += n
        xml += "</w:tr>"
    return xml + "</w:tbl>"


# ---------------------------------------------------------------- document
def roman(n):
    return ["", "I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X", "XI", "XII"][n]


def number_labels(body, refs):
    """Number figures, tables and sections in source order, and citations by first use."""
    fig = tab = sec = sub = 0
    for m in re.finditer(r"\\begin\{(figure\*?|table)\}|\\section(\*?)\{|\\subsection\{|\\label\{([^}]+)\}|\\cite\{([^}]+)\}", body):
        if m.group(1):
            if m.group(1).startswith("figure"):
                fig += 1
                cur = str(fig)
            else:
                tab += 1
                cur = roman(tab)
        elif m.group(0).startswith("\\section"):
            if not m.group(2):
                sec += 1
                sub = 0
                cur = roman(sec)
        elif m.group(0).startswith("\\subsection"):
            sub += 1
            cur = f"{roman(sec)}-{'ABCDEFGHIJ'[sub - 1]}"
        elif m.group(3):
            refs.label[m.group(3)] = cur
        else:
            for k in m.group(4).split(","):
                refs.cite.setdefault(k.strip(), len(refs.cite) + 1)


class Numbering:
    """A fresh instance of the template's subsection list (A., B., ...) for every section."""
    def __init__(self, numbering_xml):
        self.xml = numbering_xml
        self.next_id = max(int(x) for x in re.findall(r'<w:num w:numId="(\d+)"', numbering_xml)) + 1
        self.added = []

    def new(self, abstract_id, start=1):
        nid = self.next_id
        self.next_id += 1
        self.added.append(f'<w:num w:numId="{nid}"><w:abstractNumId w:val="{abstract_id}"/>'
                          f'<w:lvlOverride w:ilvl="0"><w:startOverride w:val="{start}"/></w:lvlOverride></w:num>')
        return nid

    def bullet(self):
        aid = 900
        self.xml = self.xml.replace(
            '<w:num ', f'<w:abstractNum w:abstractNumId="{aid}"><w:multiLevelType w:val="singleLevel"/><w:lvl w:ilvl="0">'
            '<w:start w:val="1"/><w:numFmt w:val="bullet"/><w:lvlText w:val="•"/><w:lvlJc w:val="left"/>'
            '<w:pPr><w:ind w:left="360" w:hanging="200"/></w:pPr></w:lvl></w:abstractNum><w:num ', 1)
        return self.new(aid)

    def result(self):
        k = self.xml.rindex("</w:num>") + len("</w:num>")   # new lists go after the last <w:num>, before any cleanup element
        return self.xml[:k] + "".join(self.added) + self.xml[k:]


def build_body(tex, refs, imgs, numbering):
    end = tex.find(r"\section*{Acknowledgment}")
    body = tex[tex.index(r"\maketitle") + len(r"\maketitle"):end if end >= 0 else tex.index(r"\begin{thebibliography}")]
    number_labels(tex[tex.index(r"\maketitle"):], refs)
    h2_abstract = re.search(r'<w:num w:numId="40"[^>]*><w:abstractNumId w:val="(\d+)"', numbering.xml).group(1)
    bullet_id = numbering.bullet()
    out, after_heading, first_h1, h2_num = [], True, True, None

    def text_para(s):
        nonlocal after_heading
        s = s.strip()
        if not s:
            return
        out.append(para("PARA" if after_heading else "PARAIndent", runs(s, refs)))
        after_heading = False

    blocks = re.split(r"(\\section\*?\{[^}]*\}|\\subsection\{[^}]*\}|\\begin\{itemize\}.*?\\end\{itemize\}|"
                      r"\\begin\{figure\*?\}.*?\\end\{figure\*?\}|\\begin\{table\}.*?\\end\{table\})", body, flags=re.S)
    for b in blocks:
        if b.startswith("\\section"):
            star = b.startswith("\\section*")
            title = b[b.index("{") + 1:-1]
            if star:
                style = "H1"
            else:
                style = "H1ListNoSpace" if first_h1 else "H1ListSpace"
                first_h1 = False
                h2_num = numbering.new(h2_abstract)
            out.append(para(style, runs(title.upper(), refs)))
            after_heading = True
        elif b.startswith("\\subsection"):
            title = b[b.index("{") + 1:-1]
            out.append(para("H2Cont", runs(title.upper(), refs),
                            f'<w:numPr><w:ilvl w:val="0"/><w:numId w:val="{h2_num}"/></w:numPr>'))
            after_heading = True
        elif b.startswith("\\begin{itemize}"):
            items = re.split(r"\\item\s*", b[len("\\begin{itemize}"):-len("\\end{itemize}")])[1:]
            for it in items:
                out.append(para("PARA", runs(it.strip(), refs),
                                f'<w:numPr><w:ilvl w:val="0"/><w:numId w:val="{bullet_id}"/></w:numPr>'
                                '<w:ind w:left="360" w:hanging="200"/>'))
            after_heading = False
        elif b.startswith("\\begin{figure"):
            files = re.findall(r"\\includegraphics\[width=([0-9.]*)\\textwidth\]\{figures/([^}]+)\}", b)
            cap, _ = group(b, b.index("\\caption") + len("\\caption"))
            out.append(section_break(2))
            pics = ""
            for frac, f in files:
                src = FIG / f
                if src.suffix == ".pdf":
                    png = Path(tempfile.gettempdir()) / f"watf_{src.stem}"
                    subprocess.run(["pdftoppm", "-r", "300", "-png", "-singlefile", str(src), str(png)], check=True)
                    src = png.with_suffix(".png")
                pics += imgs.add(src, int(TEXT_W * float(frac or 1) * (0.985 if len(files) > 1 else 1)))
                if len(files) > 1:
                    pics += "<w:r><w:t xml:space=\"preserve\"> </w:t></w:r>"
            out.append(f'<w:p><w:pPr><w:pStyle w:val="FigureCaption"/><w:keepNext/><w:jc w:val="center"/></w:pPr>{pics}</w:p>')
            out.append(para("FigCaption", runs(cap, refs)))
            out.append(section_break(1))
        elif b.startswith("\\begin{table}"):
            cap, _ = group(b, b.index("\\caption") + len("\\caption"))
            label = re.search(r"\\label\{([^}]+)\}", b).group(1)
            k = b.index("\\begin{tabular}") + len("\\begin{tabular}")
            _, k = group(b, k)
            tab = b[k:b.index("\\end{tabular}")]
            out.append(para("TableTitle", [(f"TABLE {refs.label[label]}", {})], "<w:keepNext/>"))
            out.append(para("TableTitle", runs(cap, refs), "<w:keepNext/>"))
            out.append(table_xml(tab, refs))
            out.append('<w:p><w:pPr><w:pStyle w:val="PARA"/><w:spacing w:before="0" w:after="0"/></w:pPr></w:p>')
        else:
            for p in re.split(r"\n\s*\n", b):
                text_para(p)
    return "".join(out)


def build(template, out_docx):
    tex = TEX.read_text()
    refs, imgs = Refs(), Images()
    work = Path(tempfile.mkdtemp())
    with zipfile.ZipFile(template) as z:
        z.extractall(work)
    for p in work.rglob("*"):
        if p.is_symlink():
            p.unlink()
    W = work / "word"
    doc = (W / "document.xml").read_text(encoding="utf8")
    numbering = Numbering((W / "numbering.xml").read_text(encoding="utf8"))

    body_xml = build_body(tex, refs, imgs, numbering)

    # front matter: keep the template's paragraphs and their styles, replace the text
    title = re.search(r"\\title\{(.*?)\}\n", tex).group(1)
    abstract = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", tex, re.S).group(1).strip()
    keywords = re.search(r"\\begin\{keywords\}(.*?)\\end\{keywords\}", tex, re.S).group(1).strip()
    address = re.search(r"\\address\[1\]\{([^(]*?)\s*\(", tex).group(1)
    email = re.search(r"e-mail: ([^)]+)\)", tex).group(1)
    ack = ""
    if r"\section*{Acknowledgment}" in tex:
        ack = tex[tex.index(r"\section*{Acknowledgment}") + len(r"\section*{Acknowledgment}"):tex.index(r"\begin{thebibliography}")]
        ack = re.sub(r"(?m)^%.*\n", "", ack).strip()
    bio = re.search(r"\\begin\{IEEEbiographynophoto\}\{([^}]*)\}\n(?:%[^\n]*\n)?(.*?)\n\\end", tex, re.S)

    head = doc[:doc.index("<w:body>") + len("<w:body>")]
    rest = doc[len(head):]
    paras = re.findall(r"<w:p[ >].*?</w:p>", rest, re.S)
    front = paras[:12]
    sty = lambda p: re.search(r'<w:pStyle w:val="([^"]+)"', p).group(1)
    assert [sty(p) for p in front] == ["DOP", "DOI", "PaperTitle", "AU", "PINoSpace", "PINoSpace", "PI", "PI",
                                       "FootnoteText", "Abstract", "IT", "IT"], "unexpected template layout"
    ppr = lambda p: re.search(r"<w:pPr>.*?</w:pPr>", p, re.S).group(0)
    lab = '<w:r><w:rPr><w:rStyle w:val="H5CharChar"/></w:rPr><w:t>{}</w:t></w:r><w:r><w:t xml:space="preserve"> </w:t></w:r>'
    sup = '<w:r><w:rPr><w:vertAlign w:val="superscript"/></w:rPr><w:t>1</w:t></w:r>'
    fm = [front[0],
          f'<w:p>{ppr(front[1])}<w:r><w:t>Digital Object Identifier 10.1109/ACCESS.{YEAR}.Doi Number</w:t></w:r></w:p>',
          f'<w:p>{ppr(front[2])}{run_xml(runs(title, refs))}</w:p>',
          f'<w:p>{ppr(front[3])}<w:r><w:t>NITIN VISHNOI</w:t></w:r>{sup}</w:p>',
          f'<w:p>{ppr(front[6])}<w:r><w:rPr><w:vertAlign w:val="superscript"/></w:rPr><w:t>1</w:t></w:r>'
          f'<w:r><w:t>{esc(address)}</w:t></w:r></w:p>',
          f'<w:p>{ppr(front[7])}<w:r><w:t>Corresponding author: Nitin Vishnoi (e-mail: {esc(email)}).</w:t></w:r></w:p>',
          f'<w:p>{ppr(front[9])}{lab.format("ABSTRACT")}{run_xml(runs(abstract, refs))}</w:p>',
          f'<w:p>{ppr(front[10])}{lab.format("INDEX TERMS")}{run_xml(runs(keywords, refs))}</w:p>',
          front[11].replace('<w:headerReference w:type="default" r:id="rId9"/><w:footerReference w:type="default" r:id="rId10"/>',
                            f'<w:headerReference w:type="default" r:id="{RID_HEADER}"/><w:footerReference w:type="default" r:id="{RID_FOOTER}"/>'
                            '<w:headerReference w:type="first" r:id="rId9"/><w:footerReference w:type="first" r:id="rId10"/>')
                    .replace('<w:docGrid w:linePitch="360"/></w:sectPr>', '<w:titlePg/><w:docGrid w:linePitch="360"/></w:sectPr>', 1)]
    assert "titlePg" in fm[-1] and 'w:type="first"' in fm[-1]

    bib = re.findall(r"\\bibitem\{([^}]+)\}\s*(.*?)(?=\\bibitem|\\end\{thebibliography\})", tex, re.S)
    bib = sorted(bib, key=lambda kv: refs.cite[kv[0]])
    assert [refs.cite[k] for k, _ in bib] == list(range(1, len(bib) + 1)), "uncited or missing references"
    tail = para("H1", [("ACKNOWLEDGMENT", {})]) + para("PARA", runs(ack, refs)) if ack else ""
    tail += para("H1", [("REFERENCES", {})])
    tail += "".join(para("References", runs(t.strip(), refs)) for _, t in bib)
    tail += (f'<w:p><w:pPr><w:pStyle w:val="AUBios"/></w:pPr><w:r><w:rPr><w:b/></w:rPr><w:t xml:space="preserve">'
             f'{esc(bio.group(1).upper())} </w:t></w:r>{run_xml(runs(bio.group(2).strip(), refs))}</w:p>')

    final_sect = (f'<w:sectPr><w:headerReference w:type="default" r:id="{RID_HEADER}"/><w:footerReference w:type="default" '
                  f'r:id="{RID_FOOTER}"/><w:type w:val="continuous"/><w:pgSz w:w="11520" w:h="15660" w:code="1"/><w:pgMar '
                  'w:top="1300" w:right="740" w:bottom="1040" w:left="740" w:header="360" w:footer="640" w:gutter="0"/>'
                  '<w:cols w:num="2" w:space="400"/><w:docGrid w:linePitch="360"/></w:sectPr>')
    body = "".join(fm) + body_xml + tail
    (W / "document.xml").write_text(head + body + final_sect + "</w:body></w:document>", encoding="utf8")
    (W / "numbering.xml").write_text(numbering.result(), encoding="utf8")

    # running header, footers with the page number, and the year
    h2 = (W / "header2.xml").read_text(encoding="utf8")
    cut = h2.index("</w:drawing></w:r>") + len("</w:drawing></w:r>")
    text_rpr = re.search(r"<w:r\b[^>]*>(<w:rPr>.*?</w:rPr>)<w:t>Author Name", h2[cut:], re.S)
    text_rpr = text_rpr.group(1) if text_rpr else ""
    h2 = h2[:cut] + f'<w:r>{text_rpr}<w:tab/><w:t>{esc(HEADER_TEXT)}</w:t></w:r></w:p></w:hdr>'
    (W / "header2.xml").write_text(h2, encoding="utf8")
    f1 = (W / "footer1.xml").read_text(encoding="utf8").replace("VOLUME XX, 2017", f"VOLUME XX, {YEAR}")
    (W / "footer1.xml").write_text(f1, encoding="utf8")
    f2 = (W / "footer2.xml").read_text(encoding="utf8").replace("VOLUME XX, 2017", f"VOLUME XX, {YEAR}")
    f2 = f2.replace("<w:t>2</w:t>", '</w:r><w:r><w:fldChar w:fldCharType="begin"/></w:r><w:r><w:instrText xml:space="preserve"> PAGE </w:instrText>'
                    '</w:r><w:r><w:fldChar w:fldCharType="separate"/></w:r><w:r><w:t>2</w:t></w:r><w:r><w:fldChar w:fldCharType="end"/>', 1)
    (W / "footer2.xml").write_text(f2, encoding="utf8")

    # relationships: keep what the new document uses, add the figures, drop the template's sample media
    rels = (W / "_rels/document.xml.rels").read_text(encoding="utf8")
    keep = {"styles", "numbering", "settings", "webSettings", "footnotes", "endnotes", "fontTable", "theme", "customXml"}
    def keep_rel(m):
        r = m.group(0)
        rid = re.search(r'Id="(\w+)"', r).group(1)
        typ = re.search(r'relationships/(\w+)"', r).group(1)
        return r if typ in keep or rid in ("rId9", "rId10", RID_HEADER, RID_FOOTER) else ""
    rels = re.sub(r"<Relationship [^>]*/>", keep_rel, rels)
    media = W / "media"
    for f in media.iterdir():
        if f.name not in ("image1.jpeg", "image2.jpeg"):   # header logos
            f.unlink()
    shutil.rmtree(W / "embeddings", ignore_errors=True)
    for n in range(3, 9):
        (W / f"footer{n}.xml").unlink()
    ct = (work / "[Content_Types].xml").read_text(encoding="utf8")
    ct = re.sub(r'<Override PartName="/word/footer[3-8]\.xml"[^>]*/>', "", ct)
    for rid, name, path in imgs.items:
        shutil.copy(path, media / name)
        rels = rels.replace("</Relationships>", f'<Relationship Id="{rid}" Type="http://schemas.openxmlformats.org/'
                            f'officeDocument/2006/relationships/image" Target="media/{name}"/></Relationships>')
    if 'Extension="jpg"' not in ct:
        ct = ct.replace("<Default Extension=\"jpeg\"", '<Default Extension="jpg" ContentType="image/jpeg"/><Default Extension="jpeg"', 1)
    (W / "_rels/document.xml.rels").write_text(rels, encoding="utf8")
    (work / "[Content_Types].xml").write_text(ct, encoding="utf8")
    core = (work / "docProps/core.xml").read_text(encoding="utf8")
    core = re.sub(r"<dc:title>.*?</dc:title>", f"<dc:title>{esc(title)}</dc:title>", core)
    core = re.sub(r"<dc:creator>.*?</dc:creator>", "<dc:creator>Nitin Vishnoi</dc:creator>", core)
    core = re.sub(r"<cp:lastModifiedBy>.*?</cp:lastModifiedBy>", "<cp:lastModifiedBy>Nitin Vishnoi</cp:lastModifiedBy>", core)
    (work / "docProps/core.xml").write_text(core, encoding="utf8")

    out_docx = Path(out_docx)
    out_docx.unlink(missing_ok=True)
    with zipfile.ZipFile(out_docx, "w", zipfile.ZIP_DEFLATED) as z:
        z.write(work / "[Content_Types].xml", "[Content_Types].xml")
        for p in sorted(work.rglob("*")):
            if p.is_file() and p.name != "[Content_Types].xml":
                z.write(p, p.relative_to(work).as_posix())
    shutil.rmtree(work)
    print(f"wrote {out_docx}: {len(refs.cite)} references, {len(imgs.items)} images")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--template", default=str(HERE / "Access-Template-2024.docx"), help="IEEE Access Word template")
    ap.add_argument("--out", default=str(HERE / "watfnet_access.docx"))
    a = ap.parse_args()
    build(a.template, a.out)

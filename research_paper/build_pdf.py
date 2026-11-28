import re
import os
import html
import tempfile
import subprocess
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
md_path = BASE_DIR / 'Student_Performance_AI_Research_Paper.md'
html_path = BASE_DIR / 'Student_Performance_AI_Research_Paper.html'
pdf_path = BASE_DIR / 'Student_Performance_AI_Research_Paper.pdf'

md_text = md_path.read_text(encoding='utf-8')
lines = md_text.splitlines()

def latex_to_html(expr, display=False):
    expr = expr.strip()
    expr = expr.replace(r'\_', '_')
    expr = expr.replace(r'\%', '%')
    expr = expr.replace(r'\|', '&#8214;')
    expr = expr.replace('--', '&ndash;')
    expr = expr.replace(r'\,', ' ')
    expr = expr.replace(r'\qquad', '&nbsp;&nbsp;&nbsp;&nbsp;')
    expr = expr.replace(r'\quad', '&nbsp;&nbsp;')

    # Handle \left / \right and \top BEFORE \le / \to!
    expr = expr.replace(r'\left(', '(').replace(r'\right)', ')')
    expr = expr.replace(r'\left[', '[').replace(r'\right]', ']')
    expr = expr.replace(r'\top', '<sup>T</sup>')
    expr = expr.replace(r'\min_', 'min_')

    # Handle nested \frac and \sqrt cleanly (replace full \sqrt{\frac...} BEFORE \frac{1}{n}!)
    expr = expr.replace(r'\sqrt{\frac{1}{n} \sum_{i=1}^n (y_i - \hat{y}_i)^2}',
                        '&radic;[(1/n) &Sigma;<sub>i=1</sub><sup>n</sup> (y<sub>i</sub> &minus; y&#770;<sub>i</sub>)<sup>2</sup>]')
    expr = expr.replace(r'\frac{1}{n}', '1/n').replace(r'\frac{1}{B}', '1/B').replace(r'\frac{1}{2}', '1/2')
    expr = expr.replace(r'\frac{\sum_{i=1}^n (y_i - \hat{y}_i)^2}{\sum_{i=1}^n (y_i - \bar{y})^2}',
                        '[&Sigma;<sub>i=1</sub><sup>n</sup> (y<sub>i</sub> &minus; y&#770;<sub>i</sub>)<sup>2</sup>] / [&Sigma;<sub>i=1</sub><sup>n</sup> (y<sub>i</sub> &minus; y&#772;)<sup>2</sup>]')
    expr = expr.replace(r'\sqrt{\pi/2}', '&radic;(&pi;/2)')
    expr = re.sub(r'\\frac\{([^{}]+)\}\{([^{}]+)\}', r'(\1)/(\2)', expr)
    expr = re.sub(r'\\sqrt\{([^{}]+)\}', r'&radic;(\1)', expr)
    # Unwrap \text{...}
    expr = re.sub(r'\\text\{([^{}]+)\}', r'\1', expr)
    # Handle \tilde{...}, \hat{...}, \bar{...}
    expr = expr.replace(r'\tilde{\mathbf{Z}}', '<b>Z&#771;</b>')
    expr = expr.replace(r'\tilde{\mathbf{y}}', '<b>y&#771;</b>')
    expr = expr.replace(r'\tilde{y}', 'y&#771;')
    expr = expr.replace(r'\hat{\boldsymbol{\beta}}', '<b>&beta;&#770;</b>')
    expr = expr.replace(r'\hat{y}', 'y&#770;')
    expr = expr.replace(r'\bar{y}', 'y&#772;')
    expr = expr.replace(r'\boldsymbol{\beta}', '<b>&beta;</b>')
    expr = re.sub(r'\\mathbf\{([^{}]+)\}', r'<b>\1</b>', expr)
    expr = re.sub(r'\\mathcal\{([^{}]+)\}', r'\1', expr)

    replacements = [
        (r'\mathbb{E}', 'E'), (r'\mathbb{R}', '&#8477;'), (r'\mathbb{I}', '&#120128;'),
        (r'\ell_2', 'L<sub>2</sub>'), (r'\ell', 'L'),
        (r'\alpha', '&alpha;'), (r'\beta', '&beta;'), (r'\gamma', '&gamma;'),
        (r'\lambda', '&lambda;'), (r'\nu', '&nu;'), (r'\theta', '&theta;'),
        (r'\phi', '&phi;'), (r'\Phi', '&Phi;'), (r'\sigma', '&sigma;'),
        (r'\mu', '&mu;'), (r'\Delta', '&Delta;'), (r'\pi', '&pi;'),
        (r'\ge', '&ge;'), (r'\le', '&le;'), (r'\neq', '&ne;'),
        (r'\approx', '&approx;'), (r'\times', '&times;'), (r'\pm', '&plusmn;'),
        (r'\cdot', '&middot;'), (r'\to', '&rarr;'), (r'\in', '&isin;'),
        (r'\sum', '&Sigma;'), (r'\succ', '&succ;'),
        (r'\dots', '&hellip;'),
        (r'\{', '{'), (r'\}', '}'),
    ]
    for old, new in replacements:
        expr = expr.replace(old, new)

    # Subscripts and superscripts (careful not to break existing HTML tags)
    expr = re.sub(r'_\{([^{}]+)\}', r'<sub>\1</sub>', expr)
    expr = re.sub(r'_([A-Za-z0-9])', r'<sub>\1</sub>', expr)
    expr = re.sub(r'\^\{([^{}]+)\}', r'<sup>\1</sup>', expr)
    expr = re.sub(r'\^([A-Za-z0-9*])', r'<sup>\1</sup>', expr)
    # Clean remaining bare LaTeX braces
    expr = expr.replace('{', '').replace('}', '')
    if display:
        return f'<div class="display-math">{expr}</div>'
    return f'<span class="math">{expr}</span>'

def format_inline(text):
    text = text.replace('@@PIPE@@', '|')
    code_spans = []
    def save_code(m):
        code_spans.append(f"<code>{html.escape(m.group(1))}</code>")
        return f"@@CODE{len(code_spans)-1}@@"
    text = re.sub(r'`([^`]+)`', save_code, text)

    math_spans = []
    def save_math(m):
        math_spans.append(latex_to_html(m.group(1), display=False))
        return f"@@MATH{len(math_spans)-1}@@"
    text = re.sub(r'\$([^$]+)\$', save_math, text)

    text = html.escape(text)
    text = re.sub(r'\*\*([^*]+)\*\*', r'<strong>\1</strong>', text)
    text = re.sub(r'\*([^*]+)\*', r'<em>\1</em>', text)
    text = text.replace('&lt;br&gt;', '<br>')

    for idx, ms in enumerate(math_spans):
        text = text.replace(f"@@MATH{idx}@@", ms)
    for idx, cs in enumerate(code_spans):
        text = text.replace(f"@@CODE{idx}@@", cs)
    return text

def split_table_row(row_str):
    # Protect | inside $...$ and `...` before splitting on Markdown column delimiter |
    def protect_pipes(m):
        return m.group(0).replace('|', '@@PIPE@@')
    protected = re.sub(r'\$[^$]+\$|`[^`]+`', protect_pipes, row_str.strip())
    protected = protected.strip('|')
    return [c.strip() for c in protected.split('|')]

body_parts = []
i = 0
n = len(lines)
first_title_done = False

while i < n:
    line = lines[i].rstrip()
    if not line.strip():
        i += 1
        continue
    if line.strip() == '---':
        body_parts.append('<hr class="section-rule">')
        i += 1
        continue
    if line.startswith('# ') and not first_title_done:
        first_title_done = True
        title_txt = format_inline(line[2:].strip())
        i += 1
        meta_lines = []
        while i < n and lines[i].strip() != '---':
            if lines[i].strip():
                meta_lines.append(format_inline(lines[i].strip()))
            i += 1
        body_parts.append(f'<header class="paper-header"><h1>{title_txt}</h1><div class="author-block">{"<br>".join(meta_lines)}</div></header>')
        continue
    if line.startswith('## '):
        body_parts.append(f'<h2>{format_inline(line[3:].strip())}</h2>')
        i += 1
        continue
    if line.startswith('### '):
        body_parts.append(f'<h3>{format_inline(line[4:].strip())}</h3>')
        i += 1
        continue
    if line.startswith('#### '):
        body_parts.append(f'<h4>{format_inline(line[5:].strip())}</h4>')
        i += 1
        continue
    if line.strip().startswith('$$') and line.strip().endswith('$$'):
        body_parts.append(latex_to_html(line.strip()[2:-2], display=True))
        i += 1
        continue
    img_m = re.match(r'^!\[([^\]]*)\]\(([^)]+)\)$', line.strip())
    if img_m:
        alt, src = img_m.group(1), img_m.group(2)
        caption = ''
        if i + 1 < n and lines[i+1].strip().startswith('*Figure'):
            caption = format_inline(lines[i+1].strip().strip('*'))
            i += 1
        body_parts.append(f'<figure><img src="{src}" alt="{html.escape(alt)}"><figcaption>{caption}</figcaption></figure>')
        i += 1
        continue
    if line.strip().startswith('|') and i + 1 < n and re.match(r'^\|[\s:|-]+\|$', lines[i+1].strip()):
        headers = split_table_row(line)
        aligns = []
        for c in lines[i+1].strip().strip('|').split('|'):
            c = c.strip()
            if c.startswith(':') and c.endswith(':'): aligns.append('center')
            elif c.endswith(':'): aligns.append('right')
            else: aligns.append('left')
        i += 2
        rows = []
        while i < n and lines[i].strip().startswith('|'):
            rows.append(split_table_row(lines[i]))
            i += 1
        caption = ''
        if i < n and lines[i].strip().startswith('*Table'):
            caption = format_inline(lines[i].strip().strip('*'))
            i += 1
        elif i + 1 < n and not lines[i].strip() and lines[i+1].strip().startswith('*Table'):
            caption = format_inline(lines[i+1].strip().strip('*'))
            i += 2
        th_html = ''.join(f'<th style="text-align:{aligns[idx] if idx < len(aligns) else "left"}">{format_inline(h)}</th>' for idx, h in enumerate(headers))
        tr_html = ''
        for r in rows:
            tds = ''.join(f'<td style="text-align:{aligns[idx] if idx < len(aligns) else "left"}">{format_inline(c)}</td>' for idx, c in enumerate(r))
            tr_html += f'<tr>{tds}</tr>'
        cap_html = f'<div class="table-caption">{caption}</div>' if caption else ''
        body_parts.append(f'<div class="table-wrap"><table><thead><tr>{th_html}</tr></thead><tbody>{tr_html}</tbody></table>{cap_html}</div>')
        continue
    if re.match(r'^[-*]\s+', line.strip()):
        items = []
        while i < n and re.match(r'^[-*]\s+', lines[i].strip()):
            items.append(f'<li>{format_inline(re.sub(r"^[-*]\s+", "", lines[i].strip()))}</li>')
            i += 1
        body_parts.append('<ul>' + ''.join(items) + '</ul>')
        continue
    if re.match(r'^\d+\.\s+', line.strip()):
        items = []
        while True:
            # Allow single blank lines between numbered items of the same list
            while i < n and not lines[i].strip():
                if i + 1 < n and re.match(r'^\d+\.\s+', lines[i+1].strip()):
                    i += 1
                    break
                else:
                    break
            if i >= n or not re.match(r'^\d+\.\s+', lines[i].strip()):
                break
            num_m = re.match(r'^(\d+)\.\s+(.*)$', lines[i].strip())
            num_val = num_m.group(1)
            item_txt = num_m.group(2)
            i += 1
            sub_bullets = []
            extra_paras = []
            while i < n and (lines[i].startswith('   ') or lines[i].startswith('\t')) and lines[i].strip():
                st = lines[i].strip()
                if st.startswith('- '):
                    sub_bullets.append(f'<li>{format_inline(st[2:])}</li>')
                else:
                    extra_paras.append(format_inline(st))
                i += 1
            extra_html = ('<br>' + '<br>'.join(extra_paras)) if extra_paras else ''
            sub_html = ('<ul>' + ''.join(sub_bullets) + '</ul>') if sub_bullets else ''
            items.append(f'<li value="{num_val}">{format_inline(item_txt)}{extra_html}{sub_html}</li>')
        body_parts.append('<ol>' + ''.join(items) + '</ol>')
        continue
    para_lines = [line.strip()]
    i += 1
    while i < n and lines[i].strip() and not lines[i].startswith('#') and not lines[i].strip().startswith('|') and not lines[i].strip().startswith('$$') and not re.match(r'^[-*]\s+', lines[i].strip()) and not re.match(r'^\d+\.\s+', lines[i].strip()) and lines[i].strip() != '---' and not lines[i].strip().startswith('!['):
        para_lines.append(lines[i].strip())
        i += 1
    p_txt = ' '.join(para_lines)
    if p_txt.startswith('*Table ') or p_txt.startswith('*Figure ') or p_txt.startswith('*Note:'):
        body_parts.append(f'<p class="caption-note">{format_inline(p_txt)}</p>')
    else:
        body_parts.append(f'<p>{format_inline(p_txt)}</p>')

html_doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>Student Performance AI — Research Paper</title>
<style>
@page {{
    size: A4;
    margin: 22mm 20mm 22mm 20mm;
}}
body {{
    font-family: "Georgia", "Times New Roman", serif;
    font-size: 10.5pt;
    line-height: 1.5;
    color: #111827;
    max-width: 100%;
    margin: 0 auto;
    text-align: justify;
}}
.paper-header {{
    text-align: center;
    margin-bottom: 18px;
    padding-bottom: 14px;
    border-bottom: 2px solid #1e3a8a;
}}
.paper-header h1 {{
    font-family: "Segoe UI", "Calibri", sans-serif;
    font-size: 17pt;
    line-height: 1.25;
    color: #0f172a;
    margin: 0 0 10px 0;
    text-align: center;
}}
.author-block {{
    font-size: 10pt;
    color: #334155;
    line-height: 1.45;
    text-align: center;
}}
h2 {{
    font-family: "Segoe UI", "Calibri", sans-serif;
    font-size: 13pt;
    color: #1e3a8a;
    border-bottom: 1px solid #cbd5e1;
    padding-bottom: 3px;
    margin-top: 20px;
    margin-bottom: 8px;
    page-break-after: avoid;
    text-align: left;
}}
h3 {{
    font-family: "Segoe UI", "Calibri", sans-serif;
    font-size: 11pt;
    color: #1e293b;
    margin-top: 14px;
    margin-bottom: 6px;
    page-break-after: avoid;
    text-align: left;
}}
h4 {{
    font-family: "Segoe UI", "Calibri", sans-serif;
    font-size: 10.2pt;
    color: #334155;
    margin-top: 10px;
    margin-bottom: 4px;
    page-break-after: avoid;
    text-align: left;
}}
p {{ margin: 0 0 8px 0; }}
ul, ol {{ margin: 4px 0 10px 0; padding-left: 22px; }}
li {{ margin-bottom: 4px; }}
code {{
    font-family: "Consolas", "Courier New", monospace;
    font-size: 8.8pt;
    background: #f1f5f9;
    padding: 1px 4px;
    border-radius: 3px;
    color: #0f172a;
}}
.math {{ font-family: "Cambria Math", "Georgia", serif; font-style: italic; }}
.display-math {{
    font-family: "Cambria Math", "Georgia", serif;
    font-size: 10.5pt;
    text-align: center;
    background: #f8fafc;
    border-left: 3px solid #2563eb;
    padding: 8px 12px;
    margin: 10px 18px;
    page-break-inside: avoid;
}}
figure {{ margin: 14px 0; text-align: center; page-break-inside: avoid; }}
figure img {{ max-width: 96%; max-height: 440px; border: 1px solid #e2e8f0; border-radius: 4px; }}
figcaption, .table-caption, .caption-note {{
    font-size: 8.8pt; color: #475569; margin-top: 5px; text-align: left; font-style: italic;
}}
.table-wrap {{ margin: 12px 0; page-break-inside: avoid; }}
table {{ width: 100%; border-collapse: collapse; font-size: 8.5pt; line-height: 1.3; text-align: left; }}
th {{ background: #1e3a8a; color: #ffffff; font-family: "Segoe UI", "Calibri", sans-serif; font-weight: 600; padding: 5px 6px; border: 1px solid #1e3a8a; }}
td {{ padding: 4px 6px; border: 1px solid #cbd5e1; vertical-align: top; }}
tbody tr:nth-child(even) {{ background: #f8fafc; }}
hr.section-rule {{ border: none; border-top: 1px solid #e2e8f0; margin: 12px 0; }}
</style>
</head>
<body>
{''.join(body_parts)}
</body>
</html>
"""

html_path.write_text(html_doc, encoding='utf-8')
print('Wrote HTML:', html_path)

browsers = [
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
]
browser = next((b for b in browsers if os.path.exists(b)), None)
if not browser:
    raise RuntimeError("Neither Chrome nor Edge found.")

with tempfile.TemporaryDirectory() as tmpdir:
    cmd = [
        browser,
        '--headless=new',
        '--disable-gpu',
        '--no-sandbox',
        f'--user-data-dir={tmpdir}',
        '--no-pdf-header-footer',
        f'--print-to-pdf={pdf_path}',
        html_path.as_uri()
    ]
    subprocess.run(cmd, check=True, timeout=30)

pdf_bytes = pdf_path.read_bytes()
page_matches = re.findall(rb'/Type\s*/Page\b(?!s)', pdf_bytes)
print('PDF written:', pdf_path, 'Size:', len(pdf_bytes), 'bytes')
print('PDF Page Count:', len(page_matches))
print('Markdown Word Count:', len(md_text.split()))

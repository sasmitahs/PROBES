"""Render the single n=10000p table, retaining printed TMLR entries."""

import csv
from decimal import Decimal
import json
from pathlib import Path
import re
import subprocess

import pymupdf

import run
from report import format_mse

ROOT = Path(__file__).resolve().parent
TMLR = ROOT.parent / 'probes_popets_revision_20261102/reference_sources/tmlr.tex'
OUTPUT = ROOT / 'output'
DIMENSIONS = run.DIMENSIONS
HISTORICAL = ('Ada-P', 'S-P', 'AdaSSP', 'DPrivLib', 'BinAgg')


def historical_rows(text):
    section = text.split('\\label{tab:synthetic_iid_combined}', 1)[1].split('\\bottomrule', 1)[0]
    found = {}
    dimension = None
    lines = []
    for line in section.splitlines():
        if line.strip().isdigit():
            dimension = int(line.strip())
            lines = []
            continue
        if dimension is None:
            continue
        lines.append(line)
        if '\\\\' not in line:
            continue
        if dimension not in DIMENSIONS:
            dimension = None
            continue
        fields = ' '.join(lines).split('&')[1:]
        if len(fields) != 15 or dimension in found:
            raise ValueError(f'Unexpected TMLR row shape for p={dimension}')
        values = []
        for token in fields[10:]:
            cleaned = re.sub(r'\\(?:best|second)\{([^}]*)\}', r'\1', token)
            cleaned = cleaned.replace('{', '').replace('}', '').replace('\\', '').strip()
            if cleaned != '---':
                float(cleaned)
            values.append(cleaned)
        found[dimension] = dict(zip(HISTORICAL, values))
        dimension = None
    if set(found) != set(DIMENSIONS):
        raise ValueError(f'TMLR dimension mismatch: {set(found)}')
    return found


def new_rows(path):
    with path.open(newline='') as stream:
        records = list(csv.DictReader(stream))
    selected = {(int(row['p']), row['method']): row for row in records
                if int(row['multiplier']) == 10000 and int(row['p']) in DIMENSIONS}
    if len(selected) != len(DIMENSIONS) * len(run.METHODS):
        raise ValueError('Incomplete new-run method grid')
    for dimension in DIMENSIONS:
        for method in run.METHODS:
            row = selected[dimension, method]
            expected = 0 if method == 'Ada-P' and dimension > 12 else run.REPEATS
            if int(row['successes']) != expected or int(row['failures']) != 0:
                raise ValueError(f'Incomplete new-run cell: {dimension} {method}')
    return selected


def combined(historical, new):
    rows = []
    for dimension in DIMENSIONS:
        cells = []
        for method in run.METHODS:
            if dimension == 12 and method == 'Ada-P':
                cells.append(dict(value='---', source='unavailable'))
                continue
            prior = historical[dimension].get(method)
            if prior is not None and prior != '---':
                cells.append(dict(value=prior, source='TMLR'))
            else:
                value = new[dimension, method]['mean_mse']
                cells.append(dict(value=format_mse(float(value)) if value else '---',
                                  source='new' if value else 'unavailable'))
        rows.append(dict(p=dimension, cells=cells))
    return rows


def render(rows, path):
    headings = ('Ada-P', 'S-P', 'DPrivLib', 'BinAgg', 'AdaSSP',
                'Chen', 'Naive-L', 'Naive-G')
    assert tuple(run.METHODS) == ('OLS',) + headings
    lines = []
    for row in rows:
        values = [cell['value'] for cell in row['cells']]
        distinct = sorted({Decimal(value) for value in values[1:] if value != '---'})
        assert len(distinct) >= 2
        ranked = [values[0]]
        for value in values[1:]:
            if value != '---' and Decimal(value) == distinct[0]:
                ranked.append(r'\textbf{' + value + '}')
            elif value != '---' and Decimal(value) == distinct[1]:
                ranked.append(r'\underline{' + value + '}')
            else:
                ranked.append(value)
        lines.append(' & '.join([str(row['p'])] + ranked) + r' \\')
    tex = path.with_suffix('.tex')
    tex.write_text(r'''\documentclass[10pt]{article}
\usepackage[paperwidth=11in,paperheight=8.5in,margin=0.4in]{geometry}
\usepackage{booktabs,graphicx,xcolor}
\pagestyle{empty}
\setlength{\parindent}{0pt}
\begin{document}
\color{black}
\centering\fontsize{9}{11}\selectfont\setlength{\tabcolsep}{19pt}
\renewcommand{\arraystretch}{1.1}
\resizebox{\textwidth}{!}{\begin{tabular}{@{}rr|rrrrrrrr@{}}
''' + chr(92) + r'''toprule
 & & \multicolumn{8}{c}{$\varepsilon=1$} \\
\cmidrule(lr){3-10}
$p$ & OLS & Ada-P & S-P & DPrivLib & BinAgg & AdaSSP & Chen & Naive-L & Naive-G \\
\midrule
''' + '\n'.join(lines) + '\n' + r'''\bottomrule
\end{tabular}}
\end{document}
''')
    subprocess.run(['pdflatex', '-interaction=nonstopmode', '-halt-on-error', tex.name],
                   cwd=tex.parent, capture_output=True, check=True)
    with pymupdf.open(tex.with_suffix('.pdf')) as document:
        assert len(document) == 1
        page = document[0]
        bounds = pymupdf.Rect()
        for word in page.get_text('words'):
            bounds |= pymupdf.Rect(word[:4])
        for drawing in page.get_drawings():
            rect = drawing['rect']
            bounds = pymupdf.Rect(min(bounds.x0, rect.x0), min(bounds.y0, rect.y0),
                                  max(bounds.x1, rect.x1), max(bounds.y1, rect.y1))
        bounds += (-3, -3, 3, 3)
        assert page.rect.contains(bounds)
        page.get_pixmap(matrix=pymupdf.Matrix(300/72, 300/72),
                        clip=bounds, alpha=False).save(path)


def main():
    audit = json.loads((OUTPUT / 'audit.json').read_text())
    if audit['status'] != 'passed' or audit['protocol'] != run.checked_protocol():
        raise ValueError('New run not audited against current protocol')
    historical = historical_rows(TMLR.read_text())
    rows = combined(historical, new_rows(OUTPUT / 'summary.csv'))
    (OUTPUT / 'iid_10000_sources.json').write_text(json.dumps(rows, indent=2) + '\n')
    render(rows, OUTPUT / 'iid_10000_tmlr.png')
    print('Rendered six n=10000p rows; TMLR cells preserved at source precision')


if __name__ == '__main__':
    main()
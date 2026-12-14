"""Gera `.github/badges/coverage.svg` a partir de `coverage.xml` (saída de `pytest --cov`),
sem dependências externas (só stdlib) — o pacote `coverage-badge` do PyPI depende de
`pkg_resources`, removido do `setuptools` recente, então optou-se por um gerador próprio em
vez de pinar uma versão antiga só por causa disso.

Uso: `python .github/scripts/generate_coverage_badge.py coverage.xml .github/badges/coverage.svg`
"""
import sys
import xml.etree.ElementTree as ET

TEMPLATE = """<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="20" role="img" aria-label="coverage: {pct_label}">
  <linearGradient id="s" x2="0" y2="100%">
    <stop offset="0" stop-color="#bbb" stop-opacity=".1"/>
    <stop offset="1" stop-opacity=".1"/>
  </linearGradient>
  <clipPath id="r">
    <rect width="{width}" height="20" rx="3" fill="#fff"/>
  </clipPath>
  <g clip-path="url(#r)">
    <rect width="{label_width}" height="20" fill="#555"/>
    <rect x="{label_width}" width="{value_width}" height="20" fill="{color}"/>
    <rect width="{width}" height="20" fill="url(#s)"/>
  </g>
  <g fill="#fff" text-anchor="middle" font-family="Verdana,Geneva,DejaVu Sans,sans-serif" font-size="11">
    <text x="{label_x}" y="14">coverage</text>
    <text x="{value_x}" y="14">{pct_label}</text>
  </g>
</svg>
"""


def cor_para(pct):
    if pct < 50:
        return "#e05d44"
    if pct < 80:
        return "#dfb317"
    return "#4c1"


def gerar_svg(pct):
    pct_label = f"{pct:.1f}%"
    label_width = 61
    value_width = 7 * len(pct_label) + 10
    width = label_width + value_width
    return TEMPLATE.format(
        width=width,
        label_width=label_width,
        value_width=value_width,
        label_x=label_width // 2,
        value_x=label_width + value_width // 2,
        color=cor_para(pct),
        pct_label=pct_label,
    )


def main():
    coverage_xml, out_svg = sys.argv[1], sys.argv[2]
    root = ET.parse(coverage_xml).getroot()
    pct = float(root.attrib["line-rate"]) * 100
    with open(out_svg, "w", encoding="utf-8") as f:
        f.write(gerar_svg(pct))
    print(f"Badge de cobertura gerado em {out_svg}: {pct:.1f}%")


if __name__ == "__main__":
    main()

"""Shared Matplotlib export helpers for editable vector figures."""
from __future__ import annotations

from pathlib import Path

import matplotlib as mpl


def configure_editable_pdf_fonts() -> None:
    """Embed text as editable TrueType (PDF font type 42)."""
    mpl.rcParams.update({
        'pdf.fonttype': 42,
        'ps.fonttype': 42,
        'svg.fonttype': 'none',
    })


def save_png_pdf(
        figure, path: Path, *, dpi: int, bbox_inches: str = 'tight',
        mode: int = 0o644) -> tuple[Path, Path]:
    """Save matching raster preview and editable-font vector PDF."""
    path = Path(path)
    png_path = path.with_suffix('.png')
    pdf_path = path.with_suffix('.pdf')
    png_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(png_path, dpi=dpi, bbox_inches=bbox_inches)
    figure.savefig(pdf_path, bbox_inches=bbox_inches)
    png_path.chmod(mode)
    pdf_path.chmod(mode)
    return png_path, pdf_path

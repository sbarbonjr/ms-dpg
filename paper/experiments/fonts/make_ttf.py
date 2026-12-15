"""Convert Latin Modern Roman (CFF/OTF) to TrueType outlines for matplotlib Type 42 embedding."""
from pathlib import Path

from fontTools.pens.cu2quPen import Cu2QuPen
from fontTools.pens.ttGlyphPen import TTGlyphPen
from fontTools.ttLib import TTFont, newTable

SRC = Path("/usr/share/texmf/fonts/opentype/public/lm")
OUT = Path(__file__).resolve().parent


def otf_to_ttf(src: Path, dst: Path) -> None:
    font = TTFont(src)
    glyph_set = font.getGlyphSet()
    glyf, glyphs = newTable("glyf"), {}
    for name in font.getGlyphOrder():
        pen = TTGlyphPen(glyph_set)
        glyph_set[name].draw(Cu2QuPen(pen, max_err=1.0, reverse_direction=True))
        glyphs[name] = pen.glyph()
    glyf.glyphOrder, glyf.glyphs = font.getGlyphOrder(), glyphs
    font["glyf"] = glyf
    font["loca"] = newTable("loca")
    maxp = font["maxp"]
    maxp.tableVersion = 0x00010000
    for attr in ("maxZones", "maxTwilightPoints", "maxStorage", "maxFunctionDefs", "maxInstructionDefs",
                 "maxStackElements", "maxSizeOfInstructions", "maxComponentElements"):
        setattr(maxp, attr, 0 if attr != "maxZones" else 1)
    maxp.maxComponentDepth = 0
    for attr in ("maxPoints", "maxContours", "maxCompositePoints", "maxCompositeContours"):
        setattr(maxp, attr, 0)
    head = font["head"]
    head.indexToLocFormat, head.glyphDataFormat = 0, 0
    del font["CFF "]
    font.sfntVersion = "\x00\x01\x00\x00"
    font.save(dst)


if __name__ == "__main__":
    for name in ("lmroman10-regular", "lmroman10-bold", "lmroman10-italic"):
        otf_to_ttf(SRC / f"{name}.otf", OUT / f"{name}.ttf")
        print("wrote", name)

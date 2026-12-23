"""Convert the Inter fonts of TeX Live (CFF outlines) to TrueType so that matplotlib embeds them correctly."""
from pathlib import Path

from fontTools.pens.cu2quPen import Cu2QuPen
from fontTools.pens.ttGlyphPen import TTGlyphPen
from fontTools.ttLib import TTFont, newTable

from common import RAW

SOURCE = Path("/mnt/modules/easybuild/software/texlive/20230313-GCC-13.2.0/texmf-dist/fonts/opentype/public/inter")
(RAW / "fonts").mkdir(exist_ok=True)
for name in ("Inter-Regular", "Inter-Bold", "Inter-Italic"):
    font = TTFont(SOURCE / f"{name}.otf")
    order, glyphs, quadratic = font.getGlyphOrder(), font.getGlyphSet(), {}
    for glyph in order:
        pen = TTGlyphPen(glyphs)
        glyphs[glyph].draw(Cu2QuPen(pen, 1.0, reverse_direction=True))
        quadratic[glyph] = pen.glyph()
    font["loca"], font["glyf"] = newTable("loca"), newTable("glyf")
    font["glyf"].glyphOrder, font["glyf"].glyphs = order, quadratic
    font["hmtx"].metrics = {g: (w, getattr(quadratic[g], "xMin", 0) if quadratic[g].numberOfContours else 0) for g, (w, _) in font["hmtx"].metrics.items()}
    maxp = font["maxp"]
    maxp.tableVersion = 0x00010000
    for field in ("maxZones", "maxTwilightPoints", "maxStorage", "maxFunctionDefs", "maxInstructionDefs", "maxStackElements", "maxSizeOfInstructions", "maxComponentElements"):
        setattr(maxp, field, 1 if field == "maxZones" else 0)
    font["post"].formatType, font["post"].extraNames, font["post"].mapping, font["post"].glyphOrder = 2.0, [], {}, order
    for table in ("CFF ", "VORG", "DSIG"):
        if table in font:
            del font[table]
    font.sfntVersion = "\000\001\000\000"
    font.save(RAW / "fonts" / f"{name}.ttf")
    print(name, len(order))

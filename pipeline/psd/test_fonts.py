import os, shutil, tempfile, unittest

import fonts


def tiny_font(path, family):
    """A font with one glyph, named `family` (fontTools' FontBuilder)."""
    from fontTools.fontBuilder import FontBuilder
    from fontTools.pens.ttGlyphPen import TTGlyphPen
    fb = FontBuilder(1000, isTTF=True)
    fb.setupGlyphOrder(['.notdef'])
    fb.setupCharacterMap({})
    fb.setupGlyf({'.notdef': TTGlyphPen(None).glyph()})
    fb.setupHorizontalMetrics({'.notdef': (500, 0)})
    fb.setupHorizontalHeader(ascent=800, descent=-200)
    fb.setupNameTable({'familyName': family, 'styleName': 'Regular'})
    fb.setupOS2(); fb.setupPost()
    fb.save(path)


class ScanFonts(unittest.TestCase):
    """A scan's own library: its manifest apart, with its files under fonts/.scan/<id>/, and the folder the server's
    renders of its works find fonts in (the common ones and the scan's)."""

    def setUp(self):
        self.root = tempfile.mkdtemp()
        os.makedirs(os.path.join(self.root, 'fuentes'))
        tiny_font(os.path.join(self.root, 'fuentes', 'Comun.ttf'), 'Comun Uno')
        os.makedirs(fonts.scan_dir(self.root, 7))
        tiny_font(os.path.join(fonts.scan_dir(self.root, 7), 'Propia.ttf'), 'Propia Siete')

    def tearDown(self):
        shutil.rmtree(self.root)

    def test_a_scans_fonts_stay_apart(self):
        fonts.refresh(self.root); fonts.manifest(self.root)
        self.assertEqual(fonts.scan_refresh(self.root, 7), 1)
        common = open(os.path.join(self.root, 'fuentes', 'manifest.txt')).read()
        own = open(os.path.join(fonts.scan_dir(self.root, 7), 'manifest.txt')).read()
        self.assertIn('Comun Uno | Regular | fonts/Comun.ttf', common)
        self.assertNotIn('Propia', common)
        self.assertIn('Propia Siete | Regular | fonts/.scan/7/Propia.ttf', own)
        self.assertTrue(own.rstrip().endswith('scan 7'))
        # (the renders of the scan's works: both libraries, through links that hold in the container too)
        d = os.path.join(self.root, '.xdg-scans', '7', 'fonts')
        found = sorted(f for _, _, fs in os.walk(d, followlinks=True) for f in fs if f.endswith('.ttf'))
        self.assertEqual(found, ['Comun.ttf', 'Propia.ttf'])
        self.assertFalse(os.path.isabs(os.readlink(os.path.join(d, 'scan'))))
        # (again: nothing changes)
        self.assertEqual(fonts.scan_refresh(self.root, 7), 1)


if __name__ == '__main__':
    unittest.main()

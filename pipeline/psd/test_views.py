"""page.render_view and agent._Page.view_box: a box of a view rendered alone, the document left as it was."""
import os, tempfile, unittest

import cv2
import numpy as np

import agent
import capi
import page as P


class FakeDoc:
    """A Capishot session stand-in over a page image at x2: views are its pixels, a region render a box of them."""

    def __init__(self, img):
        self.img, self.calls = img, []
        self.layers = [{'kind': 'Group', 'name': g, 'id': i + 1, 'children': []} for i, g in enumerate(P.GROUPS)]

    def __call__(self, method, **p):
        self.calls.append(method if method != 'engine.execute' else p['command'])
        if method == 'doc.inspect':
            return {'width': self.img.shape[1], 'height': self.img.shape[0], 'layers': self.layers}
        if method == 'session.list':
            return {'active': 0}
        if method == 'doc.render':
            x, y, w, h = p['rect']
            cv2.imwrite(p['path'], self.img[y:y + h, x:x + w])
        if method == 'doc.save':
            cv2.imwrite(p['path'], self.img)
        return {}


class FakeCapi(capi.Capi):
    """capi.Capi's change counting over a FakeDoc."""

    def __init__(self, img):
        super().__init__('/tmp')
        self.doc = FakeDoc(img)

    def call(self, method, **p):
        if method not in self.READS and not (method == 'engine.execute' and p.get('command') in self.READ_COMMANDS):
            self._inspected = None
            self.changes += 1
        return self.doc(method, **p)


class Previews(unittest.TestCase):
    def test_a_view_drawn_again_loses_its_previews_only(self):
        with tempfile.TemporaryDirectory() as root:
            prev = os.path.join(root, '.capikoma', 'cache', 'w', 'c1', 'p1')
            os.makedirs(prev)
            names = ['es-2000-5.jpg', 'es-160-5.jpg', 'clean-2000-5.jpg', 'up-2000-5.jpg', 'en-2000-5.jpg']
            for n in names:
                open(os.path.join(prev, n), 'w').close()
            old = os.environ.get('CAPIKOMA_ROOT')
            os.environ['CAPIKOMA_ROOT'] = root
            try:
                P.drop_previews('w', 'c1', 'p1', 'es')
                self.assertEqual(sorted(os.listdir(prev)), sorted(['clean-2000-5.jpg', 'up-2000-5.jpg', 'en-2000-5.jpg']))
                # (the raw's render is the upscale's picture)
                P.drop_previews('w', 'c1', 'p1', 'raw')
                self.assertEqual(sorted(os.listdir(prev)), sorted(['clean-2000-5.jpg', 'en-2000-5.jpg']))
            finally:
                os.environ.pop('CAPIKOMA_ROOT') if old is None else os.environ.__setitem__('CAPIKOMA_ROOT', old)


class Views(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(1)
        self.big = rng.integers(0, 255, (400, 300, 3), np.uint8)
        self.work = tempfile.mkdtemp()
        self.c = FakeCapi(self.big)
        self.pg = agent._Page.__new__(agent._Page)
        self.pg.c, self.pg.work, self.pg.langs = self.c, self.work, ['es']
        self.pg.raw = cv2.resize(self.big, (150, 200), interpolation=cv2.INTER_AREA)
        self.pg.H, self.pg.W, self.pg.s = 200, 150, 2

    def test_a_box_is_the_views_own_pixels(self):
        box = (11, 23, 77, 141)
        got = self.pg.view_box('es', box)
        full = self.pg.view('es')
        self.assertTrue(np.array_equal(got, full[23:141, 11:77]), 'the same pixels as the whole view shrunk')
        self.assertIn('doc.render', self.c.doc.calls)

    def test_a_box_past_the_render_limit_comes_in_tiles(self):
        old = P.RENDER_SIDE
        P.RENDER_SIDE = 64
        try:
            box = (5, 7, 290, 390)
            p = os.path.join(self.work, 'big.png')
            P.render_view(self.c, {'base', 'clean'}, p, box)
            self.assertTrue(np.array_equal(cv2.imread(p), self.big[7:390, 5:290]))
            self.assertGreater(self.c.doc.calls.count('doc.render'), 1)
        finally:
            P.RENDER_SIDE = old

    def test_the_document_left_as_it_was(self):
        self.pg.view('es')
        n, saves = self.c.changes, self.c.doc.calls.count('doc.save')
        self.pg.view_box('clean', (0, 0, 40, 40))
        self.assertEqual(self.c.changes, n, 'no change counted: the views rendered before are still right')
        self.pg.view('es')
        self.pg.view_box('es', (5, 5, 30, 30))
        self.assertEqual(self.c.doc.calls.count('doc.save'), saves, 'the es view and its box come from the render before')
        self.assertEqual(self.c.doc.calls.count('doc.render'), 1, 'the clean box alone rendered')

    def test_rendered_again_after_a_change(self):
        a = self.pg.view_box('es', (0, 0, 20, 20))
        self.c.doc.img = 255 - self.c.doc.img
        self.c.run('type.edit', layer=1)
        b = self.pg.view_box('es', (0, 0, 20, 20))
        self.assertFalse(np.array_equal(a, b))
        self.assertTrue(np.array_equal(b, self.pg.view('es')[:20, :20]))


if __name__ == '__main__':
    unittest.main()


class StrayLayers(unittest.TestCase):
    def test_a_layer_outside_the_groups_never_shows_in_a_view(self):
        """An agent's stray layer at the top (or an unknown group) is hidden in the raw view and every other one, and
        back as it was once every group shows again."""
        class C:
            def __init__(self): self.props = []
            def run(self, cmd, **kw): self.props.append((kw['layer'], kw['visible']))
        t = {g: {'id': i + 1} for i, g in enumerate(P.GROUPS)}
        t['extra'] = {'id': 40, 'visible': True, 'children': []}
        t['_stray'] = {'children': [{'id': 41, 'name': 'pegado', 'visible': True}, {'id': 42, 'name': 'oculta', 'visible': False}]}
        c = C()
        P.set_views(c, t, set(P.VIEWS['raw']))
        self.assertEqual(dict(c.props)[1], True)
        self.assertEqual([dict(c.props)[i] for i in (2, 40, 41, 42)], [False] * 4)
        c = C()
        P.set_views(c, t, set(P.GROUPS))
        self.assertEqual([dict(c.props)[i] for i in (40, 41, 42)], [True, True, False])

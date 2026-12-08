#!/usr/bin/env python3
"""page.py's live ops (docs/realtime.md, phase 3): the server's half of web/live-ops.js, the same commands on the
page's session. A fake Capishot (a layer tree and the commands it was sent)."""
import importlib.util, os, shutil, sys, tempfile, unittest

TMP = tempfile.mkdtemp(prefix='capikoma-test-')
os.environ['CAPIKOMA_ROOT'] = TMP
_spec = importlib.util.spec_from_file_location('page', os.path.join(os.path.dirname(os.path.abspath(__file__)), 'page.py'))
page = importlib.util.module_from_spec(_spec)
sys.argv = ['page.py']
_spec.loader.exec_module(page)


def tearDownModule():
    shutil.rmtree(TMP, ignore_errors=True)


class Fake:
    def __init__(self):
        self.sent = []
        self.layers = [
            {'id': 10, 'name': 'lang_es', 'kind': 'Group', 'children': [
                {'id': 11, 'name': 'fragment_1_1', 'kind': 'Text'},
                {'id': 12, 'name': 'fragment_2_1', 'kind': 'Text', 'locked': True}]},
            {'id': 20, 'name': 'clean', 'kind': 'Group', 'children': [{'id': 21, 'name': 'fragment_1_1', 'kind': 'Pixel', 'hasMask': True}]}]

    def inspect(self):
        return {'layers': self.layers}

    def call(self, cmd, **p):
        return self.inspect() if cmd == 'doc.inspect' else {}

    def run(self, cmd, **p):
        self.sent.append((cmd, p))
        if cmd == 'type.info':
            return {'text': 'HOLA MUNDO', 'bounds': [0, 0, 9, 9]}
        return {'layer': 99}


class Live(unittest.TestCase):
    def go(self, op):
        c = Fake(); said = []
        page.apply_live(c, op, said.append)
        return c.sent, said

    def test_a_text_takes_its_shape_from_its_points(self):
        pts = [[0, 0], [9, 0], [9, 9]]
        sent = self.go({'layer': 'lang_es/fragment_1_1', 'kind': 'props', 'data': {'area': pts}})[0]
        self.assertEqual(sent, [('type.edit', {'layer': 11, 'path': {'subpaths': [{'closed': True, 'knots': pts}]}, 'vertical': 'center'})])

    def test_a_font_by_another_of_its_names_takes_the_family_capishot_knows(self):
        was = page.library_family
        page.library_family = lambda n: {'CC Mega City': 'CCMegaCity'}.get(n) or (_ for _ in ()).throw(SystemExit('unknown'))
        try:
            sent = self.go({'layer': 'lang_es/fragment_1_1', 'kind': 'style', 'data': {'font': 'CC Mega City', 'fontStyle': 'Bold'}})[0]
            self.assertEqual(sent, [('type.setStyle', {'layer': 11, 'font': 'CCMegaCity', 'fontStyle': 'Bold'})])
            sent = self.go({'layer': 'lang_es/fragment_9_1', 'kind': 'create', 'data': {'type': 'text', 'text': 'X', 'font': 'CC Mega City'}})[0]
            self.assertEqual(next(q['font'] for c, q in sent if c == 'type.create'), 'CCMegaCity')
            # (one the library doesn't have stays as it was said: Capishot says so, the op isn't lost)
            sent = self.go({'layer': 'lang_es/fragment_1_1', 'kind': 'style', 'data': {'font': 'Otra'}})[0]
            self.assertEqual(sent, [('type.setStyle', {'layer': 11, 'font': 'Otra'})])
        finally:
            page.library_family = was

    def test_a_files_other_row_in_the_manifest_is_its_family(self):
        was = page.font_index, page.font_aliases, page.served_faces, page.library_face
        page.font_index = lambda: [('CCMega', '/f/CCMega-Bold.ttf')]
        page.font_aliases = lambda: {}
        page.library_face = lambda n: None
        page.served_faces = lambda: [('CCMega', 'Bold', 'fonts/x/CCMega-Bold.ttf'), ('CC Mega', 'Bold', 'fonts/x/CCMega-Bold.ttf')]
        try:
            self.assertEqual(page.library_family('CC Mega'), 'CCMega')
            with self.assertRaises(SystemExit):
                page.library_family('Otra')
        finally:
            page.font_index, page.font_aliases, page.served_faces, page.library_face = was

    def test_a_style_op_with_an_outline(self):
        sent = self.go({'layer': 'lang_es/fragment_1_1', 'kind': 'style', 'data': {'color': '#ff0000', 'range': [1, 3]}})[0]
        self.assertEqual(sent, [('type.setStyle', {'layer': 11, 'color': '#ff0000', 'range': [1, 3]})])
        sent = self.go({'layer': 'lang_es/fragment_1_1', 'kind': 'style', 'data': {'stroke': {'width': 3, 'color': '#00ffff'}}})[0]
        self.assertEqual(sent[0][0], 'layer.select')
        self.assertEqual(sent[-1], ('layer.layerStyle.stroke', {'size': 3.0, 'color': '#00ffff', 'position': 'outside', 'add': True}))
        self.assertFalse(any(c == 'type.setStyle' for c, _ in sent), 'the outline is no character style')
        # (none left: its strokes cleared and no new one)
        self.assertFalse(any(c == 'layer.layerStyle.stroke' for c, _ in self.go({'layer': 'lang_es/fragment_1_1', 'kind': 'style', 'data': {'stroke': {'width': 0}}})[0]))

    def test_a_second_outline_a_glow_opacity_and_vertical_letters(self):
        ring = lambda w, c: {'id': 'stroke', 'fx': {'Stroke': {'common': {'enabled': True}, 'size': w, 'paint': {'Color': {'c': c}}}}}
        c = Fake()
        c.layers[0]['children'][0].update({'effects': {'items': [ring(3, [0, 0, 0]), ring(7, [1, 1, 1])]}, 'opacity': 0.5, 'text': {'style': {'orientation': 'Vertical'}}})
        self.assertEqual(page.extra_of(c.layers[0]['children'][0]), {'stroke2': {'width': 4.0, 'color': '#ffffff'}, 'glow': None, 'opacity': 50.0, 'orientation': 'vertical'})
        page.apply_live(c, {'layer': 'lang_es/fragment_1_1', 'kind': 'style', 'data': {'stroke2': {'width': 2, 'color': '#ff0000'}, 'glow': {'color': '#ff0000', 'opacity': 80, 'size': 9},
                                                                                         'opacity': 40, 'orientation': 'horizontal'}}, print)
        fx = next(q['effects'] for cmd, q in c.sent if cmd == 'layer.layerStyle.replace')
        # (the first outline as it was, the second as wide as it plus its own, the glow last, in Normal)
        self.assertEqual([e['kind'] for e in fx], ['stroke', 'stroke', 'outerGlow'])
        self.assertEqual((fx[1]['params']['size'], fx[1]['params']['color']), (5.0, '#ff0000'))
        self.assertEqual((fx[2]['params']['blend'], fx[2]['params']['size']), ('Normal', 9.0))
        self.assertIn(('layer.setProps', {'layer': 11, 'opacity': 0.4}), c.sent)
        self.assertIn(('type.orientation.horizontal', {'layer': 11}), c.sent)
        self.assertFalse(any(cmd == 'type.setStyle' for cmd, _ in c.sent), 'none of them is a character style')
        # (a tag's change: only what still says what the tag said)
        node = c.layers[0]['children'][0]
        self.assertTrue(page.fx_follows(node, 'orientation', 'vertical') and not page.fx_follows(node, 'orientation', None))
        self.assertTrue(page.fx_follows(node, 'opacity', 50) and not page.fx_follows(node, 'opacity', None))
        self.assertTrue(page.fx_follows(node, 'stroke2', {'width': 4, 'color': '#ffffff'}))
        # (an op written at another size: the second outline and the glow scale with the page)
        d = page.live_op_at_size({'kind': 'style', 'size': [100, 100], 'data': {'stroke2': {'width': 2}, 'glow': {'size': 3}}}, 200, 200)['data']
        self.assertEqual((d['stroke2']['width'], d['glow']['size']), (4, 6.0))

    def test_the_pages_masks_on_its_texts(self):
        c = Fake()
        c.layers[0]['children'][1]['hasVectorMask'] = True
        insp = c.inspect
        c.inspect = lambda: dict(insp(), width=100, height=80)
        sq = [[10, 10], [50, 10], [50, 50], [10, 50]]
        masks = [{'id': 'a', 'name': 'Ventana', 'kind': 'negative', 'points': sq, 'texts': ['lang_es/fragment_1_1']}]
        page.apply_live(c, {'layer': 'masks/page', 'kind': 'masks', 'data': {'list': masks}}, print)
        add = next(q for cmd, q in c.sent if cmd == 'layer.vectorMask.add')
        # (a negative alone: the whole page, the mask out of it; fixed to the page; the other text's old one goes)
        self.assertEqual((add['layer'], [s_['op'] for s_ in add['path']['subpaths']]), (11, ['combine', 'subtract']))
        self.assertEqual(add['path']['subpaths'][0]['knots'], [[0, 0], [100, 0], [100, 80], [0, 80]])
        self.assertIn(('layer.vectorMask.edit', {'layer': 11, 'linked': False}), c.sent)
        self.assertIn(('layer.vectorMask.delete', {'layer': 12}), c.sent)
        # (a positive on every text, one hidden: only the positive)
        p_ = page.text_mask_path([{'kind': 'positive', 'points': sq}, {'kind': 'negative', 'points': sq, 'shown': False}], 'lang_en/x', (100, 80))
        self.assertEqual([s_['op'] for s_ in p_['subpaths']], ['combine'])
        self.assertIsNone(page.text_mask_path([], 'lang_es/x', (1, 1)))

    def test_perspective_is_its_corners_absolute(self):
        q = [[0, 0], [9, 1], [9, 9], [0, 8]]
        self.assertEqual(self.go({'layer': 'lang_es/fragment_1_1', 'kind': 'props', 'data': {'perspective': {'quad': q}}})[0][-1],
                         ('type.edit', {'layer': 11, 'perspective': {'quad': q}}))
        self.assertIn(('type.edit', {'layer': 11, 'perspective': None}),
                      self.go({'layer': 'lang_es/fragment_1_1', 'kind': 'props', 'data': {'perspective': {'quad': q, 'flat': True}}})[0])

    def test_each_kind_its_commands(self):
        # (its words read first: the same words again change nothing, page.py apply_live)
        self.assertEqual(self.go({'layer': 'lang_es/fragment_1_1', 'kind': 'text', 'data': {'text': 'ADIÓS'}})[0],
                         [('type.info', {'layer': 11}), ('type.edit', {'layer': 11, 'text': 'ADIÓS'})])
        self.assertEqual(self.go({'layer': 'lang_es/fragment_1_1', 'kind': 'text', 'data': {'replace': {'start': 5, 'end': 10, 'text': 'AMIGO'}}})[0][-1],
                         ('type.edit', {'layer': 11, 'text': 'HOLA AMIGO'}))
        self.assertEqual(self.go({'layer': 'lang_es/fragment_1_1', 'kind': 'props', 'data': {'visible': False, 'dx': 3, 'dy': -2}})[0],
                         [('layer.setProps', {'layer': 11, 'visible': False}), ('type.edit', {'layer': 11, 'move': [3, -2]})])
        self.assertEqual(self.go({'layer': 'clean/fragment_1_1', 'kind': 'props', 'data': {'dx': 4}})[0], [('layer.translate', {'layer': 21, 'dx': 4, 'dy': 0})])
        # (Capishot refuses to move a hidden layer: shown for the move, hidden again)
        self.assertEqual(self.go({'layer': 'clean/fragment_1_1', 'kind': 'props', 'data': {'visible': False, 'dx': 4}})[0],
                         [('layer.setProps', {'layer': 21, 'visible': False}), ('layer.setProps', {'layer': 21, 'visible': True}),
                          ('layer.translate', {'layer': 21, 'dx': 4, 'dy': 0}), ('layer.setProps', {'layer': 21, 'visible': False})])
        self.assertEqual(self.go({'layer': 'lang_es/fragment_2_1', 'kind': 'delete', 'data': {}})[0],
                         [('layer.setProps', {'layer': 12, 'locked': False}), ('layer.select', {'layer': 12}), ('layer.delete', {})])
        self.assertEqual(self.go({'layer': 'lang_es/fragment_1_1', 'kind': 'style', 'data': {'size': 30}})[0], [('type.setStyle', {'layer': 11, 'size': 30})])
        self.assertEqual(self.go({'layer': 'lang_es/fragment_1_1', 'kind': 'order', 'data': {'target': 'clean', 'position': 'into'}})[0],
                         [('layer.moveTo', {'layer': 11, 'target': 20, 'position': 'into'})])
        self.assertEqual(self.go({'layer': 'clean/fragment_1_1', 'kind': 'mask', 'data': {'delete': True}})[0], [('layer.layerMask.delete', {'layer': 21})])

    def test_pixels_and_a_mask_picture_go_in_one_command(self):
        self.assertEqual(self.go({'layer': 'clean/fragment_1_1', 'kind': 'pixels', 'data': {'png': 'iVBO', 'x': 3.4, 'y': 4, 'mode': 'replace'}})[0],
                         [('layer.putPixels', {'layer': 21, 'png': 'iVBO', 'x': 3, 'y': 4, 'mode': 'replace'})])
        self.assertEqual(self.go({'layer': 'clean/fragment_1_1', 'kind': 'pixels', 'data': {'png': 'iVBO', 'mode': 'over'}})[0][0][1]['mode'], 'over')
        sent, said = self.go({'layer': 'lang_es/fragment_1_1', 'kind': 'pixels', 'data': {'png': 'iVBO'}})
        self.assertEqual(sent, [], 'no pixels into a text')
        self.assertEqual(self.go({'layer': 'clean/fragment_1_1', 'kind': 'mask', 'data': {'png': 'iVBO', 'x': 1, 'y': 2}})[0],
                         [('layer.layerMask.set', {'layer': 21, 'png': 'iVBO', 'x': 1, 'y': 2, 'mode': 'replace'})])

    def test_a_box_is_a_props_op_of_a_text(self):
        self.assertEqual(self.go({'layer': 'lang_es/fragment_1_1', 'kind': 'props', 'data': {'box': [1.4, 2, 30, 40]}})[0],
                         [('type.edit', {'layer': 11, 'box': [1, 2, 30, 40]})])
        self.assertEqual(self.go({'layer': 'clean/fragment_1_1', 'kind': 'props', 'data': {'box': [1, 2, 3, 4]}})[0], [], 'not on pixels')

    def test_a_turn_is_the_texts_whole_frame(self):
        self.assertEqual(self.go({'layer': 'lang_es/fragment_1_1', 'kind': 'props', 'data': {'transform': [0.9, 0.1, -0.1, 0.9, 12.5, 40]}})[0],
                         [('type.edit', {'layer': 11, 'transform': [0.9, 0.1, -0.1, 0.9, 12.5, 40.0]})])
        self.assertEqual(self.go({'layer': 'clean/fragment_1_1', 'kind': 'props', 'data': {'transform': [1, 0, 0, 1, 0, 0]}})[0], [], 'not on pixels')

    def test_a_create_goes_into_its_group_once(self):
        sent, _ = self.go({'layer': 'lang_es/fragment_3_1', 'kind': 'create', 'data': {'type': 'text', 'text': 'NUEVO', 'x': 5, 'y': 6}})
        self.assertEqual([s[0] for s in sent], ['layer.select', 'type.create', 'layer.setProps', 'layer.moveTo'])
        self.assertEqual(sent[1][1], {'text': 'NUEVO', 'x': 5, 'y': 6})
        self.assertEqual(sent[2][1]['name'], 'fragment_3_1')
        self.assertEqual(self.go({'layer': 'lang_es/fragment_1_1', 'kind': 'create', 'data': {'type': 'text'}})[0], [], 'there already')

    def test_a_layer_gone_is_skipped_and_said(self):
        sent, said = self.go({'layer': 'lang_es/fragment_9_1', 'kind': 'text', 'data': {'text': 'X'}})
        self.assertEqual(sent, [])
        self.assertIn('no layer lang_es/fragment_9_1', said[0])

    def test_live_ops_are_deferred_and_render_their_groups(self):
        class S:
            def can_defer(self):
                return True
        self.assertTrue(page.deferrable(S(), [{'op': 'live', 'ops': []}]))
        self.assertEqual(page.views_touched([{'op': 'live', 'ops': [{'layer': 'lang_es/fragment_1_1'}]}], ['es', 'en']), ['es'])
        self.assertIsNone(page.views_touched([{'op': 'live', 'ops': [{'layer': '_fondo'}]}], ['es']))


class JobTrees(unittest.TestCase):
    def test_a_tools_trees_are_written_whole_for_the_server_to_diff(self):
        # (the server's text_ops reads each one's `groups`, as it reads the layer cache)
        out = os.path.join(TMP, 'trees.json')
        before = {'lang_es': {'children': [{'name': 'fragment_4_1', 'kind': 'Type', 'text': 'B 12'}]}}
        after = {'lang_es': {'children': [{'name': 'fragment_4_1', 'kind': 'Type', 'text': 'v1'}]}}
        page.job_trees(out, before, after)
        import json
        t = json.load(open(out, encoding='utf-8'))
        self.assertEqual(t['before']['groups'], before)
        self.assertEqual(t['after']['groups']['lang_es']['children'][0]['text'], 'v1')
        self.assertFalse(os.path.exists(out + '.tmp'))


class KitPerLayer(unittest.TestCase):
    """A per-layer save (realtime phase 4): only the layers the editor changed come from its kit."""
    P = [{'id': 1, 'name': 'fragment_1_1'}, {'id': 2, 'name': 'fragment_2_1'}, {'id': 3, 'name': 'fragment_3_1'}]

    def test_a_changed_layer_takes_the_place_of_its_own_and_the_rest_stay(self):
        kit = [{'id': 7, 'name': 'fragment_1_1'}, {'id': 8, 'name': 'fragment_2_1'}]
        # (the kit lacks fragment_3_1: another editor made it after this tab's kit; it is not gone)
        self.assertEqual(page.kit_layer_plan(self.P, kit, ['fragment_2_1'], []), [('put', 8, 'fragment_2_1', 'fragment_2_1', 'replace')])

    def test_new_layers_go_next_to_a_neighbour_the_page_has_and_gone_ones_go(self):
        kit = [{'id': 9, 'name': 'fragment_9_1'}, {'id': 7, 'name': 'fragment_1_1'}, {'id': 6, 'name': 'nuevo'}]
        self.assertEqual(page.kit_layer_plan(self.P, kit, ['fragment_9_1', 'nuevo'], ['fragment_3_1']),
                         [('delete', 'fragment_3_1'), ('put', 9, 'fragment_9_1', 'fragment_1_1', 'above'), ('put', 6, 'nuevo', 'fragment_1_1', 'below')])
        self.assertEqual(page.kit_layer_plan([], [{'id': 5, 'name': 'x'}], ['x'], []), [('put', 5, 'x', None, 'into')])

    def test_nothing_named_nothing_done(self):
        self.assertEqual(page.kit_layer_plan(self.P, [{'id': 7, 'name': 'fragment_1_1'}], [], []), [])


if __name__ == '__main__':
    unittest.main()

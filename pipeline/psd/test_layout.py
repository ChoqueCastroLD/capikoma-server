"""layout.py's pure parts: merging the code's items with the model's boxes, the reading order through panels, the
rejected items, the slices of a tall page (synthetic boxes and pages; the model itself is not run)."""
import os, sys, unittest
import cv2, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import layout  # noqa: E402


def item(kind, box, text_box=None, lines=()):
    return {'kind': kind, 'box': list(box), 'text_box': list(text_box or box), 'lines': list(lines), 'text': ''}


def det(label, box, score=0.9):
    return {'label': label, 'box': list(box), 'score': score}


class Merge(unittest.TestCase):
    def test_without_the_model_every_item_is_the_codes(self):
        got = layout.merge([item('balloon', [10, 10, 100, 100], [30, 30, 80, 80])], None)
        self.assertEqual((got[0]['seen_by'], got[0]['score']), ('code', None))

    def test_a_balloon_both_saw_gets_the_models_box_and_score(self):
        code = [item('balloon', [105, 105, 295, 295], [150, 170, 250, 200])]
        dets = [det('bubble', [100, 100, 300, 300], 0.95), det('text_bubble', [140, 150, 260, 240], 0.9)]
        got = layout.merge(code, dets)
        self.assertEqual(len(got), 1)
        self.assertEqual((got[0]['seen_by'], got[0]['score'], got[0]['balloon_box']), ('both', 0.95, [100, 100, 300, 300]))
        # (the code's marks stopped short: the model's text box widens them)
        self.assertEqual(got[0]['text_box'], [140, 150, 260, 240])

    def test_a_balloon_only_the_code_saw_scores_zero(self):
        got = layout.merge([item('balloon', [10, 10, 100, 100], [30, 30, 80, 80])], [det('bubble', [500, 500, 600, 600])])
        self.assertEqual((got[0]['seen_by'], got[0]['score']), ('code', 0.0))

    def test_model_balloons_with_text_and_free_text_are_new_items(self):
        dets = [det('bubble', [100, 100, 300, 300], 0.9), det('text_bubble', [150, 150, 250, 250], 0.85),
                det('bubble', [500, 100, 700, 300], 0.9),                       # an empty balloon: nothing to clean
                det('text_free', [100, 600, 400, 650], 0.7),
                det('text_free', [100, 800, 400, 850], 0.35)]                   # too unsure to add
        got = layout.merge([], dets)
        self.assertEqual([(g['kind'], g['seen_by']) for g in got], [('balloon', 'model'), ('on_art', 'model')])
        self.assertEqual(got[0]['text_box'], [150, 150, 250, 250])
        self.assertEqual(got[0]['score'], 0.85)

    def test_an_ocr_block_the_model_saw_as_free_text_is_both(self):
        code = [item('on_art', [100, 600, 400, 650], lines=[[100, 600, 400, 650]])]
        got = layout.merge(code, [det('text_free', [95, 595, 405, 655], 0.8)])
        self.assertEqual(len(got), 1)
        self.assertEqual((got[0]['seen_by'], got[0]['score']), ('both', 0.8))

    def test_a_model_box_around_several_code_items_confirms_them(self):
        code = [item('on_art', [100, 100, 200, 140]), item('on_art', [150, 160, 260, 200])]
        got = layout.merge(code, [det('text_free', [90, 90, 270, 210], 0.45)])
        self.assertEqual([(g['seen_by'], g['score']) for g in got], [('both', 0.45), ('both', 0.45)])

    def test_ocr_blocks_of_one_model_text_are_one_item_with_every_line(self):
        # (p012: the OCR missed MOMENTS and split THAT'S RIGHT!! ... into two blocks; the model saw one text)
        a = dict(item('on_art', [323, 1401, 521, 1498], lines=[[361, 1401, 480, 1435], [323, 1466, 521, 1498]]), text="THAT'S\nUNTIL JUST")
        b = dict(item('on_art', [323, 1530, 519, 1693], lines=[[323, 1530, 519, 1565]]), text='AGO I WAS')
        got = layout.merge([b, a], [det('text_bubble', [312, 1389, 531, 1701], 0.95)])
        self.assertEqual(len(got), 1)
        self.assertEqual(got[0]['text'], "THAT'S\nUNTIL JUST\nAGO I WAS")
        self.assertEqual(got[0]['lines'][0], [361, 1401, 480, 1435])
        self.assertEqual(got[0]['text_box'], [323, 1401, 521, 1693])  # (its letters', not the model's looser box)
        self.assertEqual(got[0]['seen_by'], 'both')

    def test_one_line_of_a_stacked_column_takes_the_models_box(self):
        # (p012's FU-WA-HA: the OCR read only its last HA!!)
        a = dict(item('on_art', [1294, 612, 1454, 702], lines=[[1294, 612, 1454, 702]]), text='HA!!', big=True)
        got = layout.merge([a], [det('text_free', [1268, 24, 1472, 727], 0.8)])
        self.assertEqual((len(got), got[0]['text_box'], got[0]['big']), (1, [1268, 24, 1472, 727], True))

    def test_a_code_balloon_over_two_model_balloons_is_two_items(self):
        # (H1-1 p002: MESS AWAY!! and ...SEEING AS YOU ARE ALL LAB MEMS, touching, one light region of the code's)
        lines = [[789, 128, 915, 167], [582, 183, 765, 229], [595, 223, 752, 264], [562, 298, 777, 340]]
        code = [dict(item('balloon', [539, 21, 923, 461], [559, 102, 915, 349], lines), text='AWAY!!\n...SEEING\nAS YOU\nLAB MEMS,')]
        dets = [det('bubble', [534, 66, 795, 472], 0.95), det('bubble', [777, 10, 933, 262], 0.92),
                det('text_bubble', [559, 174, 782, 349]), det('text_bubble', [786, 88, 917, 174])]
        got = sorted(layout.merge(code, dets), key=lambda it: it['box'][0])
        self.assertEqual([it['text'] for it in got], ['...SEEING\nAS YOU\nLAB MEMS,', 'AWAY!!'])
        self.assertEqual([it['balloon_box'] for it in got], [[534, 66, 795, 472], [777, 10, 933, 262]])
        # (the small one's text box grows to the model's, over the MESS the OCR missed)
        self.assertEqual(got[1]['text_box'], [786, 88, 917, 174])

    def test_a_balloon_and_its_lobe_inside_stay_one_item(self):
        lines = [[150, 120, 250, 150], [150, 230, 250, 260]]
        code = [dict(item('balloon', [105, 105, 295, 295], [150, 120, 250, 260], lines), text='A\nB')]
        dets = [det('bubble', [100, 100, 300, 300], 0.95), det('bubble', [140, 220, 260, 270], 0.9)]
        self.assertEqual(len(layout.merge(code, dets)), 1)


    def test_a_block_read_whole_keeps_its_lines_box_not_the_models_overreach(self):
        # (Death Note p010: the model's narration box ran down the building's window grid to the panel's foot)
        ls = [[1184, 324 + 80 * i, 1498, 394 + 80 * i] for i in range(12)]
        a = dict(item('on_art', [1146, 324, 1525, 1274], lines=ls), text='\n'.join('LINE' for _ in ls))
        got = layout.merge([a], [det('text_free', [1126, 314, 1537, 2252], 0.71)])
        self.assertEqual(got[0]['text_box'], [1126, 314, 1537, 1309])

    def test_balloon_at_takes_the_smallest_sure_balloon(self):
        dets = [det('bubble', [0, 0, 500, 500], 0.9), det('bubble', [100, 100, 300, 300], 0.9), det('bubble', [120, 120, 200, 200], 0.3)]
        self.assertEqual(layout.balloon_at(dets, 150, 150), [100, 100, 300, 300])
        self.assertIsNone(layout.balloon_at(dets, 900, 900))
        self.assertIsNone(layout.balloon_at(None, 150, 150))


class Dedupe(unittest.TestCase):
    def test_overlapping_and_cut_boxes_of_one_label_keep_the_best(self):
        got = layout.dedupe([det('bubble', [0, 0, 100, 100], 0.9), det('bubble', [5, 5, 100, 100], 0.8),
                             det('bubble', [0, 0, 100, 40], 0.95),               # cut by a slice's edge
                             det('text_bubble', [5, 5, 100, 100], 0.8)])         # another label stays
        self.assertEqual(sorted((d['label'], d['score'], d['box']) for d in got), [('bubble', 0.95, [0, 0, 100, 100]), ('text_bubble', 0.8, [5, 5, 100, 100])])

    def test_slices_of_a_tall_page_overlap_and_reach_the_end(self):
        self.assertEqual(layout.slices(1000, 800), [(0, 1000)])
        s = layout.slices(10000, 800)
        self.assertEqual((s[0][0], s[-1][1]), (0, 10000))
        self.assertTrue(all(b[0] < a[1] for a, b in zip(s, s[1:])))
        self.assertTrue(all(y1 - y0 <= 2400 * 1.3 for y0, y1 in s))


class Order(unittest.TestCase):
    def test_rows_right_to_left_or_left_to_right(self):
        boxes = [[0, 0, 100, 50], [200, 10, 300, 60], [0, 200, 100, 250]]
        self.assertEqual(layout.rows_order(boxes, rtl=True), [1, 0, 2])
        self.assertEqual(layout.rows_order(boxes, rtl=False), [0, 1, 2])

    def test_a_panel_is_read_whole_before_the_next(self):
        # two panels side by side, each with two balloons; the left panel's top balloon is higher than the right
        # panel's second one: rows over the page would interleave them
        panels = {'1': [500, 0, 1000, 600], '2': [0, 0, 480, 600]}
        items = [{'panel': '2', 'text_box': [100, 50, 200, 100]}, {'panel': '2', 'text_box': [100, 400, 200, 450]},
                 {'panel': '1', 'text_box': [700, 20, 800, 70]}, {'panel': '1', 'text_box': [600, 300, 700, 350]}]
        self.assertEqual(layout.tree_order(items, panels, rtl=True), [2, 3, 0, 1])
        self.assertEqual(layout.tree_order(items, panels, rtl=False), [0, 1, 2, 3])

    def test_an_item_in_no_panel_is_read_where_it_sits(self):
        panels = {'1': [0, 0, 1000, 400], '2': [0, 500, 1000, 900]}
        items = [{'panel': '2', 'text_box': [100, 600, 200, 650]}, {'panel': None, 'text_box': [400, 440, 600, 470]},
                 {'panel': '1', 'text_box': [100, 100, 200, 150]}]
        self.assertEqual(layout.tree_order(items, panels), [2, 1, 0])

    def test_direction_from_the_rules(self):
        self.assertEqual(layout.direction({'obra': {'idioma_original': 'ja'}}), 'rtl')
        self.assertEqual(layout.direction({'obra': {'idioma_original': 'en'}}), 'rtl')  # (a manga in English)
        self.assertEqual(layout.direction({'obra': {'idioma_original': 'ko'}}), 'ltr')
        self.assertEqual(layout.direction({'obra': {'idioma_original': 'ja', 'sentido': 'izquierda a derecha'}}), 'ltr')
        self.assertEqual(layout.direction({}), 'rtl')

    def test_panels_of_a_page_and_the_panel_of_a_balloon_breaking_out(self):
        g = np.full((1000, 800), 255, np.uint8)
        cv2.rectangle(g, (20, 20), (780, 480), 0, 4)
        cv2.rectangle(g, (20, 520), (780, 980), 0, 4)
        g[22:479, 22:779] = 120     # art filling the panels
        g[522:979, 22:779] = 120
        g[440:560, 300:500] = 255   # a white balloon over the gutter, open onto it
        lab, boxes = layout.page_panels(g)
        self.assertEqual(len(boxes), 2)
        top = layout.panel_of(lab, boxes, [100, 100, 200, 200])
        self.assertIsNotNone(top)
        self.assertNotEqual(top, layout.panel_of(lab, boxes, [100, 700, 200, 800]))
        # (its text sits mostly in the gutter's white, its middle inside the top panel's frame)
        self.assertEqual(layout.panel_of(lab, boxes, [330, 445, 470, 495]), top)
        self.assertIsNone(layout.panel_of(lab, boxes, [330, 492, 470, 512]))


class Rejects(unittest.TestCase):
    def test_a_rejected_box_takes_its_item_out_after_a_new_detect(self):
        items = [item('balloon', [0, 0, 100, 100], [20, 20, 80, 80]), item('on_art', [300, 300, 400, 340])]
        rejects = [{'box': [301, 299, 402, 341], 'by': 'agente', 'at': 1}, {'box': [900, 900, 950, 950], 'by': 'x', 'at': 2}]
        kept, hit = layout.apply_rejects(items, rejects)
        self.assertEqual([k['kind'] for k in kept], ['balloon'])
        self.assertEqual(hit, [rejects[0]])

    def test_no_rejects_keep_everything(self):
        items = [item('balloon', [0, 0, 100, 100])]
        self.assertEqual(layout.apply_rejects(items, []), (items, []))


if __name__ == '__main__':
    unittest.main()

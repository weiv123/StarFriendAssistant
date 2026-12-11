import unittest
from PIL import Image
from friend_profile_ocr import profile_page, read_profile_id


class ProfileRecognitionTests(unittest.TestCase):
    value = "0012345678"

    def callback(self, value=None, crop=None, title=True, duplicate=False, dy=0):
        def recognize(image, *, language, psm, whitelist=None, tsv=False):
            if not tsv:
                return self.value if crop is None else crop
            parts = []
            def word(x, y, width, text):
                parts.append("\t".join(map(str, (5, 1, 1, 1, 1, 1, x, y, width, 12, 90, text))))
            x, y = image.width//2, image.height//3+dy
            if title:
                word(x-20, y-40, 40, "个人资料")
            word(x-95, y, 85, "星空专属ID:")
            word(x, y, 80, self.value if value is None else value)
            if duplicate:
                word(x-95, y+50, 85, "星空专属ID:")
                word(x, y+50, 80, "1234567890")
            return "\n".join(parts)
        return recognize

    def test_localizes_at_different_resolutions_and_preserves_leading_zero(self):
        for size in ((425, 960), (1316, 2832), (1600, 2350)):
            frame = Image.new("RGB", size, "white")
            cb = self.callback()
            self.assertIsNotNone(profile_page(frame, cb))
            self.assertEqual(read_profile_id(frame, frame.copy(), cb), self.value)

    def test_rejects_untrusted_rows(self):
        frame = Image.new("RGB", (425, 960))
        for kw in ({"value":"12345678901"}, {"value":"1O12345678"},
                   {"value":"1234567890 1234567890"}, {"crop":"1234567890"},
                   {"value":"00123 45678"}, {"value":"0012345678姓名"},
                   {"title":False}, {"duplicate":True}):
            with self.subTest(kw=kw):
                self.assertIsNone(read_profile_id(frame, frame.copy(), self.callback(**kw)))

    def test_refuses_same_frame_and_resolution_change(self):
        frame = Image.new("RGB", (425, 960))
        self.assertIsNone(read_profile_id(frame, frame, self.callback()))
        self.assertIsNone(read_profile_id(frame, Image.new("RGB", (480, 960)), self.callback()))

    def test_navigation_does_not_require_latin_id_but_recording_stays_strict(self):
        frame = Image.new('RGB', (425, 960))
        for label in ('星空专属:', '星空专属1D:', '星空专属|D:'):
            def cb(image, **kwargs):
                result = self.callback()(image, **kwargs)
                return result.replace('星空专属ID:', label) if kwargs.get('tsv') else result
            self.assertIsNotNone(profile_page(frame, cb))
            self.assertIsNone(read_profile_id(frame, frame.copy(), cb))

    def test_label_whitespace_is_not_a_missing_profile(self):
        frame = Image.new('RGB', (425, 960))
        def cb(image, **kwargs):
            result = self.callback()(image, **kwargs)
            return result.replace('星空专属ID:', '星空专属 ID:') if kwargs.get('tsv') else result
        self.assertIsNotNone(profile_page(frame, cb))
        self.assertEqual(read_profile_id(frame, frame.copy(), cb), self.value)

    def test_light_title_recovers_only_with_unique_star_label(self):
        frame = Image.new('RGB', (1260, 2844))
        crops = []
        def cb(image, **kwargs):
            if image.size == frame.size:
                return self.callback(title=False)(image, **kwargs).replace('星空专属ID:', '星空专属|D:')
            crops.append(image.size)
            return "\t".join(map(str,(5,1,1,1,1,1,80,45,210,56,90,"个人资料")))
        view = profile_page(frame, cb)
        self.assertIsNotNone(view)
        self.assertEqual(len(crops), 1)
        self.assertLess(view.title_box[3], view.id_box[1])
        self.assertIsNone(read_profile_id(frame, frame.copy(), cb))
        self.assertEqual(len(crops), 1)  # Untrusted Latin suffix never authorizes an ID.

    def test_profile_geometry_comes_from_chinese_anchor_not_latin_suffix(self):
        frame = Image.new('RGB', (1260, 2844))
        def token(x,y,w,h,text):
            return "\t".join(map(str,(5,1,1,1,1,1,x,y,w,h,90,text)))
        layout = "\n".join((token(480,500,308,87,'个人资料'),
                            token(372,961,103,38,'星空专属')))
        def recognize(image, **kwargs):
            return "\n".join((layout, token(474,953,150,59,'|D:'),
                              token(625,965,225,32,'0123456789')))
        result = profile_page(frame, recognize)
        self.assertIsNotNone(result)
        self.assertEqual(result.label_box,(372,961,475,999))

    def test_navigation_still_requires_unique_specific_title_and_label(self):
        frame = Image.new('RGB', (425, 960))
        for args in ({'title':False}, {'duplicate':True}):
            self.assertIsNone(profile_page(frame, self.callback(**args)))
        def unrelated(image, **kwargs):
            result = self.callback()(image, **kwargs)
            return result.replace('星空专属ID:', '星空专属称号:') if kwargs.get('tsv') else result
        self.assertIsNone(profile_page(frame, unrelated))

    def test_fresh_frame_must_agree(self):
        a = Image.new("RGB", (425, 960))
        b = a.copy()
        def callback(image, **kwargs):
            if image is b:
                return self.callback(value="9912345678")(image, **kwargs)
            return self.callback()(image, **kwargs)
        self.assertIsNone(read_profile_id(a, b, callback))

    def test_moving_panel_or_changed_portrait_rejected_even_when_id_agrees(self):
        a = Image.new("RGB", (425, 960))
        b = a.copy()
        def moved(image, **kwargs):
            return self.callback(dy=22 if image is b else 0)(image, **kwargs)
        self.assertIsNone(read_profile_id(a, b, moved))
        b.paste("white", (190, 285, 235, 320))
        self.assertIsNone(read_profile_id(a, b, self.callback()))

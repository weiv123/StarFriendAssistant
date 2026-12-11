import base64
from dataclasses import FrozenInstanceError
import json
from pathlib import Path
import tempfile
import unittest

from PIL import Image
from saved_previews import entries, render, SCHEMATIC


class SavedPreviewsTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name)/'root';self.data=Path(self.temp.name)/'data'
        self.root.mkdir();self.data.mkdir()

    def write(self,name,value):
        path=self.data/name;path.parent.mkdir(parents=True,exist_ok=True)
        path.write_text(json.dumps(value),encoding='utf-8');return path

    def image(self,name):
        path=self.data/name;path.parent.mkdir(parents=True,exist_ok=True)
        Image.new('RGB',(36,28),'red').save(path);return path

    def test_samples_and_immutable_stable_keys(self):
        self.image('friend_crop_templates/named/crop-霞汐水晶莲.png')
        self.image('high_friends/growth_samples/named/crop-霞汐水晶莲.png')
        self.image('high_friends/planet-one.png')
        found=entries(self.data,self.root)
        self.assertEqual(len(found),3)
        self.assertEqual([x.key for x in found],[x.key for x in entries(self.data,self.root)])
        self.assertEqual(render(found[0]).size,(36,28))
        with self.assertRaises(FrozenInstanceError): found[0].title='changed'

    def test_geometry_relative_profile_and_probe(self):
        self.write('profile_regions/abc.json',{'id_box':[0,1,.8,1.1],'name_box':[-.5,.4,.5,.5]})
        self.write('page_positions/def.json',{'霞汐水晶莲':[300,700,1],'region':[0,490,630,1130]})
        found=entries(self.data,self.root)
        self.assertEqual(len(found),3)
        for item in found:
            self.assertIn(SCHEMATIC,item.detail)
            self.assertEqual(render(item).info['description'],SCHEMATIC)
        self.assertTrue(any('相对底座' in x.detail for x in found))
        self.assertTrue(any('相对资料标题' in x.detail for x in found))

    def test_outfit_actual_signature_and_grid(self):
        self.write('page_positions/test.json',{'farm_outfit_profiles':[{
            'board':[425,900,85,41], 'appearance':[
            base64.b64encode(bytes([90])*760).decode(),base64.b64encode(bytes([42])*285).decode()]}]})
        found=entries(self.data,self.root)
        self.assertEqual(len(found),3)
        self.assertEqual(len(found[0].shapes),24)
        self.assertEqual(render(found[1]).getpixel((0,0)),(90,90,90))

    def test_corrupt_and_roster_never_rendered(self):
        path=self.image('friend_crop_templates/custom.png');path.write_bytes(b'bad')
        self.write('high_friends/friends.json',{'secret':'do not read'})
        self.write('page_positions/bad.json',{}) .write_text('{',encoding='utf-8')
        found=entries(self.data,self.root)
        self.assertEqual(len(found),2)
        self.assertTrue(all(render(item) is None for item in found))

    def test_image_deleted_after_listing(self):
        path=self.image('friend_crop_templates/custom.png')
        item=entries(self.data,self.root)[0];path.unlink()
        self.assertIsNone(render(item))

    def test_unknown_json_values_not_leaked(self):
        self.write('page_positions/unknown.json',{'name':'private','id':'0123456789','x':[float('inf'),2,3,4]})
        self.assertEqual(entries(self.data,self.root),())


if __name__=='__main__': unittest.main()

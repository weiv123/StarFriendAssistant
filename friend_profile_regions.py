"""Optional device-local profile OCR boxes. Geometry only; no IDs or screenshots."""
import hashlib
import json
import math
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4

from PIL import ImageOps
from friend_profile_ocr import ProfilePage, profile_page, read_profile_id, _stable, _rows


@dataclass(frozen=True)
class ProfileRead:
    account: object = None
    name: str = ''
    source: str = 'automatic'


def _identity(fingerprint, size):
    if (not isinstance(fingerprint, str) or
            not re.fullmatch(r'[0-9a-fA-F]{64}', fingerprint)):
        raise ValueError('请先验证当前手机身份，再设置资料页区域。')
    if (len(size) != 2 or any(type(v) is not int or v < 100 for v in size)):
        raise ValueError('资料页截图尺寸无效。')
    return fingerprint.lower(), tuple(size)


def _anchors(page):
    title, label = page.title_box, page.label_box
    if label is None:
        raise ValueError('未确认资料页的专属 ID 标签。')
    gap = label[1] - title[3]
    if gap <= 10 or title[2] <= title[0]:
        raise ValueError('资料页标题和 ID 标签位置不可靠。')
    return (title[0]+title[2])/2, title[3], gap


def _box(box, size):
    if (not isinstance(box, (tuple, list)) or len(box) != 4 or
            any(type(v) not in (int, float) or not math.isfinite(v) for v in box)):
        raise ValueError('请框选有效的文字区域。')
    x, y, r, b = map(round, box)
    if not (0 <= x < r <= size[0] and 0 <= y < b <= size[1] and b-y >= 5):
        raise ValueError('文字区域超出截图或过小。')
    return x, y, r, b


def _validate_boxes(page, size, id_box, name_box):
    id_box = _box(id_box, size)
    label, title = page.label_box, page.title_box
    _anchors(page)
    x,y,r,b = id_box
    lh = max(1, label[3]-label[1])
    # Only the number immediately beside the independent ID label is eligible.
    if not (x >= label[2] - .35*lh and x-label[2] <= .30*size[0] and
            abs((y+b-label[1]-label[3])/2) <= 1.1*lh and
            .5*lh <= b-y <= 2.5*lh and 2 <= (r-x)/(b-y) <= 18 and
            r-x <= .65*size[0]):
        raise ValueError('ID 区域应只框住「星空专属 ID」右侧的完整数字，不含标签或复制按钮。')
    if name_box is not None:
        name_box = _box(name_box, size)
        nx,ny,nr,nb = name_box
        if not (ny > title[3] and nb < label[1] and nr-nx <= .75*size[0] and
                nb-ny <= .16*size[1]):
            raise ValueError('用户名区域应在资料页标题下方、专属 ID 上方。')
    return id_box, name_box


def _relative(box, page):
    cx, top, gap = _anchors(page)
    return [(box[0]-cx)/gap, (box[1]-top)/gap,
            (box[2]-cx)/gap, (box[3]-top)/gap] if box else None


def _restore(box, page):
    if box is None:
        return None
    if (not isinstance(box,list) or len(box)!=4 or
            any(type(v) not in (int,float) or not math.isfinite(v) for v in box)):
        raise ValueError('资料页校准格式无效。')
    cx, top, gap = _anchors(page)
    return tuple(round(v*gap+(cx if i%2==0 else top)) for i,v in enumerate(box))


class ProfileRegions:
    def __init__(self, data):
        self.root = Path(data) / 'profile_regions'

    def _path(self, fingerprint, size):
        fingerprint, size = _identity(fingerprint,size)
        key = hashlib.sha256(f'{fingerprint}:{size[0]}x{size[1]}'.encode()).hexdigest()
        return self.root / (key+'.json')

    def load(self, fingerprint, size):
        try:
            path = self._path(fingerprint,size)
            if not path.is_file() or path.stat().st_size > 8192:
                return None
            record = json.loads(path.read_text(encoding='utf-8'))
            if (not isinstance(record,dict) or record.get('version')!=1 or
                    record.get('size')!=list(size) or not isinstance(record.get('anchors'),dict)):
                return None
            return record
        except (OSError,ValueError,TypeError,OverflowError):
            return None

    def save(self, fingerprint, image, recognize, id_box, name_box=None):
        path = self._path(fingerprint,image.size)
        page = profile_page(image,recognize)
        if page is None:
            raise ValueError('请打开好友的个人资料页，并让标题和专属 ID 标签完整可见。')
        id_box,name_box = _validate_boxes(page,image.size,id_box,name_box)
        cx,top,gap = _anchors(page)
        label = page.label_box
        record = dict(version=1,size=list(image.size),
                      anchors=dict(title_width=(page.title_box[2]-page.title_box[0])/gap,
                                   label_x=((label[0]+label[2])/2-cx)/gap,
                                   gap=gap),
                      id_box=_relative(id_box,page),name_box=_relative(name_box,page))
        self.root.mkdir(parents=True,exist_ok=True)
        temp = path.with_suffix('.'+uuid4().hex+'.tmp')
        try:
            temp.write_text(json.dumps(record,ensure_ascii=False,allow_nan=False),encoding='utf-8')
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)
        return record

    def clear(self, fingerprint, size):
        path = self._path(fingerprint,size)
        existed = path.exists()
        path.unlink(missing_ok=True)
        return existed


def _mapped(record, page, size):
    cx,top,gap = _anchors(page)
    a = record['anchors']
    if (any(type(a.get(key)) not in (int,float) or not math.isfinite(a[key])
            for key in ('gap','title_width','label_x')) or
            a['gap'] <= 10 or a['title_width'] <= 0):
        raise ValueError('资料页锚点校准无效。')
    width = (page.title_box[2]-page.title_box[0])/gap
    label_x = ((page.label_box[0]+page.label_box[2])/2-cx)/gap
    if (not .80 <= gap/a['gap'] <= 1.25 or
            not .75 <= width/a['title_width'] <= 1.33 or
            abs(label_x-a['label_x']) > .15):
        raise ValueError('资料页布局已变化。')
    return _validate_boxes(page,size,_restore(record['id_box'],page),
                           _restore(record.get('name_box'),page))


def _number(image, box, recognize, binary):
    gray = ImageOps.autocontrast(ImageOps.grayscale(image.crop(box)))
    if gray.height < 48:
        gray = gray.resize((round(gray.width*48/gray.height),48))
    if binary:
        gray = gray.point(lambda v: 255 if v>=145 else 0)
    # Do not strip internal whitespace or remove OCR letters to manufacture IDs.
    text = (recognize(ImageOps.expand(gray,border=8,fill=255),
                      language='eng',psm='7') or '').strip()
    return text if re.fullmatch(r'[0-9]{10}',text,re.ASCII) else None


def _name(image, box, recognize):
    if box is None:
        return ''
    text = unicodedata.normalize('NFC',(recognize(image.crop(box),
                                language='chi_sim+eng',psm='7') or '').strip())
    if (not 1 <= len(text) <= 40 or all(c.isnumeric() or c.isspace() for c in text) or
            any(unicodedata.category(c)[0]=='C' for c in text) or
            any(s in text for s in ('个人资料','星空专属','复制'))):
        return ''
    return text


def read_profile_regions(first, fresh, recognize, *, data, fingerprint, fallback=read_profile_id):
    """Read calibrated regions, falling back to the unchanged automatic ID reader.

    Caller must provide independently captured images and a verified fingerprint.
    No screenshot, recognized name, or ID is persisted by this module.
    """
    def automatic():
        return ProfileRead(fallback(first,fresh,recognize),'','automatic')
    if first is None or fresh is None or first is fresh or first.size!=fresh.size:
        return ProfileRead()
    record = ProfileRegions(data).load(fingerprint,first.size)
    if record is None:
        return automatic()
    result = None
    try:
        a,b = profile_page(first,recognize),profile_page(fresh,recognize)
        if a is None or b is None:
            raise ValueError('资料页未确认。')
        # Use the stable label itself, not OCR's optional digit box, for identity.
        aa=ProfilePage(a.title_box,a.label_box,label_box=a.label_box)
        bb=ProfilePage(b.title_box,b.label_box,label_box=b.label_box)
        if not _stable(first,fresh,aa,bb):
            raise ValueError('两帧资料页不一致。')
        id_a,name_a=_mapped(record,a,first.size)
        id_b,name_b=_mapped(record,b,fresh.size)
        left,right=_number(first,id_a,recognize,False),_number(fresh,id_b,recognize,True)
        if left is None or left != right:
            raise ValueError('两帧 ID 不一致。')
        # Optional names cannot erase a successfully verified account.
        name1 = name2 = ''
        try:
            name1,name2=_name(first,name_a,recognize),_name(fresh,name_b,recognize)
        except (OSError,ValueError):
            name1 = name2 = ''
        result = ProfileRead(left,name1 if name1==name2 else '','calibrated')
    except (OSError,ValueError,TypeError,KeyError,OverflowError,ZeroDivisionError):
        pass
    return result if result is not None else automatic()


def _manual_name(image, page, recognize):
    """Optional name: one confident OCR row immediately above the ID label.

    This is relative to confirmed modal anchors, never a device pixel location.
    Ambiguous rows and partial/low-confidence words are deliberately left blank.
    """
    label = page.label_box
    if label is None:
        return ''
    lh = max(1, label[3]-label[1])
    cx = (page.title_box[0]+page.title_box[2])/2
    tsv = recognize(image, language='chi_sim+eng', psm='11', tsv=True) or ''
    confidence = {}
    for line in tsv.splitlines():
        cols = line.split('\t', 11)
        if len(cols) != 12 or cols[0] != '5':
            continue
        try:
            x,y,w,h = map(int,cols[6:10])
            confidence[(x,y,x+w,y+h)] = float(cols[10])
        except ValueError:
            continue
    candidates = []
    for words in _rows(tsv):
        x,y,r,b = (min(v[0] for v in words),min(v[1] for v in words),
                   max(v[2] for v in words),max(v[3] for v in words))
        if not (page.title_box[3] < y and label[1]-3.5*lh <= y and
                b <= label[1]-.2*lh and .45*lh <= b-y <= 2*lh and
                abs((x+r)/2-cx) <= .10*image.width and r-x <= .65*image.width):
            continue
        candidates.append((words,(x,y,r,b)))
    if len(candidates) != 1:
        return ''
    words,box = candidates[0]
    if any(not confidence.get(tuple(w[:4]),-1) >= 75 for w in words):
        return ''
    text = _name(image,box,recognize)
    expected = ''.join(w[4] for w in words)
    return text if text and ''.join(text.split()) == ''.join(expected.split()) else ''


def read_manual_profile(first, fresh, recognize, *, data, fingerprint):
    """Read an already-open full profile; no navigation or persistence.

    ID authority stays with the existing two-frame reader. Optional automatic
    name extraction is used only by the manual button, not background recording.
    Caller must preserve an existing roster name when this returns a blank name.
    """
    # The configured-region, strict fallback and optional-name readers may all
    # ask for the same full-screen TSV. Share it only within this operation,
    # keyed by the original image instance and the exact OCR options.
    scan_cache = {}
    def read(image, **options):
        if image is not first and image is not fresh:
            return recognize(image, **options)
        key = (id(image),tuple(sorted(options.items())))
        if key not in scan_cache:
            scan_cache[key] = recognize(image, **options)
        return scan_cache[key]
    def read_manual_id(a, b, ocr):
        return read_profile_id(a,b,ocr,manual_label=True)
    result = read_profile_regions(first,fresh,read,data=data,fingerprint=fingerprint,fallback=read_manual_id)
    if not result.account or result.name:
        return result
    try:
        a,b = profile_page(first,read),profile_page(fresh,read)
        if a is None or b is None:
            return result
        left,right = _manual_name(first,a,read),_manual_name(fresh,b,read)
        if left and left == right:
            return ProfileRead(result.account,left,result.source)
    except (OSError,ValueError,TypeError,KeyError,OverflowError):
        pass
    return result

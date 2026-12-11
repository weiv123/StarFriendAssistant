"""Read a visible Star ID from independently captured profile frames, in memory."""
import re
import unicodedata
from dataclasses import dataclass
from PIL import ImageOps, ImageChops, ImageStat

_ID = re.compile(r"[0-9]{10}", re.ASCII)
_LABEL = re.compile(r"星\s*空\s*专\s*属\s*I\s*D\s*[:：]?\s*", re.I)
_MANUAL_LABEL = re.compile(r"星\s*空\s*专\s*属\s*[I1l|]\s*D\s*[:：]?\s*", re.I)
_NAV_LABEL = re.compile(r"星\s*空\s*专\s*属(?:\s*[I1l|]\s*D)?\s*[:：]?\s*(?=[0-9]|$)", re.I)


@dataclass(frozen=True)
class ProfilePage:
    title_box: tuple
    id_box: tuple
    close_point: object = None
    label_box: object = None


def _box(words):
    return (min(w[0] for w in words), min(w[1] for w in words),
            max(w[2] for w in words), max(w[3] for w in words))


def _rows(tsv):
    rows = []
    for line in tsv.splitlines():
        cols = line.split("\t", 11)
        if len(cols) != 12 or cols[0] != "5":
            continue
        try:
            x, y, w, h = map(int, cols[6:10])
        except ValueError:
            continue
        s = unicodedata.normalize("NFC", cols[11]).strip()
        if not s or w <= 0 or h <= 0:
            continue
        rows.append((x, y, x+w, y+h, s))
    groups = []
    for word in sorted(rows, key=lambda v: (v[1]+v[3], v[0])):
        for group in groups:
            first = group[0]
            if min(first[3], word[3])-max(first[1], word[1]) >= .55*min(
                    first[3]-first[1], word[3]-word[1]):
                group.append(word)
                break
        else:
            groups.append([word])
    for group in groups:
        yield sorted(group, key=lambda v: v[0])


def _light_title(image, recognize, label):
    # Whole-screen OCR can miss bright letters on the translucent title ribbon.
    # Only look above an independently found, unique Star-ID label.
    w, h = image.size
    x0, x1 = round(.30*w), round(.70*w)
    y0 = max(0, label[1] - round(.18*h))
    y1 = min(h, label[1] - round(.115*h))
    if y1-y0 < 20:
        return None
    crop = ImageOps.grayscale(image.crop((x0, y0, x1, y1)))
    crop = crop.point(lambda v: 0 if v >= 223 else 255)
    text = recognize(crop, language="chi_sim+eng", psm="11", tsv=True)
    found = []
    for words in _rows(text or ""):
        row = "".join(word[4] for word in words)
        matches = re.findall(r"个\s*人\s*资\s*料", row)
        if len(matches) > 1:
            return None
        if not matches:
            continue
        x, y, r, b = _box(words)
        if 0 <= x < r <= crop.width and 0 <= y < b <= crop.height:
            found.append((x+x0, y+y0, r+x0, b+y0))
    return found[0] if len(found) == 1 else None


def _locate(image, recognize, *, navigation=False, manual_label=False):
    if image is None or min(image.size) < 100:
        return None
    w, h = image.size
    tsv = recognize(image, language="chi_sim+eng", psm="11", tsv=True)
    titles, labels = [], []
    for words in _rows(tsv or ""):
        chars = []
        last = None
        for x, y, r, b, s in words:
            if (last is not None and last[4][-1:].isascii() and last[4][-1:].isdigit()
                    and s[:1].isascii() and s[:1].isdigit()
                    and x-last[2] > .25*min(b-y, last[3]-last[1])):
                chars.append((last[2], y, x, b, " "))
            for i, ch in enumerate(s):
                chars.append((round(x+(r-x)*i/len(s)), y,
                              round(x+(r-x)*(i+1)/len(s)), b, ch))
            last = x, y, r, b, s
        row = "".join(c[4] for c in chars)
        for m in re.finditer(r"个\s*人\s*资\s*料", row):
            titles.append(_box(chars[m.start():m.end()]))
        label_pattern = _NAV_LABEL if navigation else _MANUAL_LABEL if manual_label else _LABEL
        for m in label_pattern.finditer(row):
            # A copy glyph may follow the number, but never select a suffix
            # from an overlong/alphanumeric number or a row with two IDs.
            suffix = row[m.end():]
            digits = re.match(r"([0-9]{10})(?![0-9A-Za-z])", suffix)
            val = None
            box = _box(chars[m.start():m.end()])
            # Geometry must not include the unstable Latin suffix or any
            # adjacent digit pixels from a merged whole-screen OCR word.
            prefix = re.match(r"星\s*空\s*专\s*属", row[m.start():m.end()])
            label_box = _box(chars[m.start():m.start()+prefix.end()])
            if digits and all(ch.isspace() or unicodedata.category(ch)[0] in "PS"
                              for ch in suffix[digits.end():]):
                val = digits[1]
                box = _box(chars[m.end():m.end()+10])
            labels.append((box, val, label_box))
    if len(labels) != 1 or len(titles) > 1:
        return None
    box, val, label_box = labels[0]
    title = titles[0] if titles else _light_title(image, recognize, box)
    if title is None:
        return None
    if not (title[3] < box[1] and box[3]-title[1] < .65*h and
            abs((title[0]+title[2]-box[0]-box[2])/2) < .4*w):
        return None
    return ProfilePage(title, box, label_box=label_box), val


def profile_page(image, recognize):
    """Confirm the modal by two specific text anchors, not by readable ID digits.

    The title and Chinese Star-ID label must both be unique and geometrically
    consistent. OCR damage to the small Latin 'ID' suffix cannot prevent safely
    closing the modal; recording still uses the strict full label and two IDs.
    """
    located = _locate(image, recognize, navigation=True)
    return located[0] if located else None


def _stable(first, fresh, a, b):
    for left, right in ((a.title_box, b.title_box), (a.id_box, b.id_box)):
        x, y, r, bot = left
        if any(abs(p-q) > t for p, q, t in zip(left, right, (
                max(3, .16*(r-x)), max(3, .45*(bot-y)),
                max(3, .16*(r-x)), max(3, .45*(bot-y))))):
            return False
    # Compare coarse appearance in the central band between the panel title
    # and ID; ignore decorative differences around the modal and tiny motion.
    def portrait(image, page):
        x, _, r, top = page.title_box
        bottom = page.id_box[1]
        center, gap = (x+r)//2, bottom-top
        half = max(2, min(round(gap*.28), image.width//8))
        region = (center-half, top+round(gap*.20), center+half, top+round(gap*.85))
        if region[0] < 0 or region[2] > image.width or region[3] <= region[1]:
            return None
        return image.crop(region).convert("RGB").resize((16, 16))
    p, q = portrait(first, a), portrait(fresh, b)
    return (p is not None and q is not None and
            max(ImageStat.Stat(ImageChops.difference(p, q)).mean) <= 28)


def read_profile_id(first, fresh, recognize, *, manual_label=False):
    """fresh must be independently captured, not a software copy of first."""
    if first is None or fresh is None or first is fresh or first.size != fresh.size:
        return None
    previous = prev_page = None
    for image, binary in ((first, False), (fresh, True)):
        located = _locate(image, recognize,manual_label=manual_label)
        if not located or located[1] is None:
            return None
        page, candidate = located
        if previous is not None and (candidate != previous or
                                     not _stable(first, fresh, prev_page, page)):
            return None
        x, y, r, b = page.id_box
        if not (0 <= x < r <= image.width and 0 <= y < b <= image.height
                and 1.5 <= (r-x)/(b-y) <= 14 and r-x <= .65*image.width):
            return None
        height = max(1, b-y)
        pad = max(1, round(height*.12))
        crop = image.crop((max(0, x-pad), max(0, y-pad), min(image.width, r+pad),
                           min(image.height, b+pad)))
        gray = ImageOps.autocontrast(ImageOps.grayscale(crop))
        if gray.height < 48:
            gray = gray.resize((max(1, round(gray.width*48/gray.height)), 48))
        if binary:
            gray = gray.point(lambda v: 255 if v >= 145 else 0)
        # White margin helps single-line OCR on a tightly cropped value.
        gray = ImageOps.expand(gray, border=8, fill=255)
        text = (recognize(gray, language="eng", psm="7",
                          whitelist="0123456789") or "").strip()
        if not _ID.fullmatch(text) or text != candidate:
            return None
        previous, prev_page = candidate, page
    return previous

"""Local supporter acknowledgements and a passive desktop list rotation."""
import base64
import ipaddress
import json
import os
import re
import time
from decimal import Decimal
from http.client import HTTPException
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

from PySide6.QtCore import QEasingCurve, QPropertyAnimation, QTimer, Qt
from PySide6.QtWidgets import QFrame, QScrollArea, QVBoxLayout, QWidget

from desktop_style import row, text


MAX_ROSTER_BYTES = 64 * 1024
MAX_SUPPORTERS = 100
GITEE_SUPPORTERS_URL = 'https://gitee.com/api/v5/repos/weiv123/starfriend-supporters/contents/supporters.json'
GITEE_RESPONSE_BYTES = 96 * 1024
PUBLIC_REQUEST_SECONDS = 4
PUBLIC_UI_SECONDS = 10


def supporter_entries(directory):
    """Read deliberately published display names and amounts, never payment data."""
    path = Path(directory) / 'supporters.json'
    try:
        with path.open('rb') as stream:
            raw = stream.read(MAX_ROSTER_BYTES + 1)
        return parse_supporters(raw)
    except (OSError, ValueError, RecursionError):
        return []


def parse_supporters(raw, *, strict=False):
    if len(raw) > MAX_ROSTER_BYTES:
        raise ValueError('Supporter list exceeds the size limit')
    values = json.loads(raw.decode('utf-8-sig'))
    if not isinstance(values, list):
        raise ValueError('Supporter list must be a JSON array')
    if strict and len(values) > MAX_SUPPORTERS:
        raise ValueError('Supporter list exceeds the entry limit')
    entries = []
    for value in values[:MAX_SUPPORTERS]:
        if not isinstance(value, dict):
            if strict:
                raise ValueError('Invalid supporter entry')
            continue
        amount = str(value.get('amount', ''))
        if not re.fullmatch(r'[0-9]{1,7}(?:\.[0-9]{1,2})?', amount) or Decimal(amount) <= 0:
            if strict:
                raise ValueError('Invalid supporter amount')
            continue
        name = value.get('name')
        if strict and name is not None and (not isinstance(name, str) or len(name) > 128):
            raise ValueError('Invalid supporter name')
        name = ' '.join(name.split())[:24] if isinstance(name, str) else ''
        entries.append((name or '匿名支持者', Decimal(amount)))
    return sorted(entries, key=lambda entry: entry[1], reverse=True)


def validate_supporters_url(value):
    if not isinstance(value, str):
        raise ValueError('Public supporter URL must be a string')
    url = value.strip()
    if len(url) > 2048 or re.search(r'[\s\\?#]', url):
        raise ValueError('Public supporter URL is invalid')
    parts = urlsplit(url)
    host = (parts.hostname or '').rstrip('.').lower()
    if (parts.scheme.lower() != 'https' or not host or parts.port not in (443, None)
            or parts.username is not None or parts.password is not None):
        raise ValueError('A public HTTPS URL without credentials is required')
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        labels = host.split('.')
        if (len(labels) < 2 or not re.search('[a-z]', labels[-1])
                or host.endswith(('.localhost', '.local', '.internal'))
                or any(not re.fullmatch(r'[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?', label) for label in labels)):
            raise ValueError('Public supporter URL must use a public host')
    else:
        if not address.is_global:
            raise ValueError('Public supporter URL must use a public host')
    return url


def public_supporters_urls(root):
    override = os.getenv('STARFRIEND_SUPPORTERS_URL', '').strip()
    if override:
        return (validate_supporters_url(override),)
    try:
        with (Path(root) / 'supporters-public.json').open('rb') as stream:
            raw = stream.read(4097)
    except FileNotFoundError:
        return ()
    if len(raw) > 4096:
        raise ValueError('Public supporter configuration is too large')
    config = json.loads(raw.decode('utf-8-sig'))
    if not isinstance(config, dict):
        raise ValueError('Public supporter configuration must be an object')
    primary = validate_supporters_url(config.get('url'))
    fallback = config.get('fallback_url')
    if fallback is None:
        return (primary,)
    return tuple(dict.fromkeys((primary, validate_supporters_url(fallback))))


def public_supporters_url(root):
    """Return the first address for callers that only need the primary."""
    return next(iter(public_supporters_urls(root)), None)


class RejectRosterRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if fp is not None:
            fp.close()
        raise HTTPError(req.full_url, code, 'Redirects are not permitted', headers, None)


def fetch_public_supporters(url):
    """No authentication, cookies, proxy credentials, redirects or app data."""
    url = validate_supporters_url(url)
    is_gitee = url == GITEE_SUPPORTERS_URL
    limit = GITEE_RESPONSE_BYTES if is_gitee else MAX_ROSTER_BYTES
    request = Request(url, headers={'Accept': 'application/json',
                                                             'Accept-Encoding': 'identity',
                                                             'Cache-Control': 'no-cache'})
    deadline = time.monotonic() + PUBLIC_REQUEST_SECONDS
    with build_opener(ProxyHandler({}), RejectRosterRedirect()).open(request, timeout=PUBLIC_REQUEST_SECONDS) as response:
        if response.status != 200 or response.headers.get('Content-Encoding', 'identity').lower() != 'identity':
            raise ValueError('Unexpected supporter response')
        length = response.headers.get('Content-Length')
        if length is not None and (not length.isascii() or not length.isdecimal() or int(length) > limit):
            raise ValueError('Public supporter list exceeds the size limit')
        raw = bytearray()
        while True:
            if time.monotonic() >= deadline:
                raise TimeoutError('Public supporter request expired')
            chunk = response.read1(min(8192, limit + 1 - len(raw)))
            if not chunk:
                break
            raw.extend(chunk)
            if len(raw) > limit:
                raise ValueError('Public supporter list exceeds the size limit')
    if is_gitee:
        item = json.loads(raw)
        if (not isinstance(item, dict) or item.get('type') != 'file' or item.get('encoding') != 'base64'
                or item.get('path') != 'supporters.json' or not isinstance(item.get('content'), str)):
            raise ValueError('Unexpected Gitee supporter response')
        raw = base64.b64decode(re.sub(r'[\r\n]', '', item['content']), validate=True)
    return parse_supporters(raw, strict=True)


def load_public_supporters(root, result):
    """Worker entry point; only return a small result, never touch Qt widgets."""
    try:
        urls = public_supporters_urls(root)
        if not urls:
            result.put(('unconfigured', None))
            return
        for url in urls:
            try:
                entries = fetch_public_supporters(url)
            except (OSError, ValueError, RecursionError, HTTPException):
                continue
            result.put(('online', entries))
            return
    except (OSError, ValueError, RecursionError, HTTPException):
        pass
    result.put(('offline', None))


class SupportRoll(QScrollArea):
    ROW_HEIGHT = 46
    VISIBLE_ROWS = 3
    STEP_MS = 340
    INTERVAL_MS = 3000

    def __init__(self, entries):
        super().__init__(objectName='supportRoll')
        self.count = len(entries)
        self.rotates = self.count > self.VISIBLE_ROWS
        self.paused = False
        self.position = 0
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setWidgetResizable(True)
        self.setFixedHeight(min(self.VISIBLE_ROWS, self.count) * self.ROW_HEIGHT)
        self.setAccessibleName('支持榜单')
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        content = QWidget()
        layout = QVBoxLayout(content)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        rows = list(enumerate(entries, 1))
        for rank, (name, amount) in rows + (rows[:self.VISIBLE_ROWS] if self.rotates else []):
            item = QFrame(objectName='supportEntry')
            item.setFixedHeight(self.ROW_HEIGHT)
            line = row(10)
            line.setContentsMargins(9, 0, 12, 0)
            item.setLayout(line)
            badge = text(f'{rank:02}', 'supportRank')
            badge.setAlignment(Qt.AlignmentFlag.AlignCenter)
            badge.setFixedSize(32, 25)
            line.addWidget(badge)
            initials = text(name[0], 'supportAvatar')
            initials.setAlignment(Qt.AlignmentFlag.AlignCenter)
            initials.setFixedSize(27, 27)
            line.addWidget(initials)
            line.addWidget(text(name, 'strong'), 1)
            currency = f'{amount:,.0f}' if amount == amount.to_integral_value() else f'{amount:,.2f}'
            line.addWidget(text(f'¥{currency}', 'supportAmount'))
            layout.addWidget(item)
        self.setWidget(content)
        self.animation = QPropertyAnimation(self.verticalScrollBar(), b'value', self)
        self.animation.setDuration(self.STEP_MS)
        self.animation.setEasingCurve(QEasingCurve.Type.InOutCubic)
        self.animation.finished.connect(self.finish_step)
        self.timer = QTimer(self, interval=self.INTERVAL_MS)
        self.timer.timeout.connect(self.advance)

    def advance(self):
        if not self.rotates or self.paused or not self.isVisible() or self.underMouse():
            return
        bar = self.verticalScrollBar()
        self.animation.setStartValue(bar.value())
        self.animation.setEndValue((self.position + 1) * self.ROW_HEIGHT)
        self.animation.start()

    def finish_step(self):
        self.position = (self.position + 1) % self.count
        self.verticalScrollBar().setValue(self.position * self.ROW_HEIGHT)

    def set_paused(self, paused):
        self.paused = paused
        if paused:
            self.stop_motion()
        else:
            self.sync_timer()

    def sync_timer(self):
        if self.rotates and self.isVisible() and not self.paused and not self.underMouse():
            self.timer.start()
        else:
            self.timer.stop()

    def stop_motion(self):
        self.timer.stop()
        self.animation.stop()
        self.verticalScrollBar().setValue(self.position * self.ROW_HEIGHT)

    def enterEvent(self, event):
        super().enterEvent(event)
        self.stop_motion()

    def leaveEvent(self, event):
        super().leaveEvent(event)
        self.sync_timer()

    def showEvent(self, event):
        super().showEvent(event)
        self.sync_timer()

    def hideEvent(self, event):
        self.stop_motion()
        super().hideEvent(event)

    def wheelEvent(self, event):
        # The enclosing page, not the automatic list, owns manual scrolling.
        event.ignore()

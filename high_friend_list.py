"""Local-only high-tier friend registry and normalized planet samples."""
import hashlib
import json
import os
from pathlib import Path
import re
from tempfile import NamedTemporaryFile
from threading import RLock

from PIL import Image

_LOCK = RLock()


class HighFriendList:
    def __init__(self, data):
        self.directory = Path(data) / 'high_friends'
        self.path = self.directory / 'friends.json'

    @staticmethod
    def _pair(account, name):
        if not isinstance(account, str) or not re.fullmatch(r'[0-9]{10}', account):
            raise ValueError('星空专属 ID 须为完整的 10 位数字。')
        if not isinstance(name, str) or len(name) > 128 or any(not c.isprintable() for c in name):
            raise ValueError('名称须为不超过 128 字的单行文字，可以留空。')
        return account, name.strip()

    def _read(self):
        try:
            entries = json.loads(self.path.read_text(encoding='utf-8'))
        except FileNotFoundError:
            return {}
        if not isinstance(entries, dict):
            raise ValueError('名单格式无效，未覆盖原文件。')
        return dict(self._pair(key, value) for key, value in entries.items())

    def _write(self, entries):
        self.directory.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=self.directory, delete=False) as tmp:
            path = Path(tmp.name)
        try:
            path.write_text(json.dumps(entries, ensure_ascii=False, indent=2), encoding='utf-8')
            os.replace(path, self.path)
        finally:
            path.unlink(missing_ok=True)

    def entries(self):
        with _LOCK:
            return list(self._read().items())

    def upsert(self, account, name='', *, preserve_name=True, keep_existing_name=False):
        account, name = self._pair(account, name)
        with _LOCK:
            entries = self._read()
            if keep_existing_name and entries.get(account):
                return False
            if preserve_name and not name and account in entries:
                return False
            if entries.get(account) == name:
                return False
            entries[account] = name
            self._write(entries)
            return True

    def remove(self, account):
        with _LOCK:
            entries = self._read()
            if account not in entries:
                return False
            del entries[account]
            self._write(entries)
            return True

    def planet_samples(self):
        with _LOCK:
            images = []
            for path in sorted(self.directory.glob('planet-*.png')):
                with Image.open(path) as image:
                    images.append(image.convert('RGB'))
            return images

    def clear_planet_samples(self):
        with _LOCK:
            for path in self.directory.glob('planet-*.png'):
                path.unlink()

    def add_planet_sample(self, image):
        sample = image.convert('RGB')
        if not all(12 <= k <= 240 for k in sample.size):
            raise ValueError('请紧贴星球轮廓框选，避免选中整页或过小的细节。')
        digest = hashlib.sha256(str(sample.size).encode() + sample.tobytes()).hexdigest()[:20]
        with _LOCK:
            self.directory.mkdir(parents=True, exist_ok=True)
            dest = self.directory / f'planet-{digest}.png'
            if dest.exists():
                return False
            with NamedTemporaryFile(dir=self.directory, delete=False) as tmp:
                path = Path(tmp.name)
            try:
                sample.save(path, format='PNG')
                os.replace(path, dest)
            finally:
                path.unlink(missing_ok=True)
            return True

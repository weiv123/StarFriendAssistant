"""Local per-garden collection audit; never captures or touches the phone."""
import hashlib
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

from diagnostics import save_diagnostic


def friend_identity(account, name=''):
    # Names originate from the local editable roster, not an OCR/network call.
    name = ' '.join(str(name or '').split())[:120]
    return f'ID {account}，名称「{name}」'


def marked_scissors(frame, markers, marker_size):
    image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(image)
    width, height = marker_size
    for x, y in markers:
        draw.rectangle((x,y,x+width,y+height),outline='#4aff75',width=2)
    return image


def report_unconfirmed_full_garden(runner, account, name, crop, frame, markers,
                                   marker_size, issues, game_date):
    """Keep one local comparison per game day, device, friend and crop."""
    if len(markers) < 24 or not isinstance(frame, np.ndarray) or frame.ndim != 3:
        return
    device = getattr(getattr(runner, 'device', None), 'verified_fingerprint', None)
    key = hashlib.sha256(f'{game_date}|{device}|{account}|{crop}'.encode()).hexdigest()[:16]
    label = 'high_friend_crop_unconfirmed_' + key
    folder = Path(runner.data) / 'farm_diagnostics'
    detail = '、'.join(f'{reason} {count} 处' for reason, count in sorted(issues.items()))
    try:
        path = next(folder.glob(f'*_{label}_*.jpg'), None)
        reused = path is not None
        if path is None:
            path = save_diagnostic(marked_scissors(frame, markers, marker_size), runner.data, label)
        runner.log(f'高阶好友作物未确认诊断图{"（今日同条件首图）" if reused else ""}：'
                   f'{Path(path).resolve()}；{friend_identity(account, name)}；'
                   f'当前有 {len(markers)} 把剪刀，未确认「{crop}」，未发送采集。'
                   + (f' 作物检查：{detail}。' if detail else ''))
    except (OSError, ValueError, TypeError, cv2.error) as exc:
        runner.log(f'高阶好友作物诊断图保存失败：{exc}')


class HighFriendHarvestAudit:
    def __init__(self, runner, account, name, crop, frame, markers, marker_size):
        self.runner = runner
        self.identity = friend_identity(account, name)
        self.crop = crop
        self.before = frame
        self.markers = tuple(markers)
        self.marker_size = marker_size
        self.after = None
        self.first_quota = None
        self.last_quota = None
        self.confirmed = 0
        self.batches = 0

    def confirm(self, before, after, frame):
        """Called only after a batch passed authoritative game receipt checks."""
        if (not before or not after or before[1] != after[1]
                or not 0 <= before[0] <= after[0] <= after[1]):
            return
        if self.first_quota is None:
            self.first_quota = before
        self.last_quota = after
        self.confirmed += after[0] - before[0]
        self.batches += 1
        self.after = frame

    def finish(self):
        if not self.batches:
            return
        r = self.runner
        before, after = self.first_quota, self.last_quota
        limited = after[0] == after[1]
        reason = ('已到游戏额度上限' if limited else '已确认本园采集不少于24次'
                  if self.confirmed >= 24 else '按已识别剪刀采集，可能不足或漏识别')
        r.log(f'高阶好友采集结果：{self.identity}，目标作物「{self.crop}」，'
              f'首帧剪刀 {len(self.markers)} 个，已确认 {self.batches} 批、'
              f'游戏回执累计增加 {self.confirmed} 次（{before[0]}/{before[1]} → '
              f'{after[0]}/{after[1]}）；{reason}。')
        if not 0 < self.confirmed < 24:
            return
        # Diagnostics reuse existing frames; a partial receipt is not permission
        # to take more screenshots or to send any extra collection touches.
        for label, frame in (('before', self.before), ('after', self.after)):
            if not isinstance(frame, np.ndarray) or frame.ndim != 3:
                continue
            try:
                image = (marked_scissors(frame, self.markers, self.marker_size) if label == 'before'
                         else Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
                path = Path(save_diagnostic(image,r.data,f'high_friend_partial_{label}')).resolve()
                r.log(f'高阶好友未满24次诊断图（{"采前识别框" if label == "before" else "采后回执"}）：'
                      f'{path}；{self.identity}，本园已确认 {self.confirmed} 次；{reason}。')
            except (OSError, ValueError, TypeError, cv2.error) as exc:
                r.log(f'高阶好友采集诊断图保存失败：{exc}')

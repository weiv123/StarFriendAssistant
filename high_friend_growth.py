"""Read-only stage recognition, isolated from harvest authorization."""
from pathlib import Path
import os
import tempfile

import cv2
import numpy as np
from PIL import Image

from crops import friend_crop_sample_path

MIN_SIZE, MAX_SIZE = 12, 96


def growth_path(data, crop):
    relative = friend_crop_sample_path(data, crop).relative_to(Path(data) / 'friend_crop_templates')
    return Path(data) / 'high_friends' / 'growth_samples' / relative


def save_growth_sample(data, crop, image):
    if not all(MIN_SIZE <= n <= MAX_SIZE for n in image.size):
        raise ValueError('请只框一株作物有辨识度的部分，不要框整块地。')
    sample = image.convert('RGB')
    if np.asarray(sample).std(axis=(0, 1)).max() < 12:
        raise ValueError('所选区域缺少作物细节，请重新框选。')
    path = growth_path(data, crop)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        temp = Path(handle.name)
    try:
        sample.save(temp, format='PNG')
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def load_growth_sample(data, crop):
    try:
        with Image.open(growth_path(data, crop)) as image:
            if not all(MIN_SIZE <= n <= MAX_SIZE for n in image.size):
                return None
            sample = cv2.cvtColor(np.asarray(image.convert('RGB')), cv2.COLOR_RGB2BGR)
            return sample if sample.std(axis=(0, 1)).max() >= 12 else None
    except (OSError, ValueError):
        return None


def _peaks(frame, sample):
    """Require two separated visual matches; one high pixel peak isn't a stage."""
    h, w = sample.shape[:2]
    if h > frame.shape[0] or w > frame.shape[1]:
        return 0, 0
    scores = cv2.matchTemplate(frame, sample, cv2.TM_CCOEFF_NORMED)
    _, first, _, (x, y) = cv2.minMaxLoc(scores)
    scores[max(0, y-h):y+h+1, max(0, x-w):x+w+1] = -1
    return first, float(scores.max())


def passive_stage(frame, region, crop, mature, growing):
    """Unambiguous positive appearance only. Never authorizes harvest clicks."""
    if not isinstance(frame, np.ndarray) or frame.ndim != 3:
        return None, 'unknown'
    x, y, right, bottom = region
    roi = frame[y:bottom, x:right]
    if not roi.size:
        return None, 'unknown'
    evidence = []
    templates = [(name, 'mature', sample) for name, sample in mature.items()]
    if growing is not None:
        templates.append((crop, 'growing', growing))
    for name, phase, template in templates:
        first, second = _peaks(roi, template)
        if first >= .92:
            evidence.append((name, phase, second))
            if len(evidence) > 1:
                return None, 'unknown'
    if len(evidence) == 1 and evidence[0][2] >= .92:
        return evidence[0][:2]
    return None, 'unknown'

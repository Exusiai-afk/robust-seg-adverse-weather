"""Synthetic adverse weather for clear-weather training images. Labels stay unchanged.

Every effect takes an HxWx3 uint8 RGB image and returns a new one of the same size.
Light physics (fog, night) is done in linear RGB; overlays (rain, snow) in sRGB.

    aug = WeatherAugment(effects=("fog", "night", "rain", "snow"), p=0.5)
    image, name = aug(image, depth=depth_in_metres)

    fog    Koschmieder model I = J t + A (1 - t), t = exp(-beta d), with depth d from the
           Cityscapes disparity maps (as in Foggy Cityscapes, Sakaridis et al. 2018)
    night  dim ambient light, headlights falling off with depth, near-black sky, street lamps,
           traffic lights and bloom (depth and labels used if given); sensor noise
    night_simple  uniform darker exposure with a warm or cold tint, noise, softening (no lights)
    rain   motion-blurred streaks, rain haze, a darker overcast sky
    snow   flakes in two depth layers, haze, brighter and less saturated colours
    fda    Fourier domain adaptation (Yang & Soatto 2020): the low-frequency amplitude
           spectrum of a real target-domain image replaces the source's, phase kept
    jitter ordinary colour jitter, no target images (not weather: a control for fda)
"""
import cv2
import numpy as np
import torch

MAX_DEPTH = 1000.0  # metres; fog is total beyond this for every beta we sample
EGO_DEPTH = 2.0     # metres; the recording car's own bonnet at the bottom of the image


# ---------------------------------------------------------------- helpers

def srgb_to_linear(img):
    x = img.astype(np.float32) / 255.0
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(lin):
    y = np.clip(lin, 0.0, 1.0)
    x = np.where(y <= 0.0031308, 12.92 * y, 1.055 * y ** (1 / 2.4) - 0.055)
    return (x * 255.0 + 0.5).astype(np.uint8)


def _to_uint8(x):
    return (np.clip(x, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)


def _line_kernel(length, angle_deg):
    """Normalised motion-blur kernel: a line of `length` px at `angle_deg` from vertical."""
    k = max(3, int(length) | 1)
    kernel = np.zeros((k, k), np.float32)
    c = k // 2
    t = np.deg2rad(angle_deg)
    dx, dy = np.sin(t) * c, np.cos(t) * c
    cv2.line(kernel, (round(c - dx), round(c - dy)), (round(c + dx), round(c + dy)), 1.0, 1)
    return kernel / kernel.sum()


def _particles(h, w, density, sigma, rng):
    """Sparse random points with random brightness, softened to blobs of size ~sigma."""
    layer = np.zeros((h, w), np.float32)
    n = rng.poisson(density * h * w)
    ys, xs = rng.integers(0, h, n), rng.integers(0, w, n)
    layer[ys, xs] = rng.uniform(0.5, 1.0, n)
    if sigma > 0:
        layer = cv2.GaussianBlur(layer, (0, 0), sigma)
        layer /= max(float(layer.max()), 1e-6)
    return layer


def random_crop(img, h, w, rng):
    """A random (h, w) window of img, or img itself if it is smaller than that."""
    H, W = img.shape[:2]
    if H < h or W < w:
        return img
    y, x = rng.integers(H - h + 1), rng.integers(W - w + 1)
    return img[y:y + h, x:x + w]


# ---------------------------------------------------------------- depth

def _fill_rows(depth, valid):
    """Fill each invalid pixel from the nearest valid pixels on its row, taking the farther
    of the left and right neighbours: stereo holes are mostly background occluded by a
    nearer object. Rows without any valid pixel copy the nearest row that has one: Cityscapes
    disparity maps have no measurement in about the top 3% and bottom 5% of rows (buildings,
    trees, road), and MAX_DEPTH there would hide labelled objects completely in fog.
    Only a map without any valid pixel becomes MAX_DEPTH."""
    h, w = depth.shape
    rows = valid.any(axis=1)
    if not rows.any():
        return np.full_like(depth, MAX_DEPTH)
    cols = np.arange(w)[None, :]
    left = np.maximum.accumulate(np.where(valid, cols, -1), axis=1)
    right = np.minimum.accumulate(np.where(valid, cols, w)[:, ::-1], axis=1)[:, ::-1]
    has_l, has_r = left >= 0, right < w
    dl = np.take_along_axis(depth, np.clip(left, 0, w - 1), 1)
    dr = np.take_along_axis(depth, np.clip(right, 0, w - 1), 1)
    fill = np.where(has_l & has_r, np.maximum(dl, dr), np.where(has_l, dl, dr))
    filled = np.where(valid, depth, fill)
    r = np.arange(h)
    above = np.maximum.accumulate(np.where(rows, r, -1))
    below = np.minimum.accumulate(np.where(rows, r, h)[::-1])[::-1]
    nearest = np.where(above < 0, below, np.where(below >= h, above, np.where(r - above <= below - r, above, below)))
    return filled[nearest]


def _running_median(x, k):
    """Median over a centred window of k samples (edges padded by repetition)."""
    pad = np.pad(x, (k // 2, k // 2), mode="edge")
    return np.median(np.lib.stride_tricks.sliding_window_view(pad, k), axis=1)


def depth_from_disparity(disparity_png, baseline, fx, sky=None, ego=None, left_band=0):
    """Depth in metres from a Cityscapes *_disparity.png (uint16) and its camera file.

    disparity d = (p - 1) / 256 for p > 0 (p = 0: no measurement), depth = baseline fx / d,
    with the full-resolution fx. Missing pixels are filled along their row from valid
    non-sky pixels (sky disparity is unreliable). The `left_band` columns at the left
    border are unreliable in stereo (their match would lie outside the right image); they
    get the median depth of the next columns, smoothed over rows. Then the `sky` mask is set
    to MAX_DEPTH and the `ego` mask (the recording car's bonnet) to EGO_DEPTH.
    """
    p = disparity_png.astype(np.float32)
    d = (p - 1.0) / 256.0
    valid = (disparity_png > 0) & (d > 0)
    depth = np.zeros(p.shape, np.float32)
    depth[valid] = baseline * fx / d[valid]
    depth = np.clip(depth, 0.1, MAX_DEPTH)
    if sky is not None:
        valid &= ~sky
    valid[:, :left_band] = False
    depth = _fill_rows(depth, valid)
    if left_band > 0:
        nxt = depth[:, left_band:left_band + max(4, left_band // 2)]
        depth[:, :left_band] = _running_median(np.median(nxt, axis=1), 9)[:, None]
    if sky is not None:
        depth[sky] = MAX_DEPTH
    if ego is not None:
        depth[ego] = EGO_DEPTH
    return depth


# ---------------------------------------------------------------- effects

def fog(img, depth, beta, airlight):
    """Homogeneous fog. beta in 1/m (visibility ~ 3/beta m); airlight: sRGB grey level(s) in [0, 1]."""
    J = srgb_to_linear(img)
    t = np.exp(-beta * depth.astype(np.float32))[..., None]
    A = srgb_to_linear(np.broadcast_to(np.clip(np.asarray(airlight, np.float32), 0, 1), (3,)) * 255.0)
    return linear_to_srgb(J * t + A * (1.0 - t))


def night_simple(img, brightness, tint, shot, read, blur, rng):
    """Uniform low light: scale linear radiance by `brightness`, tint (R, G, B gains), add
    Poisson-Gaussian noise with std sqrt(shot^2 * signal + read^2), blur `blur` px."""
    y = srgb_to_linear(img) * brightness * np.asarray(tint, np.float32)
    noise = rng.standard_normal(y.shape).astype(np.float32)
    y = y + noise * np.sqrt(shot ** 2 * np.clip(y, 0, None) + read ** 2)
    if blur > 0:
        y = cv2.GaussianBlur(y, (0, 0), blur)
    return linear_to_srgb(y)


# Night colours in linear RGB, and Cityscapes trainIds used by night().
HEAD_COLOUR = np.array([1.0, 0.95, 0.85], np.float32)   # headlights
LAMP_COLOUR = np.array([1.0, 0.7, 0.4], np.float32)     # sodium street lamps
SKY_DARK = np.array([0.004, 0.007, 0.02], np.float32)   # near-black blue sky
SKY_GLOW = np.array([1.0, 0.45, 0.15], np.float32)      # urban light over the horizon
SKY, POLE, TRAFFIC_LIGHT = 10, 5, 6
TL_EMISSION = 3.0                                       # traffic lights shine this much brighter
_LIN_LUT = srgb_to_linear(np.arange(256, dtype=np.uint8))  # uint8 -> linear, by lookup


def _add_light(lit, cy, cx, sigma, colour):
    """Add a Gaussian point light (sigma in px) at (cy, cx) to a linear HxWx3 image, in place."""
    h, w = lit.shape[:2]
    r = int(3 * sigma) + 1
    y0, y1, x0, x1 = max(cy - r, 0), min(cy + r + 1, h), max(cx - r, 0), min(cx + r + 1, w)
    yy, xx = np.ogrid[y0:y1, x0:x1]
    g = np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * sigma ** 2)).astype(np.float32)
    lit[y0:y1, x0:x1] += g[..., None] * colour


def _lamp_sites(n, label, sky, h, w, rng):
    """Up to n (row, col) street-lamp positions: tops of pole pixels if the label has poles,
    else random non-sky pixels in the upper half of the image."""
    if label is not None:
        pole = label == POLE
        cols = np.flatnonzero(pole.any(axis=0))
        if len(cols):
            tops = pole.argmax(axis=0)
            pick = rng.choice(cols, size=min(n, len(cols)), replace=False)
            return [(int(tops[c]), int(c)) for c in pick]
    cand = np.flatnonzero(~sky[: h // 2])
    if not len(cand):
        return []
    pick = rng.choice(cand, size=min(n, len(cand)), replace=False)
    return [(int(p // w), int(p % w)) for p in pick]


def _ground_depth(h, w):
    """Distance of each row on a flat road, from the row alone (used when no depth is given):
    2 m at the bottom row, growing towards the horizon at 45% of the height."""
    y = np.arange(h, dtype=np.float32)[:, None]
    hz = 0.45 * h
    d = 2.0 * (h - hz) / np.maximum(y - hz, 1e-3)
    return np.broadcast_to(np.clip(np.where(y > hz, d, MAX_DEPTH), 2.0, MAX_DEPTH), (h, w))


def night(img, rng, depth=None, label=None, brightness=0.06, tint=(1.25, 1.0, 0.85), headlight=0.8,
          head_d0=12.0, sky_glow=0.03, lamps=2, bloom=0.2, shot=0.03, read=0.008, blur=0.5):
    """Night with light sources. Ambient light is dim everywhere (`brightness`, `tint`).
    Headlights light the road ahead: headlight / (1 + (d / head_d0)^2) inside a soft cone at
    the bottom centre, so near surfaces are lit and far ones are dark. The sky (label 10) turns
    near-black blue with a faint orange glow (`sky_glow`) at the horizon. Traffic lights
    (label 6) emit, `lamps` street lamps glow (on pole tops if label 5 is given), and bloom
    spreads the brightest light. Without depth the distance comes from the image row; without
    label the sky comes from depth. Sensor noise and blur as in night_simple. Uses rng only."""
    h, w = img.shape[:2]
    for name, a in (("depth", depth), ("label", label)):
        if a is not None and np.shape(a) != (h, w):
            raise ValueError(f"{name} shape {np.shape(a)} does not match image {(h, w)}")
    lin = _LIN_LUT[img]
    d = _ground_depth(h, w) if depth is None else np.asarray(depth, np.float32)
    if label is not None:
        label = np.asarray(label)
        sky = label == SKY
    elif depth is not None:
        sky = d >= 0.95 * MAX_DEPTH
    else:
        sky = np.zeros((h, w), bool)

    # Ambient light everywhere, plus headlight light that falls off with distance in a cone.
    yy = np.arange(h, dtype=np.float32)[:, None]
    xx = np.arange(w, dtype=np.float32)[None, :]
    cone = np.exp(-((xx + 0.5 - w / 2) / (0.35 * w)) ** 2 - ((h - yy) / (0.6 * h)) ** 2)
    head = headlight * cone / (1 + (d / head_d0) ** 2)
    light = brightness * np.asarray(tint, np.float32) + head[..., None] * HEAD_COLOUR
    lit = lin * light

    if sky.any():  # near-black sky with a faint urban glow near the horizon
        s = cv2.GaussianBlur(sky.astype(np.float32), (0, 0), 1.0)[..., None]
        glow = (sky_glow * np.exp(-((yy - 0.45 * h) / (0.15 * h)) ** 2))[..., None]
        lit = lit * (1 - s) + s * (SKY_DARK + glow * SKY_GLOW)

    if label is not None:  # traffic lights emit: their day colour, made brighter
        tl = label == TRAFFIC_LIGHT
        lit[tl] = np.maximum(lit[tl], lin[tl] * TL_EMISSION)

    for cy, cx in _lamp_sites(int(lamps), label, sky, h, w, rng) if lamps > 0 else []:
        s = rng.uniform(0.006, 0.014) * w                 # halo radius, px
        k = rng.uniform(0.6, 1.2)                         # lamp brightness
        _add_light(lit, cy, cx, s, 0.06 * k * LAMP_COLOUR)
        _add_light(lit, cy, cx, 0.35 * s, 1.0 * k * LAMP_COLOUR)

    if bloom > 0:  # glare: blur the brightest light at quarter resolution and add it back
        hot = np.maximum(lit - 0.6, 0)
        small = cv2.GaussianBlur(cv2.resize(hot, (w // 4, h // 4), interpolation=cv2.INTER_AREA), (0, 0), 3)
        lit = lit + bloom * cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)

    noise = rng.standard_normal(lit.shape).astype(np.float32)
    lit = lit + noise * np.sqrt(shot ** 2 * np.clip(lit, 0, None) + read ** 2)
    if blur > 0:
        lit = cv2.GaussianBlur(lit, (0, 0), blur)
    return linear_to_srgb(lit)


def rain(img, density, length, angle, strength, haze, darken, rng):
    """Rain streaks (density per pixel, length px, angle deg from vertical), plus haze and darkening."""
    h, w = img.shape[:2]
    x = img.astype(np.float32) / 255.0 * darken
    x = x * (1 - haze) + haze * 0.75                      # rain haze towards light grey
    x = cv2.GaussianBlur(x, (0, 0), 0.7)
    streaks = cv2.filter2D(_particles(h, w, density, 0.6, rng), -1, _line_kernel(length, angle))
    streaks = np.clip(streaks / max(float(np.percentile(streaks, 99.9)), 1e-6), 0, 1) * strength
    x = 1 - (1 - x) * (1 - streaks[..., None])            # screen blend: streaks only brighten
    return _to_uint8(x)


def snow(img, density, flake, haze, brighten, saturation, rng):
    """Snowfall: small far flakes and fewer large near flakes, haze, brighter, desaturated."""
    h, w = img.shape[:2]
    x = img.astype(np.float32) / 255.0
    grey = x.mean(axis=2, keepdims=True)
    x = grey + (x - grey) * saturation
    x = np.clip(x * brighten, 0, 1)
    x = x * (1 - haze) + haze * 0.9
    angle = rng.uniform(-30, 30)
    far = cv2.filter2D(_particles(h, w, density, 0.6 * flake, rng), -1, _line_kernel(3, angle))
    near = cv2.filter2D(_particles(h, w, density / 8, 1.8 * flake, rng), -1, _line_kernel(5, angle))
    flakes = np.clip(0.8 * far / max(float(far.max()), 1e-6) + near / max(float(near.max()), 1e-6), 0, 1)
    x = x * (1 - flakes[..., None]) + 0.95 * flakes[..., None]
    return _to_uint8(x)


def fda(img, target, beta):
    """Swap the centred (2b+1)x(2b+1) low-frequency amplitude block, b = floor(beta min(h, w))."""
    h, w = img.shape[:2]
    if target.shape[:2] != (h, w):
        target = cv2.resize(target, (w, h), interpolation=cv2.INTER_AREA)
    src = np.fft.fftshift(np.fft.fft2(img.astype(np.float32), axes=(0, 1)), axes=(0, 1))
    trg = np.fft.fftshift(np.fft.fft2(target.astype(np.float32), axes=(0, 1)), axes=(0, 1))
    amp, phase = np.abs(src), np.angle(src)
    b = int(np.floor(beta * min(h, w)))
    cy, cx = h // 2, w // 2
    box = (slice(cy - b, cy + b + 1), slice(cx - b, cx + b + 1))
    amp[box] = np.abs(trg)[box]
    out = np.fft.ifft2(np.fft.ifftshift(amp * np.exp(1j * phase), axes=(0, 1)), axes=(0, 1)).real
    return np.clip(out + 0.5, 0, 255).astype(np.uint8)


def color_jitter(img, rng, strength=0.5):
    """Brightness, contrast and saturation, each by a factor in 1 +- strength, in random order.

    Same operations as torchvision's ColorJitter. VainF trained the weights we start from
    with ColorJitter(brightness=0.5, contrast=0.5, saturation=0.5), hence the default.
    """
    gray = lambda x: x @ np.array([0.2989, 0.587, 0.114], np.float32)
    out = img.astype(np.float32)
    for op in rng.permutation(3):
        f = rng.uniform(1 - strength, 1 + strength)
        if op == 0:      # brightness: towards black
            out = f * out
        elif op == 1:    # contrast: towards the image's mean gray
            out = f * out + (1 - f) * gray(out).mean()
        else:            # saturation: towards each pixel's gray
            out = f * out + (1 - f) * gray(out)[..., None]
        out = np.clip(out, 0, 255)
    return (out + 0.5).astype(np.uint8)


class MatchMean:
    """Shift an image, one constant per channel, so that its mean colour becomes target.

    The test-time counterpart of fda with beta 0. Takes SegDataset's augment arguments, so
    that a test set can pass through it; evaluate_matched.py uses it that way.
    """

    needs_depth = False

    def __init__(self, target):
        self.target = np.asarray(target, np.float32)

    def __call__(self, img, depth=None, label=None):
        shift = self.target - img.reshape(-1, 3).mean(0)
        return np.clip(img + shift + 0.5, 0, 255).astype(np.uint8), "matched"


# ---------------------------------------------------------------- random augmentation

class WeatherAugment:
    """Apply one randomly chosen effect with probability p, with random strength.

    fda_targets: images (paths or arrays) of the real target domain, e.g. unlabeled ACDC
    train images; needed only for "fda". A random window of the crop's size is taken from
    each, so target and crop keep the same pixel scale (resizing would shift frequencies).
    fog_beta: (min, max) of the fog density in 1/m, sampled log-uniformly. Foggy Cityscapes
    uses 0.005-0.02 (visibility 600-150 m); our default goes up to 0.04 (75 m).
    fda_beta: (min, max) of the FDA band, sampled uniformly. From 0.03 on, flat regions of
    a 512 px crop turn blotchy (see show_fda.py).
    effect_weights / fda_weights: relative weights of the effects / of the FDA targets (one per
    item; e.g. 2 for night). None draws uniformly, with the same random calls as before these
    options existed, so earlier runs stay reproducible.
    """

    EFFECTS = ("fog", "night", "rain", "snow", "fda", "night_simple", "jitter")

    def __init__(self, effects=("fog", "night", "rain", "snow"), p=0.5, fda_targets=None,
                 fog_beta=(0.005, 0.04), fda_beta=(0.005, 0.02), effect_weights=None, fda_weights=None):
        unknown = set(effects) - set(self.EFFECTS)
        if unknown:
            raise ValueError(f"unknown effects {unknown}")
        if "fda" in effects and not fda_targets:
            raise ValueError("fda needs fda_targets (real target-domain images)")
        if not 0 < fog_beta[0] <= fog_beta[1]:
            raise ValueError(f"fog_beta must be 0 < min <= max, got {fog_beta}")
        self.effects, self.p, self.fda_targets = tuple(effects), p, list(fda_targets or [])
        self.fog_beta, self.fda_beta = tuple(fog_beta), tuple(fda_beta)
        self.effect_p = self._probabilities(effect_weights, len(self.effects), "effect_weights")
        self.fda_p = self._probabilities(fda_weights, len(self.fda_targets), "fda_weights")

    @staticmethod
    def _probabilities(weights, n, name):
        if weights is None:
            return None
        w = np.asarray(weights, dtype=np.float64)
        if w.shape != (n,) or (w < 0).any() or w.sum() <= 0:
            raise ValueError(f"{name} needs {n} non-negative weights, got {weights}")
        return w / w.sum()

    @property
    def needs_depth(self):
        # Fog needs depth; night uses it for the headlight falloff (it can fall back to a
        # flat-road estimate, but every Cityscapes item has a real depth map).
        return "fog" in self.effects or "night" in self.effects

    def __call__(self, img, depth=None, label=None):
        # Seed from torch so DataLoader workers differ and torch.manual_seed reproduces runs.
        rng = np.random.default_rng(int(torch.randint(0, 2 ** 31 - 1, ())))
        if rng.random() >= self.p:
            return img, "clear"
        k = rng.integers(len(self.effects)) if self.effect_p is None else rng.choice(len(self.effects), p=self.effect_p)
        name = self.effects[k]
        if name == "fog":
            if depth is None:
                raise ValueError("fog needs a depth map")
            out = fog(img, depth, beta=np.exp(rng.uniform(*np.log(self.fog_beta))),
                      airlight=rng.uniform(0.70, 0.92) * np.array([0.97, 0.99, 1.0]))
        elif name == "night":  # depth and label are optional; without them it degrades gracefully
            warm = rng.uniform(-0.1, 0.35)
            out = night(img, rng=rng, depth=depth, label=label,
                        brightness=np.exp(rng.uniform(np.log(0.03), np.log(0.12))),
                        tint=(1 + warm, 1.0, 1 - 0.6 * warm), headlight=rng.uniform(0.5, 1.2),
                        head_d0=rng.uniform(8.0, 20.0), sky_glow=rng.uniform(0.0, 0.05),
                        lamps=int(rng.integers(0, 5)), bloom=rng.uniform(0.1, 0.4),
                        shot=rng.uniform(0.01, 0.05), read=rng.uniform(0.003, 0.015),
                        blur=rng.uniform(0, 1.0))
        elif name == "night_simple":
            warm = rng.uniform(-0.1, 0.35)
            out = night_simple(img, brightness=np.exp(rng.uniform(np.log(0.06), np.log(0.3))),
                               tint=(1 + warm, 1.0, 1 - 0.6 * warm), shot=rng.uniform(0.01, 0.05),
                               read=rng.uniform(0.003, 0.015), blur=rng.uniform(0, 1.0), rng=rng)
        elif name == "rain":
            out = rain(img, density=rng.uniform(0.002, 0.008), length=rng.uniform(12, 40),
                       angle=rng.uniform(-20, 20), strength=rng.uniform(0.3, 0.7),
                       haze=rng.uniform(0.05, 0.25), darken=rng.uniform(0.7, 0.95), rng=rng)
        elif name == "snow":
            out = snow(img, density=rng.uniform(0.002, 0.008), flake=rng.uniform(0.8, 1.5),
                       haze=rng.uniform(0.05, 0.25), brighten=rng.uniform(1.0, 1.25),
                       saturation=rng.uniform(0.5, 0.9), rng=rng)
        elif name == "jitter":
            out = color_jitter(img, rng)
        else:
            j = (rng.integers(len(self.fda_targets)) if self.fda_p is None
                 else rng.choice(len(self.fda_targets), p=self.fda_p))
            target = self.fda_targets[j]
            if not isinstance(target, np.ndarray):
                target = cv2.cvtColor(cv2.imread(str(target), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
            out = fda(img, random_crop(target, *img.shape[:2], rng), beta=rng.uniform(*self.fda_beta))
        return out, name

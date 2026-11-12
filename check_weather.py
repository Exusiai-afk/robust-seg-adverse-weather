"""Unit tests for weather.py (no data, no GPU needed).

    python check_weather.py
"""
import numpy as np
import torch

from weather import (EGO_DEPTH, MAX_DEPTH, MatchMean, WeatherAugment, color_jitter, depth_from_disparity,
                     fda, fog, random_crop, linear_to_srgb, night, night_simple, rain, snow, srgb_to_linear)

rng0 = np.random.default_rng(0)


def image(h=96, w=160):
    """Smooth test image with some texture."""
    y, x = np.mgrid[0:h, 0:w]
    img = np.stack([x * 255 // w, y * 255 // h, (x + y) * 127 // (h + w) + 64], axis=-1)
    img = img + rng0.integers(-20, 21, img.shape)
    return np.clip(img, 0, 255).astype(np.uint8)


def check_color_and_depth():
    v = np.arange(256, dtype=np.uint8)
    assert np.array_equal(linear_to_srgb(srgb_to_linear(v)), v), "sRGB round trip"

    B, fx = 0.2, 2000.0
    disp = np.full((40, 60), 257, np.uint16)          # d = (257 - 1) / 256 = 1 px -> 400 m
    disp[10:20, 10:20] = 0                            # a hole inside an object
    disp[20:30, :6] = 0                               # stereo has no data at the left border
    sky = np.zeros((40, 60), bool)
    sky[:5] = True                                    # top rows are sky
    sky[5:8, :3] = True
    disp[5:8, 3:5] = 0                                # a hole next to the sky must not take 1000 m
    ego = np.zeros((40, 60), bool)
    ego[-3:] = True                                   # the car's bonnet
    depth = depth_from_disparity(disp, B, fx, sky=sky, ego=ego)
    assert np.allclose(depth[30, 30], B * fx) and np.all(depth[sky] == MAX_DEPTH)
    assert np.allclose(depth[10:20, 10:20], B * fx), "hole filled from its row"
    assert np.allclose(depth[20:30, :6], B * fx), "left border filled from the right"
    assert np.allclose(depth[5:8, 3:5], B * fx), "sky is not used to fill holes"
    assert np.all(depth[-3:] == EGO_DEPTH)

    # Unmeasured rows at the top and bottom (as in Cityscapes) copy the nearest measured row,
    # so labelled objects there are not pushed to MAX_DEPTH; sky stays at MAX_DEPTH.
    ramp = np.repeat(((np.arange(40) + 1) * 256 + 1).astype(np.uint16)[:, None], 60, 1)  # d = row + 1 px
    ramp[:4] = 0
    ramp[-6:] = 0
    sky = np.zeros((40, 60), bool)
    sky[:4, :30] = True
    depth = depth_from_disparity(ramp, B, fx, sky=sky)
    assert np.allclose(depth[:4, 30:], B * fx / 5) and np.all(depth[:4, :30] == MAX_DEPTH), "top band"
    assert np.allclose(depth[-6:], B * fx / 34), "bottom band copies the last measured row"
    assert np.all(depth_from_disparity(np.zeros((5, 5), np.uint16), B, fx) == MAX_DEPTH)

    # An occlusion hole between a near object (d = 8 px, 50 m) and the background (400 m)
    # belongs to the background.
    row = np.full((1, 20), 257, np.uint16)
    row[0, :8] = 8 * 256 + 1
    row[0, 8:12] = 0
    assert np.allclose(depth_from_disparity(row, B, fx)[0, 8:12], B * fx)
    # The unreliable left band gets the median of the next columns, not its own noise.
    band = np.full((30, 40), 257, np.uint16)
    band[:, :8] = rng0.integers(2, 4000, (30, 8))     # junk disparities at the border
    band[12, 8:12] = 2                                # one noisy row right next to the band
    filled = depth_from_disparity(band, B, fx, left_band=8)
    assert np.allclose(filled[:, :8], B * fx), "left band from the median of the next columns"
    disp2 = np.full((4, 4), 513, np.uint16)           # d = 2 px -> half the depth
    assert np.allclose(depth_from_disparity(disp2, B, fx), B * fx / 2)
    print("colour conversion and depth OK")


def check_effects():
    img = image()
    h, w = img.shape[:2]

    # Fog: no effect at depth 0, the airlight itself far away, monotonic in between.
    assert np.abs(fog(img, np.zeros((h, w)), 0.02, 0.8).astype(int) - img).max() <= 1
    far = fog(img, np.full((h, w), MAX_DEPTH), 0.02, 0.8)
    assert np.abs(far.astype(int) - round(0.8 * 255)).max() <= 1
    grey = np.full((h, w, 3), 60, np.uint8)
    ramp = np.tile(np.linspace(0, 300, w, dtype=np.float32), (h, 1))
    row = fog(grey, ramp, 0.01, 0.9)[0, :, 0].astype(int)
    assert np.all(np.diff(row) >= 0) and row[-1] > row[0] + 50, "fog thickens with distance"

    # Rain and snow: same shape and dtype, visible change, deterministic for a seed.
    for fn, kw in ((rain, dict(density=0.005, length=20, angle=10, strength=0.6, haze=0.1, darken=0.85)),
                   (snow, dict(density=0.005, flake=1.0, haze=0.1, brighten=1.1, saturation=0.7))):
        a = fn(img, rng=np.random.default_rng(3), **kw)
        assert a.shape == img.shape and a.dtype == np.uint8
        assert np.abs(a.astype(int) - img).mean() > 3
        assert np.array_equal(a, fn(img, rng=np.random.default_rng(3), **kw))

    # FDA: identity when the target is the source; mean colour (DC) taken from the target.
    assert np.abs(fda(img, img, 0.05).astype(int) - img).max() <= 1
    target = np.clip(image()[::-1].astype(int) // 2 + 30, 0, 255).astype(np.uint8)
    out = fda(img, target, 0.02)
    assert np.allclose(out.reshape(-1, 3).mean(0), target.reshape(-1, 3).mean(0), atol=1.5)
    # beta 0 swaps the mean alone: one constant shift per channel, apart from clipping.
    mean_only = fda(img, target, 0.0)
    shift = target.reshape(-1, 3).mean(0) - img.reshape(-1, 3).mean(0)
    unclipped = (mean_only > 0) & (mean_only < 255)
    assert (np.abs(mean_only.astype(float) - img - shift)[unclipped]).max() <= 1
    big = fda(img, target, 0.2)
    low = lambda x: np.abs(np.fft.fft2(x.astype(float), axes=(0, 1)))[:3, :3]
    assert np.abs(low(big) - low(target)).sum() < np.abs(low(img) - low(target)).sum()
    print("effects OK")


def check_night():
    img = image()
    h, w = img.shape[:2]

    # night_simple: darker, deterministic for a seed, random across seeds.
    kw = dict(brightness=0.1, tint=(1.2, 1.0, 0.9), shot=0.03, read=0.01, blur=0.5)
    a = night_simple(img, rng=np.random.default_rng(1), **kw)
    assert a.mean() < 0.6 * img.mean()
    assert np.array_equal(a, night_simple(img, rng=np.random.default_rng(1), **kw))
    assert not np.array_equal(a, night_simple(img, rng=np.random.default_rng(2), **kw))

    # A driving scene: sky (label 10, 1000 m) at the top, a pole and a traffic light, far
    # ground (80 m) above the road, and the road right in front of the car (4 m).
    depth = np.full((h, w), 80.0, np.float32)
    depth[h // 2:] = 4.0
    depth[:h // 3] = MAX_DEPTH
    label = np.zeros((h, w), np.uint8)
    label[:h // 3] = 10
    label[h // 3:h // 2, 20] = 5
    label[h // 3 + 2:h // 3 + 8, 60:66] = 6
    sky = label == 10

    full = night(img, rng=np.random.default_rng(1), depth=depth, label=label)
    assert full.shape == img.shape and full.dtype == np.uint8
    assert full.mean() < img.mean(), "night is darker than the day image"
    assert np.array_equal(full, night(img, rng=np.random.default_rng(1), depth=depth, label=label))
    assert not np.array_equal(full, night(img, rng=np.random.default_rng(2), depth=depth, label=label))

    # The sky is much darker than in night_simple.
    bright = np.full((h, w, 3), 200, np.uint8)
    new = night(bright, rng=np.random.default_rng(1), depth=depth, label=label)
    old = night_simple(bright, brightness=0.12, tint=(1.0, 1.0, 1.0), shot=0.03, read=0.008,
                       blur=0.5, rng=np.random.default_rng(1))
    assert new[sky].mean() < 0.5 * old[sky].mean(), (new[sky].mean(), old[sky].mean())

    # Headlights: the road in front is brighter than the far ground. Without them the two are
    # equal. (No noise, blur or bloom here, so only the lighting differs.)
    flat = np.full((h, w, 3), 128, np.uint8)
    near = (slice(3 * h // 4, h), slice(w // 2 - 10, w // 2 + 10))
    far = (slice(h // 3 + 4, h // 2 - 2), slice(w // 2 - 10, w // 2 + 10))
    quiet = dict(shot=0.0, read=0.0, blur=0.0, bloom=0.0, lamps=0)
    lit = night(flat, rng=np.random.default_rng(1), depth=depth, **quiet)
    dark = night(flat, rng=np.random.default_rng(1), depth=depth, headlight=0.0, **quiet)
    assert lit[near].mean() > lit[far].mean() + 30, "near road is lit by the headlights"
    assert abs(dark[near].mean() - dark[far].mean()) < 1, "without headlights the road is uniform"

    # Traffic lights are emissive: a red light stays bright, far brighter than without the label.
    grey = np.full((h, w, 3), 60, np.uint8)
    tl_label = np.zeros((h, w), np.uint8)
    tl_label[10:16, 100:106] = 6
    red = grey.copy()
    red[10:16, 100:106] = (200, 30, 30)
    patch = (slice(10, 16), slice(100, 106))
    on = night(red, rng=np.random.default_rng(1), label=tl_label, **quiet)
    off = night(red, rng=np.random.default_rng(1), **quiet)
    assert on[patch][..., 0].mean() > off[patch][..., 0].mean() + 100, "traffic light emits"

    # A street lamp on top of a pole glows.
    pole = np.zeros((h, w), np.uint8)
    pole[40:60, 20] = 5
    lamp = night(grey, rng=np.random.default_rng(1), label=pole, **dict(quiet, lamps=1))
    none = night(grey, rng=np.random.default_rng(1), label=pole, **quiet)
    region = (slice(30, 50), slice(10, 30))
    assert lamp[region].max() > none[region].max() + 50, "street lamp on the pole top glows"

    # Works without depth and/or label.
    for dep, lab in ((None, None), (depth, None), (None, label), (depth, label)):
        out = night(img, rng=np.random.default_rng(4), depth=dep, label=lab)
        assert out.shape == img.shape and out.dtype == np.uint8 and out.mean() < img.mean()
    print("night OK")


def check_augment():
    img, depth = image(), np.full((96, 160), 50.0, np.float32)
    assert WeatherAugment(p=0.0)(img, depth)[1] == "clear"

    aug = WeatherAugment(p=1.0)
    names = set()
    torch.manual_seed(0)
    for _ in range(40):
        out, name = aug(img, depth)
        assert name in aug.effects and out.shape == img.shape and not np.array_equal(out, img)
        names.add(name)
    assert names == set(aug.effects), names

    torch.manual_seed(7)
    a = aug(img, depth)
    torch.manual_seed(7)
    b = aug(img, depth)
    assert a[1] == b[1] and np.array_equal(a[0], b[0]), "reproducible under torch.manual_seed"

    fda_aug = WeatherAugment(effects=("fda",), p=1.0, fda_targets=[image()[::-1].copy()])
    assert fda_aug(img)[1] == "fda" and not fda_aug.needs_depth
    # A larger target is cropped to the image size, not resized.
    yy, xx = np.mgrid[:200, :250]
    big = np.stack([yy, xx, 0 * xx], 2).astype(np.uint8)
    win = random_crop(big, 96, 160, np.random.default_rng(0))
    y0, x0 = int(win[0, 0, 0]), int(win[0, 0, 1])
    assert np.array_equal(win, big[y0:y0 + 96, x0:x0 + 160])
    assert random_crop(img, 500, 500, np.random.default_rng(0)) is img, "too small: left to fda() to resize"
    out, name = WeatherAugment(effects=("fda",), p=1.0, fda_targets=[big])(img)
    assert name == "fda" and out.shape == img.shape
    label = np.zeros((96, 160), np.uint8)
    label[:30] = 10
    out, name = WeatherAugment(effects=("night",), p=1.0)(img, depth, label)
    assert name == "night" and out.shape == img.shape and out.dtype == np.uint8
    out, name = WeatherAugment(effects=("night_simple",), p=1.0)(img)
    assert name == "night_simple" and out.shape == img.shape

    def fog_change(beta):  # mean change over a few draws (airlight is random too)
        aug = WeatherAugment(effects=("fog",), p=1.0, fog_beta=beta)
        torch.manual_seed(3)
        return np.mean([np.abs(aug(img, depth)[0].astype(int) - img).mean() for _ in range(5)])
    assert fog_change((0.001, 0.002)) < fog_change((0.005, 0.02)) < fog_change((0.05, 0.1)), "fog_beta sets density"
    for bad in (lambda: WeatherAugment(effects=("fda",)),             # no targets
                lambda: WeatherAugment(effects=("hail",)),            # unknown effect
                lambda: WeatherAugment(fog_beta=(0.02, 0.01)),        # min > max
                lambda: WeatherAugment(effects=("fog",), p=1.0)(img)):  # fog without depth
        try:
            bad()
            raise AssertionError("should have raised")
        except ValueError:
            pass
    print("WeatherAugment OK")


class FixedDraws:
    """Stands in for a random generator: the operations in a given order, with given factors."""

    def __init__(self, order, factors):
        self.order, self.factors = order, iter(factors)

    def permutation(self, n):
        return self.order

    def uniform(self, low, high):
        return next(self.factors)


def check_jitter():
    from torchvision.transforms import functional as TF
    img = image()
    tensor = torch.from_numpy(img).permute(2, 0, 1)
    assert np.array_equal(color_jitter(img, np.random.default_rng(0), strength=0.0), img), "factor 1 changes nothing"
    for op, fn in enumerate((TF.adjust_brightness, TF.adjust_contrast, TF.adjust_saturation)):
        for f in (0.5, 0.8, 1.3, 1.5):
            ours = color_jitter(img, FixedDraws([op, (op + 1) % 3, (op + 2) % 3], [f, 1.0, 1.0]))
            theirs = fn(tensor, f).permute(1, 2, 0).numpy()
            assert np.abs(ours.astype(int) - theirs).max() <= 2, (fn.__name__, f)
    flat = color_jitter(img, FixedDraws([1, 0, 2], [0.0, 1.0, 1.0]))
    assert (flat == flat[0, 0]).all(), "contrast 0 is one flat colour"
    gray = color_jitter(img, FixedDraws([2, 0, 1], [0.0, 1.0, 1.0]))
    assert np.array_equal(gray[..., 0], gray[..., 1]) and np.array_equal(gray[..., 1], gray[..., 2]), "saturation 0 is gray"

    aug = WeatherAugment(effects=("jitter",), p=1.0)
    out, name = aug(img)
    assert name == "jitter" and out.shape == img.shape and out.dtype == np.uint8
    assert not aug.needs_depth and aug.fda_targets == [], "jitter uses no depth and no target images"
    torch.manual_seed(7)
    a = aug(img)[0]
    torch.manual_seed(7)
    assert np.array_equal(a, aug(img)[0]), "reproducible under torch.manual_seed"
    brightness = [aug(img)[0].mean() / img.mean() for _ in range(200)]
    assert 0.45 < min(brightness) and max(brightness) < 1.6 and 0.9 < np.mean(brightness) < 1.1, "centred on no change"
    print("jitter OK")


def check_match_mean():
    img = (image() // 2 + 60).astype(np.uint8)  # mid-tones, so nothing clips
    target = (100.0, 120.0, 90.0)
    out, name = MatchMean(target)(img)
    assert name == "matched" and out.shape == img.shape and out.dtype == np.uint8
    assert np.abs(out.reshape(-1, 3).mean(0) - target).max() < 0.6, "the mean becomes the target"
    diff = out.astype(int) - img
    assert all(diff[..., c].max() - diff[..., c].min() <= 1 for c in range(3)), "one constant per channel"
    assert np.array_equal(MatchMean(img.reshape(-1, 3).mean(0))(img)[0], img), "already there: no change"
    assert not MatchMean(target).needs_depth
    print("MatchMean OK")


if __name__ == "__main__":
    check_color_and_depth()
    check_effects()
    check_night()
    check_augment()
    check_jitter()
    check_match_mean()
    print("\nall weather checks passed")

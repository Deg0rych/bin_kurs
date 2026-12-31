"""Reference tests on small arrays. No network access or DIBCO download."""

import unittest
from fractions import Fraction

import numpy as np

from methods import apply_guard, contrasts, distance, moments, otsu, segment, shade


class MethodTests(unittest.TestCase):
    def test_contrast_by_enumeration(self):
        img = np.random.default_rng(2).integers(0, 256, (37, 35), dtype=np.uint8)
        a, b, c = contrasts(img, True)
        for y in range(12, img.shape[0] - 12):
            for x in range(12, img.shape[1] - 12):
                pair = []
                single = []
                z = int(img[y, x])
                for n in [3, 6, 9, 12]:
                    for dy, dx in [(0, n), (n, 0), (n, -n), (n, n)]:
                        left, right = int(img[y + dy, x + dx]) - z, int(img[y - dy, x - dx]) - z
                        single.extend([left, right])
                        pair.append(min(left, right))
                ij = (y - 12, x - 12)
                self.assertEqual([a[ij], b[ij]], sorted(pair, reverse=True)[:2])
                self.assertEqual(c[ij], sorted(single)[-2])
                self.assertEqual(
                    bool(max(a[ij] - 18, 17 * a[ij] - 3 * z) > 0),
                    bool(a[ij] > min(18, Fraction(3 * z, 17))),
                )

    def test_local_moments_and_edges(self):
        img = np.random.default_rng(12).integers(0, 256, (39, 42), dtype=np.uint8)
        windows = np.lib.stride_tricks.sliding_window_view(np.pad(img, 12, mode="edge"), (25, 25))
        m, s = moments(img)
        np.testing.assert_allclose(m, windows.mean(axis=(-1, -2)), atol=1e-10)
        np.testing.assert_allclose(s, windows.std(axis=(-1, -2)), atol=1e-10)
        sv = img <= m * (1 + 0.2 * (s / 128 - 1))
        out = segment(img)
        self.assertFalse(np.any(out & ~sv))
        rim = np.ones_like(sv)
        rim[12:-12, 12:-12] = False
        np.testing.assert_array_equal(out[rim], sv[rim])

    def test_monotone_background(self):
        rng = np.random.default_rng(88)
        for n in [(0, 1), (1, 1), (1, -4), (-2, 3)]:
            for w in (0, 12, 48):
                text = rng.random((71, 63)) < 0.35
                image = shade(np.where(text, 53, 216), distance(text.shape, n), w)
                image = (image + rng.integers(-9, 10, size=image.shape)).astype("uint8")
                a = apply_guard(np.ones_like(text), contrasts(image)[0])
                self.assertFalse((a & ~text)[12:-12, 12:-12].any())

    def test_strict_inequality_and_pair(self):
        image = np.full((25, 25), 110, dtype="uint8")
        image[12, [9, 15]] = 128

        def keep():
            return apply_guard(np.ones_like(image, dtype=bool), contrasts(image)[0])[12, 12]

        self.assertFalse(keep())
        image[12, [9, 15]] = 129
        self.assertTrue(keep())
        image[12, 9] = 110
        image[12, 18] = 129
        self.assertFalse(keep())

    def test_global_by_exhaustive_search(self):
        for seed in range(8):
            a = np.random.default_rng(seed).integers(0, 256, (14, 16), dtype=np.uint8)

            def criterion(t):
                x, y = a[a <= t], a[a > t]
                if len(y) == 0 or len(x) == 0:
                    return Fraction(0)
                return (
                    len(x)
                    * len(y)
                    * (Fraction(int(x.sum()), len(x)) - Fraction(int(y.sum()), len(y))) ** 2
                )

            threshold = max(range(256), key=criterion)
            np.testing.assert_array_equal(otsu(a), a <= threshold)


if __name__ == "__main__":
    unittest.main()

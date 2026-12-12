"""Run: python test_part_a.py. Tests only Ilan's functions, not main()."""
import unittest
from pathlib import Path
from unittest.mock import patch

import matplotlib
matplotlib.use("Agg")  # Save plots without opening windows.
import cv2
import numpy as np
import particle_filter as pf


class TestPartA(unittest.TestCase):
    def test_prediction(self):
        """With Gaussian noise disabled, position advances by velocity."""
        state = np.array([[100], [80], [10], [20], [2], [-1]])
        with patch.object(np.random, "normal", return_value=0.0):
            result = pf.predict_particles(state)
        np.testing.assert_allclose(result, [[102], [79], [10], [20], [2], [-1]])
        self.assertTrue(np.issubdtype(result.dtype, np.floating))

    def test_resampling(self):
        """Known uniform draws select columns 0, 2, 2, including the CDF tail."""
        state = np.arange(18, dtype=float).reshape(6, 3)
        draws = np.array([0.1, 0.8, 1 - 1e-15])
        with patch.object(np.random, "uniform", return_value=draws):
            result = pf.sample_particles(state, np.array([0.2, 0.5, 1 - 1e-12]))
        np.testing.assert_array_equal(result, state[:, [0, 2, 2]])

    def test_boxes_and_saved_image(self):
        """Check the ordinary mean box, max-weight box, and saved demo PNG."""
        image = cv2.imread(str(Path(pf.IMAGE_DIR_PATH) / "001.png"))
        self.assertIsNotNone(image, "Could not load Images/001.png")
        state = np.array([[280, 300, 320], [130, 140, 150],
                          [10, 16, 22], [30, 40, 50], [0, 0, 0], [0, 0, 0]])
        output = Path(pf.RESULTS) / "test_part_a-1.png"
        output.unlink(missing_ok=True)  # A stale image must not count as a pass.
        mean, best = pf.show_particles(image, state, np.array([0.1, 0.2, 0.7]),
                                       1, "test_part_a", {}, {})
        np.testing.assert_allclose(mean[1], [284, 100, 32, 80])
        np.testing.assert_allclose(best[1], [298, 100, 44, 100])
        self.assertTrue(output.is_file(), "Demo PNG was not saved")
        self.assertIsNotNone(cv2.imread(str(output)), "Demo PNG is unreadable")


if __name__ == "__main__":
    unittest.main(verbosity=2)

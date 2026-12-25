import numpy as np

from alignator import imageio as io, sky


def test_umlaut_paths(tmp_path):
    d = tmp_path / "Bäume über München"
    img = np.random.default_rng(0).random((40, 60, 3)).astype(np.float32)
    for name in ("a.png", "a.jpg", "a.tif", "a.fits"):
        io.write_image(str(d / name), img)
        assert io.read_image(str(d / name)).shape == img.shape
    assert sky.load_mask(str(d / "a.png"), (60, 40)).shape == (40, 60)

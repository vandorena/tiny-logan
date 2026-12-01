import numpy as np

from pipeline.geo import AOI, Camera, ecef_to_lla, lla_to_ecef


def rand_pts(n=500, seed=0):
    r = np.random.default_rng(seed)
    lat = r.uniform(AOI["lat_min"], AOI["lat_max"], n)
    lon = r.uniform(AOI["lon_min"], AOI["lon_max"], n)
    h = r.uniform(-30, 300, n)
    return lat, lon, h


def test_ecef_roundtrip():
    lat, lon, h = rand_pts()
    la, lo, hh = ecef_to_lla(lla_to_ecef(lat, lon, h))
    assert np.abs(la - lat).max() < 1e-9
    assert np.abs(lo - lon).max() < 1e-9
    assert np.abs(hh - h).max() < 1e-4


def test_px_roundtrip_sub_tenth_pixel():
    cam = Camera()
    lat, lon, h = rand_pts()
    x, y, _ = cam.lla_to_px(lat, lon, h)
    la, lo = cam.px_to_lla(x, y, h)
    x2, y2, _ = cam.lla_to_px(la, lo, h)
    assert np.hypot(x2 - x, y2 - y).max() < 0.1


def test_origin_is_pixel_zero():
    cam = Camera()
    x, y, d = cam.lla_to_px(*cam.origin)
    assert abs(x) < 1e-6 and abs(y) < 1e-6 and abs(d) < 1e-6


def test_height_shifts_screen_up():
    cam = Camera()
    lat, lon, _ = cam.origin
    _, y0, _ = cam.lla_to_px(lat, lon, 0.0)
    _, y1, _ = cam.lla_to_px(lat, lon, 100.0)
    assert np.isclose(y0 - y1, 100 * cam.px_per_m_height, rtol=1e-3)


def test_heading_west_puts_downtown_far():
    # Looking west from the harbour, downtown (W of Logan) should be higher on screen (smaller y)
    cam = Camera()
    _, y_logan, _ = cam.lla_to_px(42.3656, -71.0096, 0)
    _, y_fidi, _ = cam.lla_to_px(42.3555, -71.0565, 0)
    assert y_fidi < y_logan

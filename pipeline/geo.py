"""Shared projection math: WGS84 -> ECEF -> local ENU -> orthographic map pixels.

One fixed camera for the whole map (one angle). Pixel x grows right, y grows down.
The same math is ported to viewer/src/geo.ts; keep them in sync.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

# WGS84
A = 6378137.0
F = 1 / 298.257223563
E2 = F * (2 - F)


def lla_to_ecef(lat, lon, h):
    """Degrees, degrees, metres (ellipsoidal) -> ECEF metres. Works on arrays."""
    lat, lon = np.radians(lat), np.radians(lon)
    n = A / np.sqrt(1 - E2 * np.sin(lat) ** 2)
    x = (n + h) * np.cos(lat) * np.cos(lon)
    y = (n + h) * np.cos(lat) * np.sin(lon)
    z = (n * (1 - E2) + h) * np.sin(lat)
    return np.stack([x, y, z], axis=-1)


def ecef_to_lla(p):
    """ECEF -> (lat, lon, h) via Bowring's iteration (sub-mm at city scale)."""
    p = np.asarray(p, dtype=np.float64)
    x, y, z = p[..., 0], p[..., 1], p[..., 2]
    lon = np.arctan2(y, x)
    r = np.hypot(x, y)
    lat = np.arctan2(z, r * (1 - E2))
    for _ in range(5):
        n = A / np.sqrt(1 - E2 * np.sin(lat) ** 2)
        h = r / np.cos(lat) - n
        lat = np.arctan2(z, r * (1 - E2 * n / (n + h)))
    n = A / np.sqrt(1 - E2 * np.sin(lat) ** 2)
    h = r / np.cos(lat) - n
    return np.degrees(lat), np.degrees(lon), h


def _enu_basis(lat0, lon0):
    la, lo = np.radians(lat0), np.radians(lon0)
    e = np.array([-np.sin(lo), np.cos(lo), 0.0])
    n = np.array([-np.sin(la) * np.cos(lo), -np.sin(la) * np.sin(lo), np.cos(la)])
    u = np.array([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)])
    return np.stack([e, n, u])  # rows: E, N, U


@dataclass
class Camera:
    """Orthographic map camera.

    heading_deg: compass direction the camera looks toward (270 = due west, from over the harbour).
    tilt_deg: angle below horizontal (30).
    m_per_px: ground scale across the screen.
    origin: (lat, lon, ellipsoidal h) of the ENU origin, which is pixel (x0, y0).
    """

    origin: tuple[float, float, float] = (42.3656, -71.0096, 0.0)
    heading_deg: float = 270.0
    tilt_deg: float = 30.0
    m_per_px: float = 0.23
    x0: float = 0.0
    y0: float = 0.0
    _R: np.ndarray = field(init=False, repr=False)
    _o: np.ndarray = field(init=False, repr=False)

    def __post_init__(self):
        self._R = _enu_basis(self.origin[0], self.origin[1])
        self._o = lla_to_ecef(*self.origin)
        h, t = np.radians(self.heading_deg), np.radians(self.tilt_deg)
        fwd = np.array([np.sin(h), np.cos(h), 0.0])  # horizontal look dir (E, N, U)
        up = np.array([0.0, 0.0, 1.0])
        self.right = np.array([np.cos(h), -np.sin(h), 0.0])
        self.screen_up = np.sin(t) * fwd + np.cos(t) * up
        self.view_dir = np.cos(t) * fwd - np.sin(t) * up  # into the screen
        self.fwd = fwd

    # ENU <-> ECEF
    def ecef_to_enu(self, p):
        return (np.asarray(p) - self._o) @ self._R.T

    def enu_to_ecef(self, enu):
        return np.asarray(enu) @ self._R + self._o

    # ENU <-> pixel
    def enu_to_px(self, enu):
        enu = np.asarray(enu, dtype=np.float64)
        x = self.x0 + enu @ self.right / self.m_per_px
        y = self.y0 - enu @ self.screen_up / self.m_per_px
        depth = enu @ self.view_dir
        return x, y, depth

    def px_to_enu(self, x, y, up_m):
        """Inverse at a known height above the ENU plane (metres)."""
        x, y, up_m = np.broadcast_arrays(*(np.asarray(v, dtype=np.float64) for v in (x, y, up_m)))
        t = np.radians(self.tilt_deg)
        r = (x - self.x0) * self.m_per_px
        s = -(y - self.y0) * self.m_per_px  # = a*sin t + up*cos t
        a = (s - up_m * np.cos(t)) / np.sin(t)
        return r[..., None] * self.right + a[..., None] * self.fwd + up_m[..., None] * np.array([0, 0, 1.0])

    # lat/lon <-> pixel
    def lla_to_px(self, lat, lon, h=0.0):
        return self.enu_to_px(self.ecef_to_enu(lla_to_ecef(lat, lon, h)))

    def px_to_lla(self, x, y, h=0.0, iters=3):
        """Pixel + ellipsoidal height -> lat/lon. Iterates because ENU 'up' bends with curvature."""
        up = np.asarray(h, dtype=np.float64)
        for _ in range(iters):
            lat, lon, hh = ecef_to_lla(self.enu_to_ecef(self.px_to_enu(x, y, up)))
            up = up + (np.asarray(h) - hh)
        return lat, lon

    @property
    def px_per_m_height(self) -> float:
        """Screen-y shift per metre of height (planes, raised water)."""
        return np.cos(np.radians(self.tilt_deg)) / self.m_per_px


# NOTE: the canonical canvas is data/render/main/manifest.json (grown: +5 rows east to ~-70.907; +4 cols S to ~42.315, +4 cols N to ~42.412, +1 row W to ~-71.10).
# Do not regenerate the main grid from AOI, or shot positions may shift.
# Area of interest: Logan + East Boston + Winthrop + Inner Harbor + Seaport + North End/FiDi + Charlestown.
AOI = dict(lat_min=42.335, lat_max=42.390, lon_min=-71.075, lon_max=-70.975)


def canvas_bounds(cam: Camera, aoi=AOI, max_building_m=260.0, margin_px=512):
    """Pixel bbox (x_min, y_min, x_max, y_max) covering the AOI, including headroom for towers."""
    lats = np.array([aoi["lat_min"], aoi["lat_min"], aoi["lat_max"], aoi["lat_max"]])
    lons = np.array([aoi["lon_min"], aoi["lon_max"], aoi["lon_min"], aoi["lon_max"]])
    x, y, _ = cam.lla_to_px(lats, lons, 0.0)
    y_top = y.min() - max_building_m * cam.px_per_m_height
    return (
        int(np.floor(x.min() - margin_px)),
        int(np.floor(y_top - margin_px)),
        int(np.ceil(x.max() + margin_px)),
        int(np.ceil(y.max() + margin_px)),
    )


if __name__ == "__main__":
    cam = Camera()
    b = canvas_bounds(cam)
    w, h = b[2] - b[0], b[3] - b[1]
    print(f"canvas bbox {b}  ->  {w} x {h} px = {w * h / 1e9:.2f} GP")
    print(f"height shift {cam.px_per_m_height:.2f} px/m")

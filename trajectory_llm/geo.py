"""Coordinate projection and fixed airspace information (airports, runways). Same values for every scene.

Also used as is as the airspace context in the model input. Trajectories enter in this coordinate system
(x/y NM from the center point), so for a numeric baseline to compute phrases like "8 NM southwest of JFK",
the airport and runway coordinates must be given in the same coordinate system.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from config import AIRPORTS, CENTER, RUNWAYS

R_EARTH_NM = 6371.0088 / 1.852


def project(lat, lon):
    """Azimuthal equidistant (AEQD) projection around the center point [NM]. x east, y north.

    Distance and bearing to the center point are exact, and within 60 NM the distortion of point-to-point distance
    is under 0.1 %. This is why pair distances and proximity checks can be done on the plane.
    """
    p0, l0 = np.radians(CENTER)
    p, dl = np.radians(lat), np.radians(lon) - l0
    cosc = np.sin(p0) * np.sin(p) + np.cos(p0) * np.cos(p) * np.cos(dl)
    c = np.arccos(np.clip(cosc, -1.0, 1.0))
    k = np.where(c > 0, c / np.sin(np.where(c > 0, c, 1.0)), 1.0)
    x = R_EARTH_NM * k * np.cos(p) * np.sin(dl)
    y = R_EARTH_NM * k * (np.cos(p0) * np.sin(p) - np.sin(p0) * np.cos(p) * np.cos(dl))
    return x, y


def runway_ends() -> pd.DataFrame:
    """Runway ends per landing direction (airport, rwy, x, y, hdg). hdg is the landing direction, true north.

    The end points are the physical ends (displaced thresholds are ignored, up to 0.5 NM difference).
    """
    r = pd.read_csv(RUNWAYS)
    ends = []
    for s in ("le", "he"):
        e = r[["airport_ident", f"{s}_ident", f"{s}_latitude_deg", f"{s}_longitude_deg",
               f"{s}_heading_degT"]].copy()
        e.columns = ["airport", "rwy", "lat", "lon", "hdg"]
        ends.append(e)
    e = pd.concat(ends, ignore_index=True)
    e["rwy"] = e.rwy.str.lstrip("0")                 # 04L → 4L (flights_meta notation)
    e["x"], e["y"] = project(e.lat.to_numpy(), e.lon.to_numpy())
    return e.drop(columns=["lat", "lon"])


def centerline(e, x, y):
    """Relative to runway end e: (distance before the threshold, offset from the centerline) [NM]."""
    ux, uy = np.sin(np.radians(e.hdg)), np.cos(np.radians(e.hdg))
    rx, ry = np.asarray(x) - e.x, np.asarray(y) - e.y
    return -(rx * ux + ry * uy), np.abs(rx * uy - ry * ux)


RWY_ENDS = runway_ends()
APT_XY = {k: np.array(project(*v)) for k, v in AIRPORTS.items()}

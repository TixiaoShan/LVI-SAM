#!/usr/bin/env python
"""Score an LVI-SAM run as in Table II of the paper.

  evaluate.py <out_dir> <bag_start> <bag_end> <max_end_to_end_m>

* End-to-end translation / rotation error: the datasets start and end at the
  same place, so the error is the pose difference between the first and the
  last keyframe of the final (loop-closure-corrected) trajectory.
* RMSE w.r.t. GPS: GPS fixes (status >= 0) are converted to local ENU metres,
  the trajectory is linearly interpolated at the fix times, and the two point
  sets are aligned with a rigid (rotation + translation, no scale) Umeyama fit.
Prints "[demo] RESULT: PASS|FAIL".
"""
from __future__ import print_function

import math
import os
import sys

import numpy as np


def load(path):
    return np.loadtxt(path, delimiter=",", skiprows=1, ndmin=2)


def quat_to_rot(q):
    x, y, z, w = q / np.linalg.norm(q)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def gps_to_enu(lat, lon, alt):
    r_earth = 6378137.0
    lat0, lon0, alt0 = lat[0], lon[0], alt[0]
    e = np.radians(lon - lon0) * r_earth * math.cos(math.radians(lat0))
    n = np.radians(lat - lat0) * r_earth
    return np.stack([e, n, alt - alt0], axis=1)


def umeyama(src, dst):
    """Rigid transform (R, t) minimising |R src + t - dst|."""
    mu_s, mu_d = src.mean(0), dst.mean(0)
    cov = (dst - mu_d).T.dot(src - mu_s) / len(src)
    u, _, vt = np.linalg.svd(cov)
    d = np.eye(src.shape[1])
    if np.linalg.det(u) * np.linalg.det(vt) < 0:
        d[-1, -1] = -1
    rot = u.dot(d).dot(vt)
    return rot, mu_d - rot.dot(mu_s)


def main():
    out_dir = sys.argv[1]
    bag_start, bag_end = float(sys.argv[2]), float(sys.argv[3])
    max_e2e = float(sys.argv[4])
    ok = True
    path_file = os.path.join(out_dir, "path.csv")
    if not os.path.exists(path_file):
        print("[demo] no trajectory was published")
        print("[demo] RESULT: FAIL")
        return 1
    path = load(path_file)
    t, pos = path[:, 0], path[:, 1:4]
    seg = np.linalg.norm(np.diff(pos, axis=0), axis=1)
    coverage = (t[-1] - t[0]) / (bag_end - bag_start)
    print("[demo] keyframes: %d, time %.1f..%.1f s of the bag (coverage %.1f%%), path length %.1f m" % (
        len(t), t[0] - bag_start, t[-1] - bag_start, 100 * coverage, seg.sum()))
    if coverage < 0.95:
        ok = False
        print("[demo] trajectory does not cover the bag")

    e2e_t = np.linalg.norm(pos[-1] - pos[0])
    r0, r1 = quat_to_rot(path[0, 4:8]), quat_to_rot(path[-1, 4:8])
    cos_a = (np.trace(r0.T.dot(r1)) - 1) / 2
    e2e_r = math.degrees(math.acos(max(-1.0, min(1.0, cos_a))))
    print("[demo] end-to-end translation error: %.3f m, rotation error: %.2f deg" % (e2e_t, e2e_r))
    if not e2e_t < max_e2e:
        ok = False
        print("[demo] end-to-end translation error above %.2f m" % max_e2e)

    gps_file = os.path.join(out_dir, "gps.csv")
    gps = load(gps_file) if os.path.exists(gps_file) else np.zeros((0, 8))
    gps = gps[gps[:, 4] >= 0] if len(gps) else gps
    if len(gps) > 10:
        g_enu = gps_to_enu(gps[:, 1], gps[:, 2], gps[:, 3])
        sel = (gps[:, 0] >= t[0]) & (gps[:, 0] <= t[-1])
        g_enu, gt = g_enu[sel], gps[sel, 0]
        est = np.stack([np.interp(gt, t, pos[:, k]) for k in range(3)], axis=1)
        rot, tr = umeyama(est, g_enu)
        err = g_enu - (est.dot(rot.T) + tr)
        rmse3 = math.sqrt((err ** 2).sum(1).mean())
        rmse2 = math.sqrt((err[:, :2] ** 2).sum(1).mean())
        rot2, tr2 = umeyama(est[:, :2], g_enu[:, :2])
        err2 = g_enu[:, :2] - (est[:, :2].dot(rot2.T) + tr2)
        rmse2d = math.sqrt((err2 ** 2).sum(1).mean())
        print("[demo] GPS fixes used: %d; RMSE w.r.t. GPS: %.3f m (3D fit), horizontal part %.3f m, "
              "2D fit %.3f m" % (len(gt), rmse3, rmse2, rmse2d))
        np.savetxt(os.path.join(out_dir, "gps_aligned_errors.csv"), err, delimiter=",",
                   header="e,n,u", comments="")
    else:
        print("[demo] no usable GPS fixes")
    print("[demo] RESULT: %s" % ("PASS" if ok else "FAIL"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

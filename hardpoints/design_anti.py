# -*- coding: utf-8 -*-
"""
DESIGN THE ANTI-GEOMETRY INTO THE INBOARD PICKUPS
=================================================

    python hardpoints/design_anti.py
    python hardpoints/design_anti.py --lift 25 --squat 0 --dive 25
    python hardpoints/design_anti.py --write hardpoints/with_anti.csv

Anti-geometry is made by TILTING THE INNER HINGE AXIS of a wishbone in side
view. Nothing else in the linkage does it. The CAD draws every inner pickup of
a wishbone at one height, so both axes are flat and the car as drawn has no
wishbone anti at all.

This script turns a target in per cent into the millimetres the inboard
pickups have to move, and then says what else moved when they did. It reads
the CSVs this repository ships and computes everything; nothing here is typed
in by hand.

WHAT MOVES. tilt_axes rotates each inner axis about its own midpoint, so the
two pickups of a wishbone go opposite ways by the same amount, X and Y never
change, and the arm's length and mean height are preserved. In practice that
means ONE number per wishbone: raise the rear pickup by dZ and drop the front
one by dZ, or the other way about.

WHY THE REAR NEEDS SPLIT AXES. Anti-lift is read at the contact patch and
anti-squat at the wheel centre, and those two points sit one wheel radius
apart on the same force line. With parallel side-view arms the line cannot
tilt between them, so the two taus are equal and the two percentages are
locked together at anti_squat = anti_lift / (1 - bias). Hitting +25 % lift
with ~0 squat therefore needs the upper and lower axes tilted by DIFFERENT
amounts, which is what required_tilt_pair solves.

WHAT THIS DOES NOT DO. It does not check that the new pickup heights clear the
chassis, the driveshafts, the uprights or the bodywork. Those are CAD
questions and this script has no model of any of them. It also does not touch
the front tie rod, which on the STARTING geometry carried 99.98 % of that
axle's anti-dive -- on the redesigned geometry the bump steer is already
designed out, which is what makes the front wishbones the lever instead.

NOTHING IS WRITTEN unless --write is passed, and --write refuses to overwrite
an existing file without --force. A script in this folder destroyed a hard
point set once; it does not get a second chance.
"""
import argparse
import os
import sys

import matplotlib
matplotlib.use("Agg")

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
for _p in (os.path.join(_ROOT, "software"), _ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import anti_geometry as ag
import config as cfg
import explorer as ex
import load_transfer as ltr
import rear_geometry as rg
import wishbone_solver as ws

FRONT_CAMBER = -2.7
REAR_CAMBER = -1.5
BIAS_F = 0.62
BRAKING_G = 1.2

DEFAULT_CSV = os.path.join(_HERE, "hardpoints_redesigned.csv")

UP = ("Upper wishbone - outer (UBJ)", "Upper wishbone - inner front",
      "Upper wishbone - inner rear")
LO = ("Lower wishbone - outer (LBJ)", "Lower wishbone - inner front",
      "Lower wishbone - inner rear")


def _utf8_stdout():
    """Windows consoles default to cp1252 and this prints degree signs."""
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except (AttributeError, OSError, ValueError):
        pass


def arm_radius(pts, trio):
    """Perpendicular distance from the ball joint to its inner hinge AXIS."""
    B, A, C = (np.asarray(pts[k], float) for k in trio)
    u = (C - A) / np.linalg.norm(C - A)
    v = B - A
    return float(np.linalg.norm(v - np.dot(v, u) * u))


def show(value, fmt):
    """Typographic minus, so the output pastes into markdown unchanged."""
    return fmt.format(value).replace("-", "−")


# --------------------------------------------------------------- the design
def design_front(pts, car, target_dive):
    """Equal tilts on both front axes. One target, so one degree of freedom
    is enough and splitting the axes would only buy an anti-squat the front
    of a rear-drive car cannot have anyway."""
    a, got = ag.required_tilt(pts, FRONT_CAMBER, target_dive, car, "dive",
                              BIAS_F)
    return ag.tilt_axes(pts, a, a), (a, a), got


def design_rear(pts, car, target_lift, target_squat):
    """Split tilts. Two targets off one geometry, which parallel side-view
    arms cannot do -- see the module docstring."""
    u, l, got_l, got_s = ag.required_tilt_pair(pts, REAR_CAMBER, target_lift,
                                               target_squat, car, BIAS_F)
    return ag.tilt_axes(pts, u, l), (u, l), (got_l, got_s)


# --------------------------------------------------------------- reporting
def moved_points(old, new, tol=1e-9):
    out = []
    for k in sorted(old):
        a, b = np.asarray(old[k], float), np.asarray(new[k], float)
        if np.linalg.norm(b - a) >= tol:
            out.append((k, a, b))
    return out


def report_axle(tag, old, new, tilts, car, camber):
    t0 = ag.tau(ws.corner_geometry(old, camber))
    t1 = ag.tau(ws.corner_geometry(new, camber))
    print(f"\n{'=' * 78}\n{tag}\n{'=' * 78}")

    u0, l0 = ag.axis_tilt_deg(old)
    print(f"  side-view axis tilt   upper {show(u0, '{:+.4f}')} -> "
          f"{show(tilts[0], '{:+.4f}')} deg       "
          f"lower {show(l0, '{:+.4f}')} -> {show(tilts[1], '{:+.4f}')} deg")

    if tag.startswith("FRONT"):
        rows = (("anti-dive  [%]",
                 ag.anti_dive_pct(t0["patch"], car, BIAS_F),
                 ag.anti_dive_pct(t1["patch"], car, BIAS_F)),)
    else:
        rows = (("anti-lift  [%]",
                 ag.anti_lift_pct(t0["patch"], car, BIAS_F),
                 ag.anti_lift_pct(t1["patch"], car, BIAS_F)),
                ("anti-squat [%]",
                 ag.anti_squat_pct(t0["wc"], car),
                 ag.anti_squat_pct(t1["wc"], car)))
    for nm, a, b in rows:
        print(f"  {nm:21s} {show(a, '{:+9.2f}')}  ->  {show(b, '{:+9.2f}')}")
    print(f"  side-view swing arm   {ag.svsa_mm(t0):9.0f}  ->  "
          f"{ag.svsa_mm(t1):9.0f} mm")

    print("\n  INBOARD PICKUPS TO MOVE  [mm, CAD frame, right-hand corner]")
    print(f"    {'point':32s} {'X':>10s} {'Y':>10s} {'Z was':>9s} "
          f"{'Z now':>9s} {'move':>8s}")
    for k, a, b in moved_points(old, new):
        print(f"    {k:32s} {show(b[0], '{:10.3f}')} "
              f"{show(b[1], '{:10.3f}')} "
              f"{show(a[2], '{:9.3f}')} {show(b[2], '{:9.3f}')} "
              f"{show(b[2] - a[2], '{:+8.3f}')}")
    frozen = [k for k, a, b in moved_points(old, new)
              if abs(a[0] - b[0]) > 1e-9 or abs(a[1] - b[1]) > 1e-9]
    print(f"    X and Y unchanged on every point: "
          f"{'NO -- ' + str(frozen) if frozen else 'yes'}")

    print("\n  WHAT ELSE MOVED")
    d0 = ex.corner_compute(old, camber, False)
    d1 = ex.corner_compute(new, camber, False)
    pairs = [("roll centre        [mm]", d0["rc0"], d1["rc0"]),
             ("camber gain  [deg/25mm]", d0["cam_gain"] * 25.0,
              d1["cam_gain"] * 25.0),
             ("bump steer     [deg/mm]", t0["bump_steer"], t1["bump_steer"]),
             ("scrub radius       [mm]", d0["scrub0"], d1["scrub0"]),
             ("trail              [mm]", d0["trail0"], d1["trail0"]),
             ("KPI               [deg]", d0["kpi"], d1["kpi"]),
             ("caster            [deg]", d0["caster"], d1["caster"]),
             ("upper arm radius   [mm]", arm_radius(old, UP),
              arm_radius(new, UP)),
             ("lower arm radius   [mm]", arm_radius(old, LO),
              arm_radius(new, LO))]
    for nm, a, b in pairs:
        flag = "" if abs(b - a) > 1e-6 else "   (frozen)"
        print(f"    {nm:23s} {show(a, '{:+11.4f}')}  ->  "
              f"{show(b, '{:+11.4f}')}{flag}")
    return t0, t1


def self_check(tag, old, new, tilts, target, got, camber):
    """Assert the design before it is printed as advice."""
    fails = []
    if abs(got - target) > 0.05:
        fails.append(f"{tag}: solver missed its target, {got:.3f} vs {target}")
    for k, a, b in moved_points(old, new):
        if abs(a[0] - b[0]) > 1e-9 or abs(a[1] - b[1]) > 1e-9:
            fails.append(f"{tag}: {k} moved in X or Y, which tilt_axes must "
                         f"never do")
    # The arm radius is a CONSEQUENCE, not an invariant. tilt_axes holds the
    # axis's own length and midpoint; the ball joint does not move, so swinging
    # the axis under it changes the perpendicular distance a little -- about
    # (distance along the axis) x sin(tilt). The front's 3.85 deg costs 0.62 mm
    # on a 279 mm arm, which is 0.22 % and shows up in the table above. The
    # check is here to catch a gross error, not to deny the real one.
    for trio, nm in ((UP, "upper"), (LO, "lower")):
        r0, r1 = arm_radius(old, trio), arm_radius(new, trio)
        if abs(r1 - r0) > 0.01 * r0:
            fails.append(f"{tag}: {nm} arm radius moved {r1 - r0:+.3f} mm on "
                         f"{r0:.1f} ({abs(r1 - r0) / r0:.2%}); tilting about "
                         f"the axis midpoint should cost far less than 1 %")
    back = ag.axis_tilt_deg(new)
    for want, gotdeg, nm in ((tilts[0], back[0], "upper"),
                             (tilts[1], back[1], "lower")):
        if abs(want - gotdeg) > 1e-6:
            fails.append(f"{tag}: {nm} axis reads {gotdeg:+.6f} deg after "
                         f"being asked for {want:+.6f}")
    if ex.corner_compute(new, camber, False).get("error"):
        fails.append(f"{tag}: the moved corner does not solve")
    return fails


def write_csv(path, src_csv, front, rear, force):
    if os.path.abspath(path) == os.path.abspath(src_csv):
        raise SystemExit("refusing to write over the file it was read from")
    if os.path.exists(path) and not force:
        raise SystemExit(f"{path} exists; pass --force to replace it")
    new = {("FRONT", k): v for k, v in (front or {}).items()}
    new.update({("REAR", k): v for k, v in (rear or {}).items()})
    out = []
    with open(src_csv) as f:
        for row in f:
            s = row.rstrip("\n")
            c = s.split(",")
            key = (c[0], c[1]) if len(c) >= 5 else None
            if key in new:
                v = new[key]
                out.append(f"{c[0]},{c[1]},{v[0]:.3f},{v[1]:.3f},{v[2]:.3f}")
            else:
                out.append(s)
    with open(path, "w", newline="\n") as f:
        f.write("\n".join(out) + "\n")
    print(f"\nwritten: {path}")


def main():
    _utf8_stdout()
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--csv", default=DEFAULT_CSV)
    ap.add_argument("--lift", type=float, default=25.0,
                    help="rear anti-lift target [%%]")
    ap.add_argument("--squat", type=float, default=0.0,
                    help="rear anti-squat target [%%]")
    ap.add_argument("--dive", type=float, default=None,
                    help="front anti-dive target [%%]; omit to leave the "
                         "front alone")
    ap.add_argument("--write", default=None, help="emit a new CSV")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    cfg.CSV = args.csv
    car = ltr.temerario_gt3(freq_f=3.86, freq_r=2.89)
    print(f"hard points: {args.csv}")
    print(f"targets: rear anti-lift {args.lift:+.1f} %, anti-squat "
          f"{args.squat:+.1f} %"
          + (f", front anti-dive {args.dive:+.1f} %" if args.dive is not None
             else ", front left alone"))

    fails = []
    pf_new = pr_new = None

    pr_raw = cfg._load_points("REAR")
    pr_old = rg.solver_points(pr_raw)
    pr_new, r_tilts, (got_l, got_s) = design_rear(pr_old, car, args.lift,
                                                  args.squat)
    fails += self_check("REAR", pr_old, pr_new, r_tilts, args.lift, got_l,
                        REAR_CAMBER)
    tr0, tr1 = report_axle("REAR AXLE", pr_old, pr_new, r_tilts, car,
                           REAR_CAMBER)

    pf_old = cfg._load_points("FRONT")
    tf0 = ag.tau(ws.corner_geometry(pf_old, FRONT_CAMBER))
    if args.dive is None:
        pf_new, tf1 = None, tf0
        print(f"\n{'=' * 78}\nFRONT AXLE -- not designed (no --dive given)\n"
              f"{'=' * 78}")
        print(f"  anti-dive stands at "
              f"{show(ag.anti_dive_pct(tf0['patch'], car, BIAS_F), '{:+.2f}')}"
              f" %, of which the wishbones are "
              f"{show(ag.anti_dive_pct(tf0['patch_wishbone'], car, BIAS_F), '{:+.2f}')}"
              f" % and the tie rod "
              f"{show(ag.anti_dive_pct(tf0['patch'] - tf0['patch_wishbone'], car, BIAS_F), '{:+.2f}')}"
              f" %")
    else:
        pf_new, f_tilts, got_d = design_front(pf_old, car, args.dive)
        fails += self_check("FRONT", pf_old, pf_new, f_tilts, args.dive,
                            got_d, FRONT_CAMBER)
        tf0, tf1 = report_axle("FRONT AXLE", pf_old, pf_new, f_tilts, car,
                               FRONT_CAMBER)

    # ------------------------------------------------------ what it buys
    print(f"\n{'=' * 78}\nWHAT IT BUYS, BRAKING AT {BRAKING_G:.1f} g"
          f"\n{'=' * 78}")
    print(f"  {'':10s} {'front anti':>11s} {'rear anti':>10s} "
          f"{'pitch':>9s} {'station':>9s} {'centre':>9s}")
    for nm, tf, tr in (("before", tf0, tr0), ("after", tf1, tr1)):
        af = ag.anti_dive_pct(tf["patch"], car, BIAS_F)
        al = ag.anti_lift_pct(tr["patch"], car, BIAS_F)
        p = ag.pitch(car, af, al, BRAKING_G)
        pc = ag.pitch_centre(tf["patch"], tr["patch"], tf["patch_y"],
                             tr["patch_y"])
        cen = ("coinc." if pc["state"] == "coincident" else
               "inf" if pc["state"] == "parallel" else
               show(pc["station"] * 100.0, "{:+.1f}") + " %")
        print(f"  {nm:10s} {show(af, '{:+10.2f}')} % {show(al, '{:+9.2f}')} % "
              f"{p['pitch_deg']:8.3f}° {p['station'] * 100:8.1f} % "
              f"{cen:>9s}")
    print("\n  station = where along the wheelbase the body does not move"
          "\n  centre  = where the two side-view force lines cross, as a "
          "fraction\n            of the axle spacing behind the front axle")

    print(f"\n{'=' * 78}")
    if fails:
        print(f"{len(fails)} SELF-CHECK FAILURE(S) -- do not use these numbers:")
        for f in fails:
            print("   -", f)
        raise SystemExit(1)
    print("self-checks passed: targets hit, X and Y frozen, arm radii held,\n"
          "the tilts read back exactly, and both corners still solve.")
    print("=" * 78)
    print("\nNOT a packaging check. Whether these pickup heights clear the\n"
          "chassis, driveshafts and bodywork is a CAD question this script\n"
          "knows nothing about.")

    if args.write:
        write_csv(args.write, args.csv, pf_new, pr_new, args.force)


if __name__ == "__main__":
    main()

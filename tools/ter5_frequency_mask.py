"""Make a Peasoup frequency mask from the Terzan 5 catalog workbook."""

import argparse
import csv
import math
from pathlib import Path
from statistics import median

from openpyxl import load_workbook


STRONG = {"J1748-2446A", "J1748-2446C", "J1748-2446N"}


def orbital_width(frequency, days, x, eccentricity):
    if days is None and x is None:
        return None
    if days is None or x is None or days <= 0 or x < 0:
        raise ValueError("expected both a positive orbital period and a projected axis")
    e = 0.0 if eccentricity is None else float(eccentricity)
    if not 0.0 <= e < 1.0:
        raise ValueError("eccentricity must be in [0, 1)")
    # Full-orbit bound, allowing for unknown longitude of periastron.
    return frequency * 2 * math.pi * x / (86400 * days) * (1 + e) / math.sqrt(1 - e**2)


def catalog_rows(path):
    workbook = load_workbook(path, read_only=True, data_only=True)
    try:
        rows = workbook["Sheet1"].values
        heading = next(rows)
        columns = ["Name", "RA(hms)", "Dec(dms)", "Period (ms)", "DM (cm-3 pc)",
                   "Orbital Period (days)", "X (s)", "Eccentricity"]
        name, ra, dec, period_ms, dm, days, x, ecc = [heading.index(column) for column in columns]
        # The workbook calls this column "Pb(s)", but its values are spin
        # periods in seconds and are more precise than "Period (ms)".
        period = heading.index("Pb(s)")
        for line, row in enumerate(rows, 2):
            if not row[name]:
                continue
            period_s = float(row[period])
            if period_s <= 0 or not math.isclose(
                    period_s * 1000, float(row[period_ms]), rel_tol=1e-5):
                raise ValueError(f"Spin period columns disagree on Sheet1 row {line}")
            frequency = 1 / period_s
            width = orbital_width(frequency, row[days], row[x], row[ecc])
            yield row[name], row[ra], row[dec], float(row[dm]), frequency, width
    finally:
        workbook.close()


def observer_correction(ra, dec, frequency, start_mjd, seconds):
    if start_mjd is None:
        # Bound the Earth's orbital and rotational motion when the epoch is unknown.
        return frequency, frequency * 1.05e-4
    import astropy.units as u
    from astropy.coordinates import EarthLocation, SkyCoord
    from astropy.time import Time
    from astropy.utils import iers

    iers.conf.auto_download = False
    fast = EarthLocation.from_geodetic(106.8566669 * u.deg, 25.652939 * u.deg, 1110 * u.m)
    times = Time(start_mjd, format="mjd", scale="utc") + [0, seconds / 2, seconds] * u.s
    velocity = SkyCoord(ra, dec, unit=(u.hourangle, u.deg)).radial_velocity_correction(
        obstime=times, location=fast).to_value(u.m / u.s)
    local = frequency * (1 + velocity / 299792458.0)
    return local[1], max(abs(local[0] - local[1]), abs(local[2] - local[1]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("catalog", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--fft-seconds", type=float, required=True)
    parser.add_argument("--tstart-mjd", type=float, help="FAST segment start, UTC MJD")
    parser.add_argument("--dm", type=float, help="Keep weak sources near this trial DM")
    parser.add_argument("--dm-width", type=float, default=2.0)
    parser.add_argument("--strong-only", action="store_true")
    parser.add_argument("--exclude", action="append", default=[], metavar="NAME",
                        help="Leave this source available for recovery tests")
    args = parser.parse_args()
    if not math.isfinite(args.fft_seconds) or args.fft_seconds <= 0:
        parser.error("--fft-seconds must be finite and positive")
    if not math.isfinite(args.dm_width) or args.dm_width < 0:
        parser.error("--dm-width must be finite and nonnegative")
    if args.output.suffix.lower() == ".csv":
        parser.error("--output must name the Peasoup text file, for example mask.txt")

    catalog = list(catalog_rows(args.catalog))
    unknown_width = median(width for _, _, _, _, _, width in catalog if width is not None)
    bin_padding = 3.0 / args.fft_seconds
    result = []
    for name, ra, dec, dm, frequency, orbit in catalog:
        strong = name in STRONG
        if name in args.exclude or (args.strong_only and not strong):
            continue
        if not strong and args.dm is not None and abs(dm - args.dm) > args.dm_width:
            continue
        center, frame_padding = observer_correction(ra, dec, frequency,
                                                    args.tstart_mjd, args.fft_seconds)
        physical = orbit if orbit is not None else unknown_width
        width = (1.5 if strong else 1.1) * physical + bin_padding + frame_padding
        if strong:
            width = max(0.025, width)
        result.append((name, dm, frequency, center, orbit, physical, frame_padding,
                       width, 4 if strong else 1))
    if not result:
        parser.error("No sources selected")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w") as mask:
        mask.write("# center_hz half_width_hz harmonics=N # source\n")
        for name, _, _, center, _, _, _, width, harmonics in result:
            mask.write(f"{center:.9f} {width:.9f} harmonics={harmonics} # {name}\n")
    with args.output.with_suffix(".csv").open("w", newline="") as audit:
        writer = csv.writer(audit)
        writer.writerow(["name", "dm", "catalog_hz", "center_hz", "orbit_half_width_hz",
                         "base_half_width_hz", "observer_pad_hz", "half_width_hz", "harmonics"])
        writer.writerows(result)
    print(f"{len(result)} sources; isolated-source base half width = {unknown_width:.6f} Hz")


if __name__ == "__main__":
    main()

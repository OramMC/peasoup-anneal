"""Expand an observation's Peasoup mask using the actual annealing bounds."""
import argparse
import csv
import math
from pathlib import Path
import shlex

TRIAL_HARMONICS = {"J1748-2446" + name: h for name, h in
                   {"I": 8, "M": 2, "W": 2, "E": 2, "ae": 2, "at": 2}.items()}
FIELDS = {"orbit": ("n", "a1"), "acc": ("acc",), "jerk": ("acc", "jerk")}
OPTIONS = ["--anneal_" + key + "_" + edge
           for key in ("n", "a1", "acc", "jerk") for edge in ("min", "max")]


def read_bounds(tokens, *, full_command=False):
    """Read numerical Peasoup switches, never execute a command or expand shell variables."""
    values = {}
    it = iter(tokens)
    for word in it:
        key, sep, value = word.partition("=")
        if key == "--exact_resampler":
            raise ValueError("only the standard resampler is supported")
        if key not in OPTIONS and key != "--anneal_mode":
            if full_command:
                continue
            raise ValueError(f"unexpected search argument {word}")
        if key in values:
            raise ValueError(f"duplicate {key}")
        values[key] = value if sep else next(it, "")
    mode = values.pop("--anneal_mode", "orbit")
    if mode not in FIELDS:
        raise ValueError(f"unknown --anneal_mode {mode}")
    bounds = {}
    for field in FIELDS[mode]:
        pair = []
        for edge in ("min", "max"):
            key = f"--anneal_{field}_{edge}"
            if key not in values:
                raise ValueError(f"missing {key}")
            number = float(values.pop(key))
            if not math.isfinite(number):
                raise ValueError(f"nonfinite {key}")
            pair.append(number)
        lo, hi = pair
        if hi <= lo or (field == "n" and lo <= 0) or (field == "a1" and lo < 0):
            raise ValueError(f"invalid {field} interval {lo} .. {hi}")
        bounds[field] = (lo, hi)
    if values:
        raise ValueError(f"bounds incompatible with {mode}: {', '.join(values)}")
    return mode, bounds


def file_bounds(path):
    words = shlex.split(path.read_text().replace("\\\n", " "), comments=True)
    return read_bounds(words, full_command=True)


def fractional_shift(mode, bounds, seconds=None):
    if seconds is not None and (not math.isfinite(seconds) or seconds <= 0):
        raise ValueError("--fft-seconds must be finite and positive")
    if mode == "orbit":
        # d/dt [x sin(n t - phi)] over all phases, n in rad/s, x in lt-s.
        shift = bounds["n"][1] * bounds["a1"][1]
    else:
        if seconds is None:
            raise ValueError("acc and jerk require positive --fft-seconds (FFT size times tsamp)")
        # Endpoint-detrended delay derivative in src/kernels.cu:
        # (a*(t-T/2) + j*(3*t*t-T*T)/6)/c. Bound each term for t in [0,T].
        a = max(map(abs, bounds["acc"]))
        j = max(map(abs, bounds.get("jerk", (0, 0))))
        shift = (a * seconds / 2 + j * seconds * seconds / 3) / 299792458.0
    if not 0 < shift < 1:
        raise ValueError("resampling shift must lie strictly between 0 and 1")
    return shift


def expand(rows, mode, bounds, seconds=None, *, trial_harmonics=False, margin=0.002):
    if not math.isfinite(margin) or margin < 0:
        raise ValueError("margin must be finite and nonnegative")
    shift = fractional_shift(mode, bounds, seconds)
    limits = {f"anneal_{key}_{edge}": value for key, pair in bounds.items()
              for edge, value in zip(("min", "max"), pair)}
    result = []
    for row in rows:
        if "template_pad_hz" in row:
            raise ValueError("start from the original mask CSV, not a previously expanded mask")
        name = row["name"]
        # Use the same 9-decimal values Peasoup reads from the original text mask.
        f = round(float(row["center_hz"]), 9)
        old = round(float(row["half_width_hz"]), 9)
        physical = float(row["orbit_half_width_hz"] or 0)
        h = int(row["harmonics"])
        masked = int(row.get("masked", 1))
        if not (math.isfinite(f) and 0 <= old < f and 0 <= physical < f
                and 1 <= h <= 1024 and masked in (0, 1)):
            raise ValueError(f"invalid mask row for {name}")
        extra = (f + physical) * shift
        width = round(max(old, physical + extra + margin), 9)
        if width >= f:
            raise ValueError(f"mask for {name} would reach zero frequency")
        new_h = max(h, TRIAL_HARMONICS.get(name, 1)) if trial_harmonics else h
        result.append(dict(row, masked=masked, anneal_mode=mode, **limits,
                           fft_seconds=seconds, max_fractional_shift=shift,
                           template_pad_hz=extra, margin_hz=margin,
                           original_half_width_hz=old, original_harmonics=h,
                           half_width_hz=width, harmonics=new_h))
    if not any(row["masked"] for row in result):
        raise ValueError("no masked sources remain")
    return result


def write_mask(output, rows):
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.with_suffix(".csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with output.open("w") as stream:
        for row in rows:
            if row["masked"]:
                stream.write(f"{float(row['center_hz']):.9f} {row['half_width_hz']:.9f} "
                             f"harmonics={row['harmonics']} # {row['name']}\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("base", type=Path, help="Original observation-specific mask CSV, e.g. v1.csv")
    parser.add_argument("--output", required=True, type=Path, help="New .txt mask plus .csv audit")
    parser.add_argument("--bounds-file", type=Path, help="Peasoup bounds file or one expanded command.sh")
    parser.add_argument("--fft-seconds", type=float, help="FFT duration in seconds for acc/jerk")
    parser.add_argument("--trial-harmonics", action="store_true", help="Use the trial I/M/W/E/ae/at upgrades")
    parser.add_argument("--margin-hz", type=float, default=.002)
    parser.add_argument("--anneal_mode", choices=FIELDS, action="append")
    for option in OPTIONS:
        parser.add_argument(option, action="append", metavar="VALUE")
    args = parser.parse_args()
    tokens = [f"{key}={v}" for key in ["--anneal_mode", *OPTIONS]
              for v in getattr(args, key[2:]) or []]
    if args.output.suffix != ".txt":
        parser.error("--output must end in .txt")
    if args.bounds_file and tokens:
        parser.error("pass the search bounds either directly or via --bounds-file")
    sources = {args.base.resolve(), args.base.with_suffix(".txt").resolve()}
    if args.bounds_file:
        sources.add(args.bounds_file.resolve())
    if {args.output.resolve(), args.output.with_suffix(".csv").resolve()} & sources:
        parser.error("choose a new output name to preserve the original files")
    try:
        mode, bounds = file_bounds(args.bounds_file) if args.bounds_file else read_bounds(tokens)
        with args.base.open(newline="") as stream:
            rows = expand(csv.DictReader(stream), mode, bounds, args.fft_seconds,
                          trial_harmonics=args.trial_harmonics, margin=args.margin_hz)
        write_mask(args.output, rows)
    except (KeyError, ValueError, TypeError, OSError, csv.Error) as error:
        parser.error(str(error))
    print(f"{mode}: max |df/f| = {rows[0]['max_fractional_shift']:.10g}, "
          f"{sum(row['masked'] for row in rows)} sources -> {args.output}")


if __name__ == "__main__":
    main()

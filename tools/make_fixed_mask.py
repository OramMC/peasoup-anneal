"""Build the frozen Terzan 5 mask, optionally expanding it for a search."""

import argparse
import csv
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory


HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("catalog", type=Path)
    parser.add_argument("--tstart-mjd", type=float, required=True)
    parser.add_argument("--fft-seconds", type=float, required=True)
    parser.add_argument("--target", help="Full catalog name to omit, such as J1748-2446N")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--bounds-file", type=Path, help="Search bounds or expanded Peasoup command")
    parser.add_argument("--trial-harmonics", action="store_true", help="Also use the trial harmonic counts")
    args = parser.parse_args()
    if args.trial_harmonics and not args.bounds_file:
        parser.error("--trial-harmonics requires --bounds-file")
    if args.bounds_file and args.bounds_file.resolve() in {
            args.output.resolve(), args.output.with_suffix(".csv").resolve()}:
        parser.error("output would overwrite the bounds file")
    if args.output.suffix.lower() != ".txt":
        parser.error("--output must end in .txt")

    config = json.loads((HERE / "mask_v1.json").read_text())
    with TemporaryDirectory(prefix="ter5-mask-") as scratch:
        base = Path(scratch) / "base.txt"
        subprocess.run([sys.executable, str(HERE / "ter5_frequency_mask.py"),
                        str(args.catalog), "--tstart-mjd", str(args.tstart_mjd),
                        "--fft-seconds", str(args.fft_seconds), "--output", str(base)],
                       check=True, stdout=subprocess.DEVNULL)
        with base.with_suffix(".csv").open(newline="") as stream:
            rows = list(csv.DictReader(stream))

    names = {row["name"] for row in rows}
    if len(rows) != config["expected_catalog_rows"] or len(names) != len(rows):
        parser.error("Mask v1 expects the frozen 49-source catalog with unique names")
    if not config["overrides"].keys() <= names:
        parser.error("The catalog is missing one or more mask v1 overrides")
    if args.target is not None and args.target not in names:
        parser.error(f"Target name does not match a catalog entry: {args.target}")

    for row in rows:
        override = config["overrides"].get(row["name"], {})
        row["harmonics"] = override.get("harmonics", config["physical_harmonics_default"])
        row["half_width_hz"] = float(override.get("half_width_hz", row["half_width_hz"]))
        row["masked"] = int(row["name"] != args.target)
    if args.bounds_file:
        from ter5_trial_mask import expand, file_bounds, write_mask
        try:
            mode, bounds = file_bounds(args.bounds_file)
            expanded = expand(rows, mode, bounds, args.fft_seconds,
                              trial_harmonics=args.trial_harmonics)
            write_mask(args.output, expanded)
        except (OSError, ValueError) as error:
            parser.error(str(error))
        print(f"{mode}: {sum(r['masked'] for r in expanded)} masked sources, "
              f"max |df/f| = {expanded[0]['max_fractional_shift']:.10g}")
        return
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w") as stream:
        stream.write(f"# {config['version']}; center_hz half_width_hz harmonics=N # source\n")
        for row in rows:
            if row["masked"]:
                stream.write(f"{float(row['center_hz']):.9f} {row['half_width_hz']:.9f} "
                             f"harmonics={row['harmonics']} # {row['name']}\n")
    with args.output.with_suffix(".csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"{config['version']}: {sum(row['masked'] for row in rows)} masked sources; "
          f"target omitted: {args.target or 'none'}")


if __name__ == "__main__":
    main()

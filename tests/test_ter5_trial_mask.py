"""CPU tests for the opt-in search-dependent mask. No catalog or CUDA required."""
import csv
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import ter5_trial_mask as mask

FLAGS = "--anneal_n_min 0.0001 --anneal_n_max 0.0008 --anneal_a1_min 0.02 --anneal_a1_max 2.5"
SOURCE = dict(name="J1748-2446I", center_hz="100", half_width_hz="0.04",
              orbit_half_width_hz="0.01", harmonics="3", masked="1")


class TrialMaskTest(unittest.TestCase):
    def test_arbitrary_orbit_and_harmonics(self):
        args = mask.read_bounds(FLAGS.split())
        r = mask.expand([SOURCE], *args)[0]
        self.assertAlmostEqual(r["max_fractional_shift"], 0.002)
        self.assertAlmostEqual(r["half_width_hz"], 0.21202)
        self.assertEqual(r["harmonics"], 3)
        self.assertEqual(mask.expand([SOURCE], *args, trial_harmonics=True)[0]["harmonics"], 8)
        at = dict(SOURCE, name="J1748-2446at", harmonics="1")
        self.assertEqual(mask.expand([at], *args, trial_harmonics=True)[0]["harmonics"], 2)
        self.assertEqual(mask.expand([dict(SOURCE, orbit_half_width_hz="")], *args)[0]["half_width_hz"], .202)
        self.assertEqual(mask.expand([dict(SOURCE, half_width_hz=".5")], *args)[0]["half_width_hz"], .5)
        with self.assertRaises(ValueError):
            mask.expand([r], *args)

    def test_bad_bounds(self):
        for s in (FLAGS.split(" --anneal_a1_max")[0], FLAGS.replace("2.5", "0.02"),
                  FLAGS.replace("0.0008", "nan"), FLAGS.replace("0.0001", "0"),
                  FLAGS + " --anneal_n_max .3", FLAGS + " --anneal_mode jerk",
                  FLAGS + " --exact_resampler"):
            with self.subTest(s=s), self.assertRaises(ValueError):
                mask.read_bounds(s.split())

    def test_detrended_resamplers(self):
        acc = "--anneal_mode acc --anneal_acc_min -90 --anneal_acc_max 10"
        jerk = acc.replace("mode acc", "mode jerk") + " --anneal_jerk_min -0.06 --anneal_jerk_max 0.01"
        for s, velocity in ((acc, 45000), (jerk, 65000)):
            args = mask.read_bounds(s.split())
            with self.assertRaises(ValueError):
                mask.fractional_shift(*args)
            self.assertAlmostEqual(mask.fractional_shift(*args, 1000)*299792458, velocity)

    def test_command_and_omitted_target(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            cmd = d / "command.sh"
            cmd.write_text("peasoup -i a.fil --anneal_search " + FLAGS + " -n 2")
            with (d / "v1.csv").open("w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=SOURCE)
                w.writeheader()
                w.writerows([SOURCE, dict(SOURCE, name="other", masked="0")])
            run = [sys.executable, mask.__file__, d / "v1.csv", "--output", d / "trial.txt"]
            for opts in (["--bounds-file", cmd], FLAGS.split()):
                subprocess.run(run + opts, check=True, capture_output=True)
                self.assertEqual((d / "trial.txt").read_text(),
                                 "100.000000000 0.212020000 harmonics=3 # J1748-2446I\n")
                with (d / "trial.csv").open() as f:
                    self.assertEqual([r["masked"] for r in csv.DictReader(f)], ["1", "0"])
            for opts in ([], ["--bounds-file", cmd] + FLAGS.split()):
                self.assertNotEqual(subprocess.run(run + opts, capture_output=True).returncode, 0)


if __name__ == "__main__":
    unittest.main()

# Peasoup annealing extension

Peasoup is the original project developed by Ewan Barr and contributors.
This repository adds a parallel-chain annealing search to
[Peasoup](https://github.com/ewanbarr/peasoup), building on the
[vishnubk/peasoup](https://github.com/vishnubk/peasoup) time-domain search code.

## How to cite

- **Peasoup:** If you use Peasoup, cite the original
  [ewanbarr/peasoup repository](https://github.com/ewanbarr/peasoup).
- **Annealing extension:** If you use the parallel-chain annealing search
  (`--anneal_search`), also cite
  [OramMC/peasoup-anneal](https://github.com/OramMC/peasoup-anneal).

**Peasoup** is a fast, GPU-accelerated time-domain pulsar search pipeline designed to discover compact binary pulsars in high time resolution radio observations. It operates on filterbank files and outputs XML files of candidate detections. It uses the [`dedisp`](https://github.com/vishnubk/dedisp) library (originally written by [`Ben Barsdell`](https://github.com/benbarsdell)) to perform incoherent dedispersion.

> ⚠️ Peasoup does **not** fold candidates. Use tools like [`psrfold_fil`](https://github.com/ypmen/PulsarX) (recommended), [`prepfold`](https://github.com/scottransom/presto), or [`dspsr`](https://dspsr.sourceforge.net/current/) to fold using candidate outputs.

---

## Multiscale X search preset

[Multiscale X](examples/multiscale_x.args) is the selected preset for the
first circular-orbit survey. It leaves the CLI defaults unchanged.
Each DM run evaluates 500 chains × 400 generations including initialization
(200,000 templates). After a shared first update for temperature calibration,
400 chains use a local Gaussian width of 5% of each coordinate range and
100 use 15%. Both groups retain 30% cross-chain difference proposals.
Local widths stay fixed. Temperature falls geometrically to 5% of the initial
value. Dedicated refinement chains are disabled.

From the repository root, set `FIL` and `DM_FILE` to a filterbank and a
single-value DM file. For this Terzan 5 example, set `PYTHON` to your Python
interpreter, `CATALOG` to the source spreadsheet and `MJD` to the segment
start in UTC MJD. The example assumes 0.000306242990654 s per sample, a
180–400 min orbital period and 0.02–0.15 light seconds in projected radius.
Update the mask duration, epoch and bounds for your data.

```bash
read -r -a preset < examples/multiscale_x.args
limits=(--anneal_n_min 0.0002617993877991494 --anneal_n_max 0.0005817764173314432
        --anneal_a1_min 0.02 --anneal_a1_max 0.15)
mkdir -p x_run
printf '%s ' "${limits[@]}" > x_run/bounds.txt
"$PYTHON" tools/make_fixed_mask.py "$CATALOG" --tstart-mjd "$MJD" \
  --fft-seconds 10275.809605376278 --bounds-file x_run/bounds.txt \
  --trial-harmonics --output x_run/known.txt
bin/peasoup -i "$FIL" --dm_file "$DM_FILE" -t 1 --ram_limit_gb 16 \
  --start_sample 0 --fft_size 33554432 --min_freq 1 --max_freq 1000 \
  -n 2 --single_precision_harmonic_sums --anneal_seed 2026121701 \
  --frequency_mask_file x_run/known.txt "${limits[@]}" "${preset[@]}" -o x_run
```

For a known-source recovery test, add `--target J1748-2446ae` to the mask
generator to leave that pulsar visible. The score-only trace stores one
winning frequency per template. Different frequencies can be ranked across
templates. Follow up candidates by folding. In four observations with two
seeds each, X and the 200-chain baseline both placed the target first
in 7 of 8 searches. This small comparison does not establish superior sensitivity.

## Table of Contents

* [New Features](#new-features-in-the-latest-version)
* [Installation](#installation)
* [Acceleration Search](#acceleration-search)

  * [Basic Usage for Full Length Acceleration Search](#basic-usage-for-full-length-acceleration-search)
  * [Segmented Acceleration Search](#segmented-acceleration-search)
  * [Folding Acceleration Candidates](#folding-acceleration-candidates)
* [Template Bank Searches](#template-bank-searches)

  * [Generating a Template-Bank](#generating-a-template-bank)
  * [Basic Usage](#basic-usage-template-bank-peasoup)
  * [Folding Keplerian Parameter Search Candidates](#folding-keplerian-parameter-search-candidates)
* [Acknowledgements](#acknowledgements)

---

## New Features in the Latest Version

* **Template Bank Searches**: `Peasoup` now supports going beyond acceleration and jerk searches to perform coherent Keplerian binary parameter searches using a template bank. Circular orbit templates use three parameters: orbital angular frequency (ω), projected semi-major axis (τ), and orbital phase (ϕ). Elliptical templates add eccentricity (e) and longitude of periastron (ωₚ), enabling detection of short-period compact orbit binaries.

* **CUDA 12.6 Compatibility**: Now builds and runs with CUDA versions up to 12.6. Previous issues with legacy texture memory in `dedisp` are fixed.

* **Segmented Acceleration Search Support**: Allows you to process specific chunks of a filterbank file using:

  * `--start_sample`: Starting sample index.
  * `--fft_size`: FFT window length.
  * `--nsamples` (optional): Explicit cap on number of real samples.

  **What’s the difference?**

  * `--fft_size`: Total number of samples to use for FFT. 
  * `--nsamples`: Upper bound on how many real samples.

  Recommended usage: use `--start_sample` and `--fft_size`. Use `--nsamples` only when you're intentionally truncating the read segment.

  Example scenarios:
  * `--start_sample=0.25*total`,  `--fft_size=0.5*total`: Peasoup reads `25%` to `75%` of the filterbank time samples.
  * `--start_sample=0.25*total`, `--nsamples=0.25*total`, `--fft_size=0.5*total`: Peasoup reads only `25%` to `50%` of the filterbank samples, and pads an additional `0.25*total` of zeros before searching.

* **Coherent DM Correction (`--cdm`)**: If your filterbank file has been coherently dedispersed to a non-zero DM, you can now inform Peasoup using the `--cdm` flag. This modifies the acceleration plan, making the search step size finer near the coherent DM value and improving sensitivity.

* **Single Precision Harmonic Sums**: Enabled via 
`--single_precision_harmonic_sums`. Reduces GPU memory and speeds up harmonic summing.

* **Presto-Compatible Dedispersed Time Series**: Run Peasoup in "dedispersion-only" mode with `-d` and `--nosearch`. This dumps `.dat` files compatible with PRESTO. No barycentric correction is applied. Equivalent to PRESTO’s `prepdata -nobary -dm $dm $input_file`.

* **Live Progress Bar**: Useful for multi-day or multi-week searches. Activate it with the `-p` flag.

---

## Installation

### Docker

```bash
docker pull vishnubk/peasoup
```

### Singularity / Apptainer

```bash
apptainer pull docker://vishnubk/peasoup
```

### Build from Source (Advanced)

```bash
git clone https://github.com/vishnubk/dedisp.git
cd dedisp
make
make install

cd ..
git clone https://github.com/vishnubk/peasoup.git
cd peasoup
make
make install
```

Peasoup supports GPU architectures from `sm_60` to `sm_90`. If you're using a different architecture, edit `Makefile.inc` and add the appropriate `-gencode` flags.

---

## Acceleration Search

Use `--acc_start`, `--acc_end`, and either `--dm_file` or the `--dm_start`/`--dm_end` range.

### Basic Usage for Full Length Acceleration Search

```bash
peasoup -i data.fil \
        --fft_size 67108864 \
        --limit 100000 \
        -m 7.0 \
        -o output_dir \
        -t 1 \
        --acc_start -50.0 \
        --acc_end 50.0 \
        --dm_file my_dm_trials.txt \
        --ram_limit_gb 180.0 \
        -n 4 \
        -p 
```

> ⚠️ Always specify `--fft_size`. Peasoup defaults to the next lowest power-of-two if it's missing. While `cuFFT` supports efficient FFTs for sizes composed of 2, 3, 5, or 7 as prime factors, performance can vary across GPUs. For large-scale surveys, we recommend benchmarking different FFT sizes and explicitly setting `--fft_size` to avoid issues from observations that fall slightly short of the next optimal size.

Peasoup still supports specifying a DM range using `--dm_start` and `--dm_end`, allowing dedisp to generate internal trial steps. However, we strongly recommend using the `--dm_file` flag to provide full control over dispersion trials.
You can generate `dm_file` using `DDplan.py` from PRESTO. An example file is available [here](https://github.com/vishnubk/peasoup/blob/master/examples/sample_input_files/dm_file.txt).

---

### Segmented Acceleration Search

```bash
peasoup -i data.fil \
        --start_sample 4194304 \
        --fft_size 33554432 \
        --acc_start -100.0 \
        --acc_end 100.0 \
        --dm_file dm_trials.txt \
        --cdm 33.0 \
        -n 4 -t 1 -p -o output_dir
```

---

### Folding Acceleration Candidates

#### Using PulsarX

Use the `segment_pepoch` from Peasoup’s XML output (example [here](https://github.com/vishnubk/peasoup/blob/master/examples/sample_output/acceleration_search.xml)) as the reference epoch.

```bash
psrfold_fil -v -t 12 --candfile pulsarx.candfile \
    -n 64 -b 64 --template meerkat_fold.template \
    -f data.fil --pepoch ${segment_pepoch} -o results
```

Example `pulsarx.candfile`:

```
#id DM accel F0 F1 F2 S/N
0 46.840000 -38.537781 275.478302 0 0 8.938008
1 46.750000 548.444214 162.808395 0 0 8.425230
```

Bonus Tip: Use `psrfold_fil2` for faster dedispersion+folding of hundreds of candidates.

#### Using prepfold (PRESTO)

Convert acceleration to Ṗ and shift period to the start of the FFT:

```python
def a_to_pdot(P_s, acc_ms2):
    c = 2.99792458e8
    return P_s * acc_ms2 / c

def period_correction_for_prepfold(p0, pdot, tsamp, fft_size):
    return p0 - pdot * fft_size * tsamp / 2
```

Then fold:

```bash
prepfold -topo -noxwin -p ${corrected_period} -pd ${pdot} -dm ${dm} data.fil
```

#### Using DSPSR

Example predictor file:

```
SOURCE: J1546-5431
EPOCH: 55739.5399653
PERIOD: 1.466892342 s
DM: 316.2835
ACC: 1.25571819897
RA: 15:46:48.00
DEC: -54:31:00.216
```

```bash
dspsr -P predictor.txt -O folded_output data.fil
```

---

## Template Bank Searches

### Generating a Template-Bank

Use the [`template_bank_generator`](https://github.com/erc-compact/template_bank_generator) repository to create a `.txt` file with one template per line. Each line should contain Keplerian parameters.

Examples are available [here](https://github.com/vishnubk/peasoup/blob/master/examples/sample_input_files).

---

### Basic Usage: Template Bank Peasoup

```bash
peasoup -i data.fil \
        --start_sample 4194304 \
        --fft_size 33554432 \
        -K circular_orbit_template_bank.txt \
        --dm_file dm_trials.txt \
        --cdm 33.0 \
        -n 4 -t 1 -p -o output_dir
```

### Segmented template bank Searches

Segmented template bank searches follow the same logic as segmented acceleration searches described above. Just pass the appropriate template bank file for the observation time corresponding to your search segment using the `-K` flag.

---

### Folding Keplerian Parameter Search Candidates

The `segment_pepoch` corresponds to the start of the FFT segment. No conversion required.

#### Using PulsarX

```bash
psrfold_fil -v -t 12 --candfile keplerian_pulsarx.candfile \
    -n 64 -b 64 --template meerkat_fold.template \
    -f data.fil --pepoch ${segment_pepoch} -o results
```

Example `keplerian_pulsarx.candfile`:

```
#id DM accel F0 F1 F2 Pb A1 T0 OM ECC S/N
0 20.0 0 399.9958801269538 0 0 0.04166666671427778 2.32141701093094 50000.02083333336 0 0 11.1497869491577
```

#### Using prepfold

```bash
prepfold -topo -noxwin -p ${xml_period} -dm ${dm} -bin \
         -pb ${xml_pb} -x ${xml_a1} -To ${xml_t0} -w ${xml_omega} -e ${xml_ecc} data.fil
```

---

### Optional Features

* `--exact_resampler`: Use linear interpolation instead of nearest-neighbor. Slower but helpful for known sources.
* `--distill_circular_orbit_cands`: Enables candidate filtering in template bank mode (currently off by default).


### Annealed circular-orbit search

Use `--anneal_search` to search the circular-orbit parameters with a population of
annealed chains. The DM list must contain exactly one value. Orbital angular
frequency `n` is in radians per second, `a1` is in light seconds, and orbital
phase is sampled on `[0, 2*pi)`.

```bash
peasoup -i data.fil --fft_size 33554432 \
    --dm_file one_dm.txt --anneal_search \
    --anneal_n_min 0.00035 --anneal_n_max 0.00175 \
    --anneal_a1_min 0.1 --anneal_a1_max 4.0 \
    --anneal_chains 128 --anneal_iterations 100 --anneal_seed 1 \
    --min_freq 0.1 --max_freq 1100 -o output_dir
```

Each generation evaluates one proposed template per chain against the same
dedispersed time series. A proposal is always accepted if its best Fourier S/N
improves; a lower S/N can be accepted according to a cooling schedule. Local
moves and differences between other chains supply the proposals. The first
generation of proposals sets the starting temperature from the median observed
S/N loss; by default it cools to 5% of that temperature. The search uses one GPU in
this version, with templates processed sequentially on that GPU.

### Acceleration and jerk

For a constant acceleration search, use `--anneal_search --anneal_mode acc`
with `--anneal_acc_min` and `--anneal_acc_max` in m/s². To fit acceleration
and jerk jointly, use `--anneal_mode jerk` and also give
`--anneal_jerk_min` and `--anneal_jerk_max` in m/s³. The default `orbit`
fits circular orbital templates. Each run uses a DM file with exactly one
value. All three modes generate their own templates.

### Cooling and initial walkers

A loss of `d` in S/N is accepted with probability `exp(-d/T)`. The
equivalent inverse temperature is `1/T` and increases as the run cools.
With progress `u` between the first and last updates, the schedule is
`T = T_start * ratio ** (u ** power)`.
`--anneal_final_temperature_ratio` sets the endpoint (default `0.05`);
`--anneal_cooling_power` sets the shape (default `1`). A power greater
than 1 keeps the temperature higher in the middle of the run. Neither
parameter changes the proposal width. By default, local proposals use a
standard deviation of 5% of each search range.

`--anneal_init random` draws walkers independently and uniformly.
`--anneal_init stratified` places one walker in each equally sized stratum
along each model parameter. In multiple dimensions it shuffles the strata
independently for each axis. This gives broader marginal coverage at the
same initialization budget, without laying down a full Cartesian grid.
For targeted follow-up, give narrower bounds around the parameters of
interest. Use separate wide-bound runs for blind comparisons.

### Optional mixed proposal widths

For orbit, acc and jerk, `--anneal_step` sets the ordinary Gaussian
standard deviation as a fraction of each full parameter range (default
`0.05`). Orbital period is sampled in angular frequency, with phase
wrapping over 2π. Both special groups default to zero chains. Leaving
them off keeps the original proposal schedule and trace columns.

To try 40 wide, 120 ordinary and 40 refinement chains, replace the chain
count and iteration options in an annealed-search command with

```bash
--anneal_chains 200 --anneal_iterations 999 \
--anneal_step 0.05 --anneal_explore_chains 40 --anneal_explore_step 0.15 \
--anneal_refine_chains 40 --anneal_refine_start 0.5 \
--anneal_refine_step 0.005 --anneal_refine_separation_hz 0.010
```

This still evaluates 200,000 templates including initialization. The first
update uses ordinary proposals for every chain to estimate the initial
temperature. Starting at update two, the first 40 chains take wider local
steps. Both ordinary and wide chains keep the 30% difference proposal
when at least three chains are available.

At progress `u > s`, with `s = --anneal_refine_start`, the last 40 chains
propose around the strongest distinct peaks among the previous generation's
per-chain historical bests. Rank by descending S/N, break ties by chain ID
and require frequency differences strictly greater than the configured
separation in Hz. Ranking uses reported frequency without harmonic grouping.
The center for each rank may change every update. Gaussian width decays
as `step * (refine_step / step) ** ((u - s) / (1 - s))`. Refiners without
a distinct center use ordinary proposals. Every proposal competes with
the receiving chain's current score under the same temperature schedule.
Rejection preserves its current state. For one or zero updates, all moves
use the original schedule.

Group sizes must be nonnegative and sum to at most the total number of
chains. Widths must be in (0,1], with active widths ordered as
`refine_step <= step <= explore_step`. Start must be in [0,1) and the
frequency separation must be finite and nonnegative. The example uses
the defaults for all widths, start and separation.

Mixed runs append three numeric fields to `anneal_trace.csv`.
`move_kind` codes initialization (0), ordinary (1), chain difference (2),
wide (3) and refinement (4). `move_sigma` is the Gaussian width as a
fraction of the full range, including just the 1% jitter for difference
moves. `center_chain` identifies the donor's previous best for refinement
and the receiving chain otherwise. The new settings are in `overview.xml`.
The mixed schedule is experimental. Compare target recovery and noise
controls at fixed cost before changing production settings.

### Known sources and pilot searches

`--frequency_mask_file known.txt` excludes specified peaks from scoring
and candidate collection. Each row is `center_hz half_width_hz [harmonics=N]`.
For a weak known source, `harmonics=1` limits the physical components to the
fundamental. A larger `N` also excludes the first `N` physical harmonics.
On a harmonic-sum spectrum, a component at `h*f` can contribute at
`h*f/k` for each summed harmonic `k`; these mapped bins are excluded too.
Rows without an explicit count use the legacy automatic range up to
`--max_freq`. Frequencies refer to this observation and processing frame.

For a fixed DM run, first select catalog sources close in DM (for example
within 2 pc cm⁻³ as a starting test). Use catalog or predicted observed
frequencies as provisional centers. For strong sources, use a separate
pilot run at the same data segment, DM, FFT length and search model. Restrict
its scoring band to the vicinity of one expected fundamental at a time.
For example, start with 16 walkers and 16 updates, and inspect the peak
frequencies in `anneal_trace.csv` across credible high-score templates.
Verify the peak against the expected fundamental or fold it before adding
it to the mask. A single pilot winner cannot measure drift across all
templates. Choose widths to cover the observed spread and allow for FFT bin
rounding, then compare a masked and unmasked run with otherwise identical
inputs. Pilot results are added to the mask file by the operator before a
fresh search.

For the Terzan 5 catalog workbook, `tools/ter5_frequency_mask.py` generates
the mask and an audit CSV. It reads the spin period and full-orbit velocity
bound from the catalog, so it does not require the orbital phase at the
observation date. For sources without orbital parameters it uses the median
bound of the catalog binaries as a starting width. It adds three FFT bins
and 10% of the starting width for other sources. For A, C and N it uses a
50% margin, a floor of 0.025 Hz and four physical harmonics, including their
folded aliases. The `--dm` filter applies to other sources only.

`--tstart-mjd` uses the segment start (UTC MJD) and its duration to estimate
the FAST topocentric center. If the start is omitted, the script keeps the
catalog center and adds a conservative allowance for the observer's motion
instead. Set `PYTHON` to the absolute path of the Python interpreter in
your environment. Example:

```bash
"$PYTHON" tools/ter5_frequency_mask.py pulsar_list_Ter5.xlsx \
  --tstart-mjd 60786.06539045983 --fft-seconds 1284.4762 --dm 238.47 \
  --output known.txt
```

Use `--strong-only` for the three bright sources or `--exclude J1748-2446ae`
to leave a known target available for a recovery test. The script requires
`openpyxl` and, for the topocentric conversion, `astropy`.

#### Optional search-dependent half widths

Use the original CSV for the **same observation segment and frequency frame**.
The CSV from the Terzan 5 v1 workflow includes its per-source overrides and
target omissions. The generic catalog generator above uses different defaults.
Pass one set of bounds to the generator and to Peasoup. For example, in Bash

```bash
limits=(--anneal_n_min 0.0001 --anneal_n_max 0.0008 --anneal_a1_min 0.02 --anneal_a1_max 2.5)
"$PYTHON" tools/ter5_trial_mask.py v1.csv --output trial.txt "${limits[@]}"
# Include "${limits[@]}" and --frequency_mask_file trial.txt in the same annealed search.
```

Alternatively use `--bounds-file long.txt` or `--bounds-file command.sh` in
place of the array. The file must contain a single set of literal numerical
Peasoup options. No shell code runs. For orbital searches supply both limits
of n (rad/s) and a1 (light seconds). The standard circular resampler uses
`s = n_max * a1_max`. For `--anneal_mode acc` or `jerk`, include the corresponding
Peasoup bounds and `--fft-seconds T` (actual FFT size times sample interval).
The conservative bound for the endpoint-detrended resampler is
`s = (max|a| T/2 + max|j| T²/3) / c`, with zero jerk in acc mode.

For center f and physical orbital half width w (zero when unavailable), use
`max(original half width, w + (f+w)*s + margin)`. The default margin is
0.002 Hz. The original width remains a floor, including for isolated sources.
The output CSV records the inputs, shift and final widths. Only masked rows
go into the text file. Physical harmonic counts stay unchanged unless
`--trial-harmonics` is supplied to raise I to at least 8 and M, W, E, ae and at
to at least 2 for the multiscale campaign. Peasoup handles the
harmonic and subharmonic mapping. Regenerate the file when bounds change.
The tool uses the Python standard library and does not change Peasoup defaults.

For example, set `FIL` to your filterbank and `DM_FILE` to a file containing
the single DM. This pilot tests a source expected near 115.4 Hz. Replace
the acceleration bounds, frequency window and FFT length for your data.

```bash
bin/peasoup -i "$FIL" --dm_file "$DM_FILE" --fft_size 1048576 -t 1 -n 4 \
  --min_freq 115.2 --max_freq 115.6 --anneal_score_only \
  --anneal_search --anneal_mode acc --anneal_acc_min -50 --anneal_acc_max 50 \
  --anneal_chains 16 --anneal_iterations 16 --anneal_init stratified \
  --anneal_seed 1 -o pilot
```

After checking the pilot, write a reviewed row such as
`115.418 0.025 harmonics=8 # example only` and any other catalog rows to
`known.txt`. For the main run, use your full frequency band, a new output
directory and `--frequency_mask_file known.txt`. Keep the mask file and
pilot results with the main search output so the selection can be reproduced.

The output directory contains:

* `anneal_trace.csv`: every evaluated template, acceptance decision, current
  chain state, historical best, peak frequency, harmonic number, and temperature.
  Generation zero records the initial templates.
* `anneal_best.csv`: one historical best result per chain.
* `anneal_global_best.csv`: the highest S/N among those chain results.
* `anneal_generation_times.csv`: elapsed time for each generation. Add
  `--anneal_profile_steps` to include stage columns in this same file.
* `overview.xml`: conventional candidates above `--min_snr` from the chain-best
  templates, after normal candidate processing and `--limit`.

For equal-budget optimizer comparisons, add `--anneal_score_only` to both runs.
The anneal CSV files and `overview.xml` timings are still written, but the
chain-best templates are not searched again for conventional candidates and
`overview.xml` has no candidates. For example, 16 chains with 31 updates and
512 chains with zero updates each score 512 new templates. Compare their best
S/N values and `anneal_generation_times.csv`; run without this flag when
candidate output is needed. The XML search parameters record the mode, bounds,
chain count, update count, and seed.

The CSV score is the maximum finite normalized spectral value over the requested
frequency range and harmonic sums, including peaks below `--min_snr`. It is a
search objective, not a calibrated detection significance or a posterior
probability. Its frequency may change between generations, so inspect the trace
and validate promising candidates by folding. Reusing one DM avoids repeated
dedispersion during the search. A fixed seed reproduces the proposal and
acceptance sequence on the same input and GPU setup.

Use `--anneal_profile_steps` on a short run to diagnose where each generation
spends time. It is optional so normal throughput runs avoid CUDA-event and
per-template timing overhead. The extended `anneal_generation_times.csv` keeps
the original `generation,elapsed_seconds` columns and adds:

* `templates`: templates evaluated in the generation (generation zero is the
  initialization).
* `resample_cuda_seconds`, `fft_cuda_seconds`, `power_cuda_seconds`,
  `normalise_cuda_seconds`, `harmonic_cuda_seconds`: CUDA-event intervals for
  the corresponding GPU stages, summed over templates. The power column is
  formation of the interpolated power spectrum. These are stream intervals,
  which can include gaps between kernels, rather than isolated kernel times.
* `peak_score_wall_seconds`: the host elapsed time for `find_max`, including
  its GPU reductions and host synchronization. Profiling synchronizes after
  harmonic summing so this column excludes waiting for earlier GPU stages.
* `evaluate_wall_seconds`: complete per-template evaluation, including the
  CUDA timing overhead; it contains the GPU stages and peak scoring and must
  not be added to those individual columns.
* `proposal_cpu_seconds`: generation of trial templates; for generation zero,
  initialization. `update_cpu_seconds`: accept/reject decisions and
  chain-state changes, excluding trace writing. `trace_io_wall_seconds`:
  trace CSV writes and its per-generation flush. `other_wall_seconds` is the
  remaining generation time, including allocations, temperature calculation,
  and profiling bookkeeping.

These timings cover the annealed-search loop only. Dedispersion, initial
red-noise processing, the final candidate pass, and XML writing happen outside
the generation loop. To estimate profiling overhead, run identical short jobs
with and without `--anneal_profile_steps` and compare total elapsed seconds or
templates per second; do not use the profiled throughput as the production
throughput without that comparison.

Run `make test` for CPU tests of chain updates, command-line parsing, and a
synthetic circular-orbit signal against an equal-budget random search. A CUDA
build and an end-to-end injected filterbank test require a machine with the
Peasoup GPU dependencies installed.


## Benchmarks on A100 GPUs

Peasoup’s performance scales with FFT size and the number of harmonic sums. The table below shows the measured runtimes (in seconds) per binary trial, per DM trial, per beam on an A100 80 GB GPU. 

| FFT Size | 8 Harmonics (-n 3) | 16 Harmonics (-n 4)| 32 Harmonics (-n 5)|
| -------- | ----------- | ------------ | ------------ |
| 2²⁴      | 0.00087     | 0.00126      | 0.00139      |
| 2²⁵      | 0.00173     | 0.00252      | 0.00277      |
| 2²⁶      | 0.00327     | 0.00477      | 0.00525      |

These numbers are useful baselines when estimating total search runtime. Actual performance may vary depending on your GPU model and the amount of RFI in your data.


## Acknowledgements

Peasoup was developed by Ewan Barr with contributions from Vishnu, Vivek, Prajwal, Yunpeng, and Jiri. It has been used to discover over 200 pulsars. See [How to cite](#how-to-cite) for the original project and the annealing extension.



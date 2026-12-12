# Optional Peasoup annealing experiments

These experiments leave the default Peasoup build unchanged. See the repository README for upstream attribution. Observations, catalogues, site-specific bindings and run outputs are excluded.

## Terzan 5 mask stress test

See ter5/protocol.md for the design. From experiments/ter5 create inputs, reports, logs and runs directories. Supply inputs/pulsar_list_Ter5.xlsx and inputs/manifest.tsv (source, beam, status, clean, raw, mjd, tsamp, samples) for the observations listed in scripts/prepare.py. Run scripts/prepare.py, scripts/variants.py and scripts/focus.py in order with the same Python interpreter. Submit scripts/search.pbs for each PLAN (base, test, check, focus) with absolute EXPERIMENT_ROOT and PEASOUP_BIN paths and one allocated GPU visible. Run scripts/analyze.py and scripts/compare.py after completion. plot.py requires a local paper style. Check observatory coordinates with scripts/site_check.py before reusing the historical mask centres.

## Annealing trials

Use a separate clean checkout. Apply experiments/anneal/anneal.patch with git apply and copy experiments/anneal/scripts/pilot.hpp to include/pilot.hpp before rebuilding. For the frequency band experiment also apply bands.patch after anneal.patch and use bands.hpp as include/pilot.hpp instead. The replay variant uses replay.hpp and PILOT_FIXED_FILE. These drivers use PILOT_REPS with a single DM, one GPU and score-only orbital search. The analysis scripts expect the corresponding private run directories. Treat the scores as search statistics, not posterior samples.

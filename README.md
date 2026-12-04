# Estimating logical error risk beyond local decoder agreement

This package reproduces the numerical results and four vector figures for
*Estimating logical error risk beyond local decoder agreement*. It includes
measured logical outcomes, paired decoder predictions, detector error models
and simulated records. The hardware analysis starts from archived shot-level
data. Timing comparisons use the recorded benchmark measurements.

## Reproduction

Extract the ZIP into an empty directory and open a terminal there. Use 64-bit
Python 3.12. For the figures, install pdfLaTeX with standalone, TikZ and Latin
Modern, and add both `pdflatex` and Poppler's `pdftoppm` to PATH. The reference
build used Python 3.12.10, MiKTeX-pdfTeX 4.23 (MiKTeX 25.12), Poppler 26.11.0
and the versions in `requirements.txt`.

On Windows, use PowerShell:

    py -3.12 -m venv .venv
    .\.venv\Scripts\python.exe -m pip install -r requirements.txt
    .\.venv\Scripts\python.exe -B reproduce.py

On macOS or Linux, use `python3.12 -m venv .venv` and substitute
`./.venv/bin/python` for the Windows interpreter in the two commands above.

The replay runs offline after dependency installation. It writes the numerical
tables and figures to output/. It checks the exact fractions for Figure 1b, the
hardware strata for Figure 1c, per-file and pooled risks, and the matched and
common-noise controls. The reference directory contains numerical table bodies,
printed values and the checksums of the reference vector figures. These checksums
apply to the reference rendering environment; fonts or other TeX distributions
can produce different PDF bytes. A successful full run ends with
`Four vector figures reproduced byte for byte.` To check all numbers and tables
on a system without TeX or Poppler, add `--tables-only` to the last command.

## Inputs and analyses

- Figure 1b uses all logical sectors of the one-round Kunlun model to obtain
  exact rational failure probabilities for three observed syndromes.
- Figure 1c and Supplementary Table 13 use minimum fault counts by logical
  class. Table 14 compares errors on shots exchanged by the two selection rules.
- Supplementary Table 15 uses ten-round simulated surface-code memories at a
  common physical noise level. The common_noise directory contains the two
  rankings, fixed predictions and sampled outcomes for all three distances.
- Supplementary Table 16 learns a Lee cutoff from the earlier half of each
  Kunlun file. The cutoff and the risk model trained on the earlier period are
  then applied to later shots. The reference comparison conditions on the exact
  score. The sensitivity comparison conditions on quantile bands.

The analysis directory contains the article's Python and TikZ sources.
The reproduccion_publica directory contains the shared numerical routines and
hash-anchored extracts used by the article. The matched_cache directory contains
the three Willow models and paired simulation arrays for the PyMatching control.
Raw experimental acquisitions are available from [Google Quantum AI](https://doi.org/10.5281/zenodo.13273331)
and the [Kunlun collaboration](https://doi.org/10.5281/zenodo.17706106).
The earlier [source-data release](https://doi.org/10.5281/zenodo.24794318)
accompanies the extended study of structural blind spots and certified risk.
It supplies shared decoder routines, catalogues and paired records. The
article-specific calculations for Figures 1b–c and Supplementary Tables 13–16
are in this package. Consult the original deposits for third-party data terms.

## Regenerating the common-noise shots

The default command rescores the saved rows. To also generate and decode the
150,000 shots from the seed, set QEC_REPLAY_WORK to an empty work directory.
Build the ordered LSD extension into its native subdirectory using the bundled
source builder, which fetches the pinned ldpc sources and needs a C++20 compiler.
From the extracted directory in PowerShell, run:

    $env:QEC_REPLAY_WORK = Join-Path $PWD 'native-work'
    .\.venv\Scripts\python.exe -B reproduccion_publica/src/stage5_deployable/build_ordered.py "$env:QEC_REPLAY_WORK/native"
    .\.venv\Scripts\python.exe -B reproduce.py --resample-common-noise

The last command writes new shot arrays to `output/resampled/`. For each
distance it checks the circuit and sampled-record hashes and compares every
Lee score, gap, prediction and logical outcome against the bundled arrays.

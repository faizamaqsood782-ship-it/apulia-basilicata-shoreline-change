# COAST: A Site-Adaptive Framework for Threshold and Deep-Learning Shoreline Extraction and Change Assessment on the Microtidal Coasts of Apulia and Basilicata (1990–2024)

Faiza Hasin, Michele Mossa, Mario Alessandro Bochicchio, Francesco Nirchio

Code, data and results of the paper and its Supplementary Material. The study maps annual shorelines along
777 km of the mainland coast of Apulia and the Ionian coast of Basilicata (Italy), on 7,316 transects at
100 m, and measures how much of the apparent shoreline change comes from the imagery and the method rather
than from the coast.

COAST (Canny–Otsu and Artificial-intelligence Shoreline Tracking) is a site-adaptive framework: the extraction
method is not fixed in advance. Both the threshold and the network family run on every coast, and independent
evidence from that coast chooses between them; their outputs are never merged.

1. extract shorelines with both an unsupervised edge-guided threshold and supervised networks;
2. score both blind against independent waterline checkpoints, stratified by coast type;
3. select the method per coast type (or sector) with a rule fixed in advance: an alternative replaces the
   threshold only if the 95% bootstrap interval of the paired error difference shows it is better; a tie
   keeps the threshold;
4. apply the selected method unchanged across a sensor-consistent series, one method per series and stretch.

On these coasts the rule selected Canny–Otsu everywhere.

| Series | Imagery | Shorelines | Use |
|---|---|---|---|
| Landsat 5/7 TM/ETM+, 30 m | annual median composites | 1990, 1993, 1998, 2002, 2009 | change rates 1990–2009 |
| Sentinel-2 MSI, 10 m | annual median composites | every year 2016–2024 | change rates 2016–2024 |
| Landsat 8/9 OLI, 30 m | annual median composites | 2014, 2018, 2024 | sensor offsets and network tests |

Main methods:

- **Shoreline extraction:** edge-guided Otsu threshold on NDWI (Canny–Otsu), compared with U-Net and
  DeepLabV3+ networks trained on NDWI-derived labels.
- **Accuracy test:** 350 blind waterline points digitised on 20 cm orthophotos (2019), stratified by coast type.
- **Change rates:** DSAS statistics (LRR, WLR, EPR, NSM, SCE) in an open Python implementation, checked against
  DSAS 6.2.104.
- **Artefacts:** the TM/ETM+ to OLI sensor step, year-to-year water-threshold shifts (seven threshold
  variants), leave-one-date-out tests and the error shared by all transects of a sector.

## Repository layout

```
paper/                  LaTeX source of the paper (main.tex, references.bib, figures) and paper.pdf
supplementary/          LaTeX source of the Supplementary Material and supplementary.pdf
config/                 one settings file per coastal sector
scripts/                the workflow (each script starts with a description and its usage)
tests/                  unit tests (pytest)
environment.yml         Python environment of the workflow
environment-training.yml  Python environment for training the networks

data/raw/               public inputs: ISTAT 2026 boundaries, ISPRA coastal lithology 2006,
                        ISPRA tide constituents 2001–2014, OpenStreetMap rivers/reservoirs/dams
data/processed/         study area and reference coastline, tide ranges, shoreline uncertainty,
                        checkpoints with the digitised waterline, network labels, Landsat scene counts

outputs/shorelines/     annual shorelines per sector (Landsat and Sentinel-2)
outputs/dsas/           transects, baselines and rate statistics of every series, DSAS check on Bari
outputs/evaluation/     checkpoint errors, network test metrics, threshold variants and robust trends
outputs/predictions/    2018 water maps at Bari: Canny–Otsu, NDWI–Otsu, U-Net, DeepLabV3+
outputs/models/         training histories of the pooled U-Net and DeepLabV3+
outputs/engine/         per-image MNDWI shoreline positions and sensor offsets (Ionian Basilicata)
outputs/coast_type/     coast type of every transect
outputs/regional/       rates by sector, municipality and region; threshold sensitivity
outputs/review/         method selection by coast type and sector, sensor offsets, shared error,
                        leave-one-date-out tests and supplementary-table data
outputs/maps/           erosion/accretion lines as KML for Google Earth
outputs/paper/          the figures of the paper and Supplementary, the tables behind them, and
                        paper_numbers.txt (every number quoted in the text)
```

Sectors: `foggia`, `bat` (Barletta-Andria-Trani), `bari`, `brindisi`, `lecce`, `taranto` and `metaponto`
(Ionian Basilicata).

## Workflow

Most steps run per sector with `--config config/<sector>.yaml`; `scripts/run_sectors.ps1` runs one step
for several sectors in turn.

| Step | Scripts |
|---|---|
| 1. Study area and settings | `download_istat_boundaries.py`, `build_study_area.py`, `make_sector_configs.py`, `download_ispra_coast.py` |
| 2. Tide range | `download_ispra_constituents.py`, `tide_range_from_constituents.py` |
| 3. Annual composites (Google Earth Engine) | `check_landsat_availability.py`, `build_landsat_composites.py`, `build_sentinel2_composites.py`, `compare_cloud_masks.py` |
| 4. Shorelines | `extract_shorelines.py` (Canny–Otsu), `shoreline_uncertainty.py` |
| 5. Transects and rates | `prepare_dsas_inputs.py`, `transect_analysis.py`, `rates_on_dsas_transects.py`, `dsas_rates_from_project.py` |
| 6. Coast type | `coast_type.py` |
| 7. Accuracy test and method selection | `prepare_shoreline_checkpoints.py`, `shoreline_checkpoint_app.py`, `score_checkpoints.py`, `summarise_checkpoints.py`, `method_selection.py` |
| 8. Networks | `prepare_draft_labels.py`, `prepare_review_chips.py`, `label_review_app.py`, `apply_label_decisions.py`, `tiling.py`, `train_segmentation.py`, `predict_water_maps.py`, `evaluate_segmentation.py`, `segmentation_eval.py` |
| 9. Sensor offsets | `shoreline_engine.py`, `engine_transects.py`, `review_analyses.py` |
| 10. Threshold robustness | `check_local_threshold.py`, `summarise_threshold_check.py`, `review_s2_leave_one_out.py`, `leave_one_date_out.py` |
| 11. Regional results | `regional_summary.py`, `plot_rate_comparison_regions.py` |
| 12. Paper | `paper_statistics.py`, `make_paper_figures.py`, `plot_change_map.py`, `osm_hydro.py`, `make_supplementary_tables.py`, `export_change_kml.py` |

Run the tests with `python -m pytest tests`.

Steps 3 and 9 use Google Earth Engine: replace `your-ee-project` in the `earth_engine: project:` field of
each file in `config/` with your own Google Cloud project, and authenticate once with `earthengine authenticate`.

## Files not in this repository

| File | Reason | How to get it |
|---|---|---|
| Annual Landsat and Sentinel-2 composites (about 7.8 GB) | too large for GitHub | re-create with step 3 |
| Orthophoto chips of the checkpoints (AGEA, Regione Puglia, 2019) | not ours to redistribute | Puglia SIT service, `prepare_shoreline_checkpoints.py` |
| Per-image shorelines of Ionian Basilicata (`outputs/engine/metaponto/shorelines.jsonl`, 101 MB) | above the GitHub file limit | `shoreline_engine.py` |
| Trained network weights | large binary files | re-train with step 8 |

## Data sources and credits

- Landsat Collection 2 Level-2: courtesy of the U.S. Geological Survey.
- Sentinel-2 Level-2A: Copernicus programme of the European Union.
- Administrative boundaries and coastline: ISTAT, generalised limits of 1 January 2026.
- Coastal lithology (Assetto costiero 2006) and tidal constituents: ISPRA.
- Orthophotos 2019: AGEA and Regione Puglia.
- Rivers, reservoirs and dams: © OpenStreetMap contributors, Open Database Licence (ODbL).

## Licence

The code is released under the MIT Licence (see `LICENSE`). The third-party input data keep the licences
of their providers listed above.

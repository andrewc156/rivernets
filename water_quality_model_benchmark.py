# Imports
from pathlib import Path
import json
import os
import pickle
from collections import defaultdict
import warnings

import numpy as np
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, SplineTransformer
from sklearn.linear_model import LinearRegression, Ridge, ElasticNet
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.dummy import DummyRegressor
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.exceptions import ConvergenceWarning

warnings.filterwarnings("ignore", category=ConvergenceWarning)

RANDOM_STATE = 42

BENCHMARK_DIR = Path("data/benchmark_data")
BASIN = os.environ.get("BENCHMARK_BASIN", "whole")
if BASIN not in ("whole", "upper", "upper_minus_san_juan"):
    raise ValueError("BENCHMARK_BASIN must be whole, upper, or upper_minus_san_juan")
# Set this to 1--24 to refit on UTC station-day means in a separate output folder.
DAILY_MIN_HOURS = None
if "BENCHMARK_DAILY_MIN_HOURS" in os.environ:
    DAILY_MIN_HOURS = int(os.environ["BENCHMARK_DAILY_MIN_HOURS"])
    if not 1 <= DAILY_MIN_HOURS <= 24:
        raise ValueError("BENCHMARK_DAILY_MIN_HOURS must be between 1 and 24")
    if not os.environ.get("BENCHMARK_RESULTS_DIR"):
        raise ValueError("Daily runs require a dedicated BENCHMARK_RESULTS_DIR")
GRAPH_PENALTY_TEST = os.environ.get("BENCHMARK_GRAPH_PENALTY_TEST", "")
if GRAPH_PENALTY_TEST not in (
    "", "covariates", "anchor-0.01", "anchor-0.1", "mixing-pairwise", "mixing-half",
    "huber-0.25", "huber-0.75", "geology",
):
    raise ValueError(f"Unknown graph penalty test: {GRAPH_PENALTY_TEST}")

# Feature selection
#   inner (default): in every outer fold, each model picks its feature set
#       from FEATURE_CANDIDATES (see "Feature Candidates") by inner-LOO MSE
#       only, so the held-out node never influences which features are used.
#   fixed: every model uses the hand-picked TARGET_CONFIGS features
#       (the Nov 5 benchmark).
# BENCHMARK_FS_K / BENCHMARK_FS_STATIC set the candidate grid.
# BENCHMARK_FS_SEARCH:
#   two_stage (default): pick the feature set at a reference setting of each
#       model, then tune the model's settings on that set. Cost is about
#       (candidates + settings) inner-LOO passes instead of their product.
#   joint: search every (feature set, settings) pair.
# BENCHMARK_INNER_STRIDE=k fits the inner-loop sklearn models on every k-th
#   hour of each node (outer refits always use all rows). 1 = exact.
FEATURE_SELECTION = os.environ.get("BENCHMARK_FEATURE_SELECTION", "inner")
FS_K_VALUES = [int(k) for k in os.environ.get("BENCHMARK_FS_K", "1,2,4").split(",") if k]
FS_STATIC_OPTIONS = [
    s for s in os.environ.get("BENCHMARK_FS_STATIC", "none,local_slope,reduced").split(",") if s
]
FS_SEARCH = os.environ.get("BENCHMARK_FS_SEARCH", "two_stage")
INNER_STRIDE = int(os.environ.get("BENCHMARK_INNER_STRIDE", "1"))

if FEATURE_SELECTION not in ("inner", "fixed"):
    raise ValueError("BENCHMARK_FEATURE_SELECTION must be 'inner' or 'fixed'")
if FS_SEARCH not in ("two_stage", "joint"):
    raise ValueError("BENCHMARK_FS_SEARCH must be 'two_stage' or 'joint'")
if INNER_STRIDE < 1:
    raise ValueError("BENCHMARK_INNER_STRIDE must be >= 1")

# Discharge (opt-in), see "Discharge" below:
#   ""          off (default)
#   "baseline"  keep only rows where discharge is measured, but do not use it,
#               so it is the paired baseline for "on"
#   "on"        same rows; every feature candidate is offered with and without
#               the discharge anomaly, chosen in the inner loop
#   "required"  include the discharge anomaly in every feature candidate
DISCHARGE_MODE = os.environ.get("BENCHMARK_DISCHARGE", "")
# "baseline" / "on" both require flow at the same node at t and t-24 hours.
# Only "on" adds the log change as a shared coefficient to every candidate.
DISCHARGE_CHANGE = os.environ.get("BENCHMARK_DISCHARGE_CHANGE", "")
DISCHARGE_REFERENCE = os.environ.get("BENCHMARK_DISCHARGE_REFERENCE", "")

# Neighbour readings (opt-in): BENCHMARK_NEIGHBOUR=on adds the feature nbr_anom,
# the same-hour anomaly of the target at the nearest gauged stations, to every
# feature candidate as a second version ("... + N"); the inner loop chooses.
# For a row of station i at hour t:
#     nbr_anom = mean over the NEIGHBOUR_K stations j nearest to i (effective
#                resistance on the distance-weighted graph) that report the
#                target at hour t, of (y_jt - mean_j) / sd_j
# with mean_j and sd_j over station j's training rows; 0 if none reports. Only
# outer-training stations are used, never the row's own station, so the
# held-out station's values are never an input. The inner loop reuses the
# outer-fold feature: an inner validation station's own feature is exact, but
# the other inner-training rows may use its values as inputs, so the choice of
# "+ N" can be slightly optimistic; the outer test score is not affected. All
# rows are kept (no complete-case filter), so the default run is the baseline.
# Fixed in advance: K = 3, no time lag, z-scores.
NEIGHBOUR_MODE = os.environ.get("BENCHMARK_NEIGHBOUR", "")
NEIGHBOUR_NESTED = NEIGHBOUR_MODE == "nested"
NEIGHBOUR = NEIGHBOUR_MODE in ("on", "nested")
if NEIGHBOUR_NESTED:
    from ph_donor_experiment import donor_feature, inner_donor_features, past_standardized_readings

# Longer history (opt-in): BENCHMARK_HISTORY=data/benchmark_data_history loads
# the tables of build_history.py, which keep every current row (orig = 1, same
# index) and add the node-hours of water years 2021 on outside them (orig = 0).
# The added rows are used for training only: every model and its inner loop
# train on all rows of the training stations, and the held-out station is
# scored on its current rows only, so the predictions pair row by row with the
# default run. Stations with added rows but no current rows train in every fold
# and are never tested.
HISTORY_DIR = os.environ.get("BENCHMARK_HISTORY", "")

# Time effect (opt-in): BENCHMARK_YEAR_EFFECT adds indicator columns of the
# period of each row to EVERY feature candidate of every model (not offered as
# an option, so the inner loop cannot drop it):
#   wy     water year (October-September), WY2021-WY2026; rows after September
#          2026 count as WY2026 (a few hundred hours); WY2021 is the reference
#   month  calendar month of each year (e.g. 2025-07); the first month is the
#          reference
# The indicator coefficients are estimated from the training stations, which
# are observed in the same periods as the held-out station, so the held-out
# station's values never enter. Motivation (fixed before this run): with
# BENCHMARK_HISTORY every model learned the 2021-26 level of water temperature
# while the test rows are mostly 2025-26 (WY2026 about 1.2 C warmer than usual),
# so it predicted about 1 C too cold. A period seen only at the held-out station
# would get the reference level; with a station split every period has several
# training stations. Not combined with a held-out time period.
YEAR_EFFECT = os.environ.get("BENCHMARK_YEAR_EFFECT", "")

# Upstream rainfall (opt-in): BENCHMARK_RAIN=uncompressed or compressed adds
# rain_1h, rain_6h, rain_24h, rain_72h, rain_168h (log(1 + mm) over the last 1,
# 6, 24, 72 and 168 hours, all ending before the measurement hour) from
# build_rain_features.py: hourly MRMS rainfall averaged over the river upstream
# of each station, sampled at every node of the uncompressed graph or at the
# compressed graph's nodes only. Every feature candidate is offered with and
# without them ("... + R") and the inner loop chooses, as for discharge. Rainfall
# is weather data, not water quality, so the held-out station's values never
# enter; all rows are kept, so the default run is the paired baseline.
RAIN = os.environ.get("BENCHMARK_RAIN", "")
RAIN_COLS = ["rain_1h", "rain_6h", "rain_24h", "rain_72h", "rain_168h"]
if RAIN not in ("", "uncompressed", "compressed"):
    raise ValueError("BENCHMARK_RAIN must be '', 'uncompressed' or 'compressed'")

# Daymet precipitation (opt-in): BENCHMARK_DAYMET=baseline keeps only the rows
# with Daymet features (local dates 2025-01-31 .. 2025-12-31, from
# build_daymet_features.py) and adds nothing; BENCHMARK_DAYMET=on also offers
# dm_1d, dm_3d, dm_7d, dm_30d, dm_api (log(1 + mm) over the 1, 3, 7, 30 days
# before the local date, and the antecedent precipitation index; Daymet at the
# station itself, not upstream) with every candidate ("... + D"). Both keep the
# same rows, so baseline, on, and baseline with BENCHMARK_RAIN are paired.
DAYMET = os.environ.get("BENCHMARK_DAYMET", "")
DAYMET_COLS = ["dm_1d", "dm_3d", "dm_7d", "dm_30d", "dm_api"]
if DAYMET not in ("", "baseline", "on"):
    raise ValueError("BENCHMARK_DAYMET must be '', 'baseline' or 'on'")

# DO saturation (opt-in, DO target only): BENCHMARK_DOSAT=baseline keeps only the
# DO rows with both features of build_dosat_features.py and adds nothing;
# BENCHMARK_DOSAT=on also offers every DO candidate with + do_sat (Benson & Krause
# fresh-water saturation at the measured water temperature and the station's
# barometric pressure) and with + do_sat, wt_diel (water temperature minus its
# centred 24-hour mean). Both use only the station's own water-temperature sensor
# and its elevation, and both arms keep the same rows, so they are paired.
DOSAT = os.environ.get("BENCHMARK_DOSAT", "")
DOSAT_COLS = ["do_sat", "wt_diel"]
if DOSAT not in ("", "baseline", "on"):
    raise ValueError("BENCHMARK_DOSAT must be '', 'baseline' or 'on'")

# Dam tailwater (opt-in): BENCHMARK_TAILWATER=on also offers every candidate with
# tw_tail = exp(-d / 100 km), d the river distance below the nearest major dam
# upstream (build_tailwater_features.py: the MAJOR_DAMS below plus Bartlett, with
# the dams that lie off the graph attached by tracing MERIT flow directions), and
# tw_tail times the first two annual harmonics ("... + TW"), so the annual cycle
# can be damped and shifted just below dams. Static per station, so all rows are
# kept; BENCHMARK_TAILWATER=baseline (the columns, no new candidates) is the
# paired baseline.
TAILWATER = os.environ.get("BENCHMARK_TAILWATER", "")
TAILWATER_HARMONICS = ["doy_sin_1", "doy_cos_1", "doy_sin_2", "doy_cos_2"]
TAILWATER_COLS = ["tw_tail", *[f"tw_tail_{c}" for c in TAILWATER_HARMONICS]]
if TAILWATER not in ("", "baseline", "on"):
    raise ValueError("BENCHMARK_TAILWATER must be '', 'baseline' or 'on'")

# Turbidity runoff signal (opt-in): BENCHMARK_RUNOFF=baseline keeps only the
# turbidity rows with runoff features (build_runoff_features.py) and adds
# nothing; BENCHMARK_RUNOFF=on also offers every turbidity candidate with
# [sc_anom, sc_d6] ("... + R") and [sc_anom, sc_d6, sc_mean_log] ("... + RM"):
# the drop of the station's own conductance below its trailing 7-day median,
# its 6-hour change and the station's mean log conductance. Storm runoff
# dilutes conductance while turbidity rises. Turbidity only; both arms keep the
# same rows, so they are paired. Not combined with BENCHMARK_RAIN (whose
# candidates also end in " + R").
RUNOFF = os.environ.get("BENCHMARK_RUNOFF", "")
RUNOFF_COLS = ["sc_anom", "sc_d6", "sc_mean_log"]
from turbidity_events import EVENT_MODES, peak_threshold, runoff_drops
if RUNOFF not in ("", "baseline", "on", *EVENT_MODES):
    raise ValueError(f"Unknown BENCHMARK_RUNOFF mode: {RUNOFF}")
if RUNOFF in EVENT_MODES and not os.environ.get("BENCHMARK_RESULTS_DIR"):
    raise ValueError("Turbidity event arms require a dedicated BENCHMARK_RESULTS_DIR")
if RUNOFF and RAIN:
    raise ValueError("BENCHMARK_RUNOFF and BENCHMARK_RAIN cannot be combined")

# Diel water temperature for pH (opt-in): BENCHMARK_PHDIEL=baseline keeps only the
# pH rows with wt_diel (build_phdiel_features.py: the station's hourly water
# temperature minus its centred 24-hour mean) and adds nothing; =on also offers
# every pH candidate with wt_diel ("... + WD"). pH only; other targets unchanged.
PHDIEL = os.environ.get("BENCHMARK_PHDIEL", "")
PHDIEL_COLS = ["wt_diel"]
DOSAT_TRAILING = os.environ.get("BENCHMARK_DOSAT_TRAILING", "")
PHDIEL_TRAILING = os.environ.get("BENCHMARK_PHDIEL_TRAILING", "")
if DOSAT_TRAILING not in ("", "baseline", "predictors", "departure"):
    raise ValueError("BENCHMARK_DOSAT_TRAILING must be baseline, predictors or departure")
if PHDIEL_TRAILING not in ("", "baseline", "on"):
    raise ValueError("BENCHMARK_PHDIEL_TRAILING must be baseline or on")
if (DOSAT and DOSAT_TRAILING) or (PHDIEL and PHDIEL_TRAILING):
    raise ValueError("Select one temperature window per target")
if PHDIEL not in ("", "baseline", "on"):
    raise ValueError("BENCHMARK_PHDIEL must be '', 'baseline' or 'on'")

# Air temperature (opt-in): BENCHMARK_AIRTEMP=baseline keeps only the node-hours
# with air-temperature features (all of them: ERA5-Land covers every benchmark
# row; build_airtemp_features.py) and adds nothing; BENCHMARK_AIRTEMP=on also
# offers at_1h, at_24h, at_72h, at_168h (2 m air temperature at the hour and its
# trailing 24 h, 72 h and 7-day means, degrees C) with every candidate
# ("... + A"). Air temperature is weather data available anywhere, so the
# held-out station's water quality never enters. Both arms keep the same rows
# and row indices, so they are paired with each other and with the default run.
# The default results folder is not specific to this option, so a run with
# BENCHMARK_AIRTEMP must name its own BENCHMARK_RESULTS_DIR.
AIRTEMP = os.environ.get("BENCHMARK_AIRTEMP", "")
AIRTEMP_COLS = ["at_1h", "at_24h", "at_72h", "at_168h"]
if AIRTEMP not in ("", "baseline", "on"):
    raise ValueError("BENCHMARK_AIRTEMP must be '', 'baseline' or 'on'")
if AIRTEMP and not os.environ.get("BENCHMARK_RESULTS_DIR"):
    raise ValueError("BENCHMARK_AIRTEMP needs BENCHMARK_RESULTS_DIR (see run_airtemp_parallel.sh)")

if YEAR_EFFECT not in ("", "wy", "month"):
    raise ValueError("BENCHMARK_YEAR_EFFECT must be '', 'wy' or 'month'")
NEIGHBOUR_K = 3
NEIGHBOUR_COL = "nbr_anom"
if DISCHARGE_MODE not in ("", "baseline", "on", "required"):
    raise ValueError("BENCHMARK_DISCHARGE must be '', 'baseline', 'on' or 'required'")
if DISCHARGE_CHANGE not in ("", "baseline", "on"):
    raise ValueError("BENCHMARK_DISCHARGE_CHANGE must be '', 'baseline' or 'on'")
if DISCHARGE_CHANGE and DISCHARGE_MODE not in ("baseline", "required"):
    raise ValueError("Discharge-change comparisons require baseline or required discharge mode")
if DISCHARGE_CHANGE == "on" and DISCHARGE_MODE != "required":
    raise ValueError("The 24-hour discharge change requires current discharge in every candidate")

# Held-out time period (opt-in): BENCHMARK_TIME_SPLIT=YYYY-MM-DD keeps the
# leave-one-station-out folds but also splits in time: every model (and its
# inner loop) is trained on the other stations' rows BEFORE the cutoff, and is
# tested on the held-out station's rows ON OR AFTER it. A station needs at least
# TIME_SPLIT_MIN_HOURS rows on a side to train or to be tested. The cutoff
# 2026-01-01 was fixed from station coverage alone, before any results: most
# records start in October 2025, so a water-year split would leave 6-9 training
# stations. The test is the 2026 spring-summer season at stations never seen.
TIME_SPLIT = os.environ.get("BENCHMARK_TIME_SPLIT", "")
TIME_SPLIT_MIN_HOURS = int(os.environ.get("BENCHMARK_TIME_SPLIT_MIN_HOURS", "720"))
TIME_CUTOFF = pd.Timestamp(TIME_SPLIT, tz="UTC") if TIME_SPLIT else None
if DISCHARGE_REFERENCE not in ("", "pre_cutoff"):
    raise ValueError("BENCHMARK_DISCHARGE_REFERENCE must be '' or 'pre_cutoff'")
if DISCHARGE_REFERENCE and (not DISCHARGE_MODE or TIME_CUTOFF is None):
    raise ValueError("A pre-cutoff discharge reference requires discharge and a time cutoff")

# Outer split (opt-in), BENCHMARK_SPLIT:
#   loo (default)     leave one station out: each station is predicted by a
#                     model trained on all the others (the main benchmark)
#   station_repeated  BENCHMARK_SPLIT_REPEATS random draws (default 20) of 20%
#                     of the stations as test stations, trained on the other 80%
#   station_single    the first of those draws only
#   time_within       every station: first 80% of its record (by time) trains,
#                     last 20% tests; the test stations are seen in training
#   random_rows       a random 20% of all rows tests (leaky: neighbouring hours
#                     of the same station fall on both sides; an upper bound)
#   subbasin          leave one subbasin out: all stations of one of five
#                     subbasins (SUBBASINS below) are tested together
# In every scheme the models' settings and feature sets are still chosen by the
# inner leave-one-station-out loop on the training rows only.
SPLIT = os.environ.get("BENCHMARK_SPLIT", "loo")
SPLIT_REPEATS = int(os.environ.get("BENCHMARK_SPLIT_REPEATS", "20"))
SPLIT_TEST_FRACTION = 0.2
if SPLIT not in ("loo", "station_repeated", "station_single", "time_within", "random_rows", "subbasin"):
    raise ValueError(f"Unknown BENCHMARK_SPLIT: {SPLIT}")
if SPLIT != "loo" and TIME_SPLIT:
    raise ValueError("BENCHMARK_SPLIT and BENCHMARK_TIME_SPLIT cannot be combined")
if NEIGHBOUR and (TIME_SPLIT or SPLIT in ("time_within", "random_rows")):
    raise ValueError("BENCHMARK_NEIGHBOUR needs a station split (the test station unseen)")
if HISTORY_DIR and (TIME_SPLIT or SPLIT in ("time_within", "random_rows")):
    raise ValueError("BENCHMARK_HISTORY needs a station split")
if YEAR_EFFECT and (TIME_SPLIT or SPLIT in ("time_within", "random_rows")):
    raise ValueError("BENCHMARK_YEAR_EFFECT needs a station split")

if SPLIT != "loo":
    _default_results = f"results/benchmark_results_split_{SPLIT}"
elif TIME_SPLIT:
    _default_results = "results/benchmark_results_time_split"
elif DISCHARGE_MODE:
    _default_results = f"results/benchmark_results_discharge_{DISCHARGE_MODE}"
elif DAYMET:
    _default_results = f"results/benchmark_results_daymet_{DAYMET}" + (f"_rain_{RAIN}" if RAIN else "")
elif RAIN:
    _default_results = f"results/benchmark_results_rain_{RAIN}"
elif NEIGHBOUR:
    _default_results = "results/benchmark_results_neighbour_nested" if NEIGHBOUR_NESTED else "results/benchmark_results_neighbour"
elif HISTORY_DIR:
    _default_results = "results/benchmark_results_history" + (f"_{YEAR_EFFECT}" if YEAR_EFFECT else "")
elif YEAR_EFFECT:
    _default_results = f"results/benchmark_results_{YEAR_EFFECT}"
elif "upstream" in FS_STATIC_OPTIONS:
    _default_results = "results/benchmark_results_upstream"
elif FEATURE_SELECTION == "fixed":
    _default_results = "results/benchmark_results"
else:
    _default_results = "results/benchmark_results_inner_fs"

if DOSAT_TRAILING:
    _default_results += f"_dosat_trailing_{DOSAT_TRAILING}"
if PHDIEL_TRAILING:
    _default_results += f"_phdiel_trailing_{PHDIEL_TRAILING}"
if DISCHARGE_CHANGE:
    _default_results += f"_change24h_{DISCHARGE_CHANGE}"
if DISCHARGE_REFERENCE:
    _default_results += f"_discharge_{DISCHARGE_MODE}_{DISCHARGE_REFERENCE}"
if BASIN != "whole":
    _default_results += "_" + BASIN
if GRAPH_PENALTY_TEST:
    _default_results += f"_{GRAPH_PENALTY_TEST}"

RESULTS_DIR = Path(
    os.environ.get(
        "BENCHMARK_RESULTS_DIR",
        _default_results
    )
)

MASTER_GRAPH_FILE = Path("graphs/colorado/master_compressed_river_graph.pkl")

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# Optional run subsets for quick checks, e.g.
#   BENCHMARK_TARGETS="pH" BENCHMARK_MODELS="Graph-Laplacian,OLS" \
#   BENCHMARK_RESULTS_DIR=/tmp/bench python water_quality_model_benchmark.py
# Leave them unset for the full benchmark.
RUN_TARGETS = [t for t in os.environ.get("BENCHMARK_TARGETS", "").split(",") if t]
RUN_MODELS = [m for m in os.environ.get("BENCHMARK_MODELS", "").split(",") if m]

print("Benchmark data:", BENCHMARK_DIR.resolve())
print("Results:", RESULTS_DIR.resolve())
print(
    "Feature selection:", FEATURE_SELECTION,
    "| search:", FS_SEARCH,
    "| K:", FS_K_VALUES,
    "| static:", FS_STATIC_OPTIONS,
    "| inner stride:", INNER_STRIDE
)


# Check Files
required_files = [
    "all_static_df.pkl",
    "fourier_interaction_df.pkl",
    "static_node_df.pkl"
]

missing_files = []

for filename in required_files:
    path = BENCHMARK_DIR / filename

    if path.exists():
        print(filename, "FOUND")
    else:
        print(filename, "MISSING")
        missing_files.append(filename)

if missing_files:
    raise FileNotFoundError(
        "Missing files: " + ", ".join(missing_files)
    )


# Load Data
all_static_df = pd.read_pickle(
    (Path(HISTORY_DIR) if HISTORY_DIR else BENCHMARK_DIR) / "all_static_df.pkl"
)

fourier_interaction_df = pd.read_pickle(
    (Path(HISTORY_DIR) if HISTORY_DIR else BENCHMARK_DIR) / "fourier_interaction_df.pkl"
)

static_node_df = pd.read_pickle(
    BENCHMARK_DIR / "static_node_df.pkl"
)

print("all_static_df:", all_static_df.shape)
print("fourier_interaction_df:", fourier_interaction_df.shape)
print("static_node_df:", static_node_df.shape)


# Graph Settings
GRAPH_LAMBDA_GRID = None
GRAPH_BETA_GRID = None

settings_path = BENCHMARK_DIR / "graph_settings.json"

if settings_path.exists():
    with open(settings_path, "r") as f:
        graph_settings = json.load(f)

    GRAPH_LAMBDA_GRID = graph_settings.get("GRAPH_LAMBDA_GRID")
    GRAPH_BETA_GRID = graph_settings.get("GRAPH_BETA_GRID")

    print("Graph settings loaded.")
else:
    print("No graph settings file found.")


# Graph-Laplacian Model
#
# Fitted inside benchmark_target_nested_loo, on exactly the same rows,
# predictors and outer/inner folds as every other model.
#
#   y_it = b0 + z_it' b + g_i
#   minimise  sum_i (1/n_i) sum_t (y_it - b0 - z_it' b - g_i)^2
#             + lambda_beta * |b|^2 + lambda * g' L_eff g,   sum_i g_i = 0
#
# L_eff is one of the five scaled Kron-reduced Laplacians saved by
# largest_uncompressed_laplacian.ipynb (effective_laplacians_clean.pkl), or the
# unweighted compressed-graph Laplacian built below.
# The weighting scheme, lambda and lambda_beta are tuned by the inner LOO.
# Kron reduction is exact: refitting with the full 67,401-node Laplacian
# gives the same R2 to 1e-10 (reports/kron_vs_full_laplacian_report.tex).
GRAPH_MODEL_NAME = "Graph-Laplacian"

if GRAPH_LAMBDA_GRID is None or GRAPH_BETA_GRID is None:
    raise FileNotFoundError(
        "graph_settings.json is needed for the Graph-Laplacian model."
    )

with open(BENCHMARK_DIR / "effective_laplacians_clean.pkl", "rb") as f:
    EFFECTIVE_LAPLACIANS = {
        name: np.asarray(L, dtype=float)
        for name, L in pickle.load(f).items()
    }

# Rows/columns of every effective Laplacian follow the sorted WQ node ids
# (boundary_nodes in largest_uncompressed_laplacian.ipynb).
with open(MASTER_GRAPH_FILE, "rb") as f:
    _G_master = pickle.load(f)

GRAPH_NODES = sorted(
    node
    for node, data in _G_master.nodes(data=True)
    if data.get("usgs_station_count", 0) > 0
    or len(data.get("usgs_clusters", [])) > 0
)
GRAPH_NODE_INDEX = {int(node): i for i, node in enumerate(GRAPH_NODES)}

# USGS stations of every WQ node (several stations can share a node)
NODE_STATIONS = {}
for _node, _data in _G_master.nodes(data=True):
    for _cluster in _data.get("usgs_clusters", []):
        for _station in _cluster.get("member_stations", []) or (
            [_cluster["anchor_station"]] if _cluster.get("anchor_station") is not None else []
        ):
            NODE_STATIONS.setdefault(int(_node), []).append(_station)

# Subbasins for BENCHMARK_SPLIT=subbasin, fixed before any run from the USGS
# station numbers, which follow the hydrologic regions (HUC4): 0907-0910
# Colorado headwaters (1401), 0911-0915 Gunnison (1402), 0916-0919 Colorado-
# Dolores (1403), 0920-0933 Green incl. White and San Rafael (1404-1406),
# 0934-0937 San Juan (1408), 0938-0943 Lower Colorado (1407, 1501), 0950-0951
# Verde (1506). Regions with fewer than four stations are merged with the
# region they drain to or from: Gunnison with Colorado-Dolores, Verde with
# Lower Colorado.
SUBBASINS = [  # (name, first and last 4-digit station prefix)
    ("Colorado headwaters", "0907", "0910"),
    ("Gunnison + Colorado-Dolores", "0911", "0919"),
    ("Green", "0920", "0933"),
    ("San Juan", "0934", "0937"),
    ("Lower Colorado + Verde", "0938", "0951"),
]


def _subbasin(station):
    digits = station.split("-")[1]
    if len(digits) > 8:  # 15-digit lat/long id: 393259107194801 is the Roaring Fork
        return "Colorado headwaters"
    for name, lo, hi in SUBBASINS:
        if lo <= digits[:4] <= hi:
            return name
    raise ValueError(f"No subbasin for {station}")


# Neighbours of every WQ node, nearest first by effective resistance on the
# distance-weighted Kron Laplacian (BENCHMARK_NEIGHBOUR)
_Lp = np.linalg.pinv(EFFECTIVE_LAPLACIANS["distance_only"])
_R = np.diag(_Lp)[:, None] + np.diag(_Lp)[None, :] - 2 * _Lp
NEIGHBOUR_ORDER = {
    int(n): [int(GRAPH_NODES[j]) for j in np.argsort(_R[i], kind="stable") if j != i]
    for i, n in enumerate(GRAPH_NODES)
}

NODE_SUBBASIN = {}
for _node, _stations in NODE_STATIONS.items():
    _names = {_subbasin(s) for s in _stations}
    if len(_names) != 1:
        raise ValueError(f"Node {_node} spans subbasins {_names}")
    NODE_SUBBASIN[_node] = _names.pop()

for _name, _L in EFFECTIVE_LAPLACIANS.items():
    if _L.shape != (len(GRAPH_NODES), len(GRAPH_NODES)):
        raise ValueError(f"Laplacian {_name} does not match the {len(GRAPH_NODES)} WQ nodes.")


def compressed_kron_laplacian(edge_weight):
    """Kron reduction of the 67-node compressed graph onto the WQ nodes, with the
    notebook's clean-up (symmetrise, zero row sums) and scaling (mean positive
    diagonal = 1). edge_weight(u, v, data) gives each compressed edge's weight."""
    order = list(_G_master.nodes())
    pos = {n: i for i, n in enumerate(order)}
    L = np.zeros((len(order), len(order)))
    for u, v, data in _G_master.to_undirected(as_view=True).edges(data=True):
        w = edge_weight(u, v, data)
        i, j = pos[u], pos[v]
        L[i, j] -= w
        L[j, i] -= w
        L[i, i] += w
        L[j, j] += w
    b = np.array([pos[n] for n in GRAPH_NODES])
    interior = np.setdiff1d(np.arange(len(order)), b)
    Lk = L[np.ix_(b, b)] - L[np.ix_(b, interior)] @ np.linalg.solve(
        L[np.ix_(interior, interior)], L[np.ix_(interior, b)]
    )
    Lk = (Lk + Lk.T) / 2.0
    np.fill_diagonal(Lk, 0.0)
    np.fill_diagonal(Lk, -Lk.sum(axis=1))
    d = np.diag(Lk)
    return Lk / d[d > 1e-12].mean()


# Check: rebuilding distance_only this way reproduces the saved matrix, so the
# node order and scaling of the new Laplacian below match the saved ones.
_check = compressed_kron_laplacian(lambda u, v, data: 1000.0 / float(data["length_m"]))
if not np.allclose(_check, EFFECTIVE_LAPLACIANS["distance_only"], rtol=1e-8, atol=1e-10):
    raise ValueError("Rebuilt distance_only Laplacian does not match the saved one.")

# unweighted_compressed: every compressed reach has weight 1, whatever its
# length or number of original segments, so the graph distance between two
# stations is the number of reaches between them. Without weights the original
# and compressed graphs are NOT equivalent; unweighted on the original 67k graph
# is almost identical to distance_only (compare_edge_weights.py).
EFFECTIVE_LAPLACIANS["unweighted_compressed"] = compressed_kron_laplacian(lambda u, v, data: 1.0)

# length_pow_a: w = length_km^(-a), a continuous family between the two above
# (a = 0 is unweighted_compressed, a = 1 is distance_only). The inner loop picks a.
for _a in (0.25, 0.5, 0.75):
    EFFECTIVE_LAPLACIANS[f"length_pow_{_a}"] = compressed_kron_laplacian(
        lambda u, v, data, a=_a: (float(data["length_m"]) / 1000.0) ** (-a)
    )

# confluence_compressed: the graph distance between two stations counts the
# confluences (nodes of degree >= 3) between them. Each edge has resistance
# 0.5 per confluence at its ends plus CONFLUENCE_EPS, so a node the path merely
# passes through (another station or gauge) adds only CONFLUENCE_EPS and nearby
# stations with no confluence between them are not fused into one.
CONFLUENCE_EPS = 0.1
_degree = dict(_G_master.to_undirected(as_view=True).degree())
EFFECTIVE_LAPLACIANS["confluence_compressed"] = compressed_kron_laplacian(
    lambda u, v, data: 1.0 / (
        0.5 * (_degree[u] >= 3) + 0.5 * (_degree[v] >= 3) + CONFLUENCE_EPS
    )
)

# The ten weightings of BENCHMARK_GRAPH_EXTENDED=1 (report Table 19). The
# matrices added below are opt-in only, through BENCHMARK_GRAPH_WEIGHTINGS.
EXTENDED_GRAPH_WEIGHTINGS = list(EFFECTIVE_LAPLACIANS)

# Dams (opt-in weightings distance_dams, unweighted_dams)
# A large reservoir breaks the river's continuity (cold, clear bottom releases),
# so smoothing across a dam should be weak. Each dam adds a resistance of
# DAM_RESISTANCE x the median reach resistance to the compressed reach it sits
# on, in series with the reach:  w' = 1 / (1/w + n_dams * R_dam).
# MAJOR_DAMS is a hand-compiled list of the basin's large storage dams
# (reservoir storage of about 0.3 km^3 or more); a dam counts only if it lies
# within DAM_SNAP_KM of a reach's MERIT path, so dams off the network are skipped.
DAM_RESISTANCE = float(os.environ.get("BENCHMARK_DAM_RESISTANCE", "10"))
DAM_SNAP_KM = 2.0
MAJOR_DAMS = {
    "Glen Canyon": (36.9375, -111.4844),
    "Hoover": (36.0161, -114.7377),
    "Davis": (35.1972, -114.5697),
    "Parker": (34.2964, -114.1394),
    "Flaming Gorge": (40.9147, -109.4217),
    "Fontenelle": (42.0275, -110.0675),
    "Blue Mesa": (38.4528, -107.3358),
    "Navajo": (36.8006, -107.6125),
    "McPhee": (37.5761, -108.5747),
    "Granby": (40.1483, -105.8664),
    "Dillon": (39.6247, -106.0647),
    "Theodore Roosevelt": (33.6717, -111.1617),
    "Coolidge": (33.1736, -110.5250),
}

# MERIT node ids are row * 15001 + col on the 3-arcsecond (1/1200 degree) grid;
# the grid origin is recovered from the compressed nodes' row/col/lat/lon.
_MERIT_COLS = 15001
_any = next(iter(_G_master.nodes(data=True)))[1]
_LAT0 = _any["latitude"] + _any["row"] / 1200.0
_LON0 = _any["longitude"] - _any["col"] / 1200.0
for _n, _d in _G_master.nodes(data=True):
    _r, _c = divmod(int(_n), _MERIT_COLS)
    if (_r, _c) != (_d["row"], _d["col"]):
        raise ValueError("MERIT node id does not decode to its row/col")

_path_ll, _path_edge = [], []
for _u, _v, _d in _G_master.edges(data=True):
    for _n in _d["original_path"]:
        _r, _c = divmod(int(_n), _MERIT_COLS)
        _path_ll.append((_LAT0 - _r / 1200.0, _LON0 + _c / 1200.0))
        _path_edge.append(frozenset((_u, _v)))
_path_ll = np.array(_path_ll)

DAMS_ON_EDGE = {}
for _name, (_la, _lo) in MAJOR_DAMS.items():
    _km = np.hypot(
        (_path_ll[:, 0] - _la) * 111.0,
        (_path_ll[:, 1] - _lo) * 111.0 * np.cos(np.radians(_la)),
    )
    _i = int(_km.argmin())
    if _km[_i] <= DAM_SNAP_KM:
        DAMS_ON_EDGE[_path_edge[_i]] = DAMS_ON_EDGE.get(_path_edge[_i], 0) + 1
        print(f"Dam {_name}: on the network ({_km[_i]:.2f} km)")
    else:
        print(f"Dam {_name}: off the network ({_km[_i]:.0f} km), skipped")


def _with_dams(edge_weight):
    edges = list(_G_master.to_undirected(as_view=True).edges(data=True))
    r_dam = DAM_RESISTANCE * np.median([1.0 / edge_weight(u, v, d) for u, v, d in edges])
    return lambda u, v, data: 1.0 / (
        1.0 / edge_weight(u, v, data) + DAMS_ON_EDGE.get(frozenset((u, v)), 0) * r_dam
    )


EFFECTIVE_LAPLACIANS["distance_dams"] = compressed_kron_laplacian(
    _with_dams(lambda u, v, data: 1000.0 / float(data["length_m"]))
)
EFFECTIVE_LAPLACIANS["unweighted_dams"] = compressed_kron_laplacian(
    _with_dams(lambda u, v, data: 1.0)
)

# tailup_<km> (opt-in): flow-directed covariance instead of a Laplacian, the
# exponential tail-up model of Ver Hoef, Peterson & Theobald (2006). For station
# i upstream of station j
#     C_ij = sqrt(A_i / A_j) * exp(-d_ij / range),
# with A the upstream area (the additive weights telescope to this ratio) and
# d_ij the river distance; stations on different branches are uncorrelated a
# priori. g ~ N(0, C / lambda) gives the penalty lambda * g' C^-1 g, so C^-1
# (scaled like the Laplacians) takes the place of L_eff. C^-1 has no constant
# null vector, so the sum-to-zero constraint on g is not applied to it
# (_graph_prepare): a held-out station with no flow-connected neighbour then
# gets g = 0, the intercept.
TAILUP_RANGES_KM = (100, 300, 1000)
_upa = static_node_df.drop_duplicates("node").set_index("node")["upa_km2"]
_C_flow = np.eye(len(GRAPH_NODES))
_D_flow = np.full((len(GRAPH_NODES), len(GRAPH_NODES)), np.inf)
for _i, _n in enumerate(GRAPH_NODES):
    _dist, _cur = 0.0, _n
    while _G_master.out_degree(_cur) > 0:
        (_nxt,) = _G_master.successors(_cur)
        _dist += float(_G_master.edges[_cur, _nxt]["length_m"]) / 1000.0
        _cur = _nxt
        if _cur in GRAPH_NODE_INDEX:
            _j = GRAPH_NODE_INDEX[_cur]
            _D_flow[_i, _j] = _D_flow[_j, _i] = _dist
            _ratio = min(float(_upa[_n]) / float(_upa[_cur]), 1.0)
            _C_flow[_i, _j] = _C_flow[_j, _i] = np.sqrt(_ratio)
for _range in TAILUP_RANGES_KM:
    _C = np.where(np.isfinite(_D_flow), _C_flow * np.exp(-np.nan_to_num(_D_flow, posinf=0.0) / _range), 0.0)
    np.fill_diagonal(_C, 1.0)
    if np.linalg.eigvalsh(_C).min() <= 0:
        raise ValueError(f"tail-up covariance with range {_range} km is not positive definite")
    _Q = np.linalg.inv(_C)
    _Q = (_Q + _Q.T) / 2.0
    EFFECTIVE_LAPLACIANS[f"tailup_{_range}"] = _Q / np.diag(_Q).mean()

# Graph model settings
#
# Default: the main graph model of the report (Tables 13 and 14): six
# weightings, lambda grid 1e-4 ... 100, raw targets only.
#
# BENCHMARK_GRAPH_EXTENDED=1 turns on the variants tested in the report's
# "Further graph-model variants" section: all ten weightings (adds
# length_pow_{0.25,0.5,0.75} and confluence_compressed), the wide lambda grid
# 1e-6 ... 3000, and raw vs log(1 + y) for turbidity and specific conductance.
# They did not improve the model.
#
# BENCHMARK_GRAPH_WEIGHTINGS, BENCHMARK_GRAPH_LAMBDA_GRID and
# BENCHMARK_GRAPH_LOG_TARGETS override each part individually.
GRAPH_EXTENDED = os.environ.get("BENCHMARK_GRAPH_EXTENDED", "0") == "1"

DEFAULT_GRAPH_WEIGHTINGS = [
    "distance_only", "area", "width", "slope", "area_width", "unweighted_compressed"
]
_weightings = [w for w in os.environ.get("BENCHMARK_GRAPH_WEIGHTINGS", "").split(",") if w]
if not _weightings:
    _weightings = EXTENDED_GRAPH_WEIGHTINGS if GRAPH_EXTENDED else DEFAULT_GRAPH_WEIGHTINGS
_unknown = [w for w in _weightings if w not in EFFECTIVE_LAPLACIANS]
if _unknown:
    raise ValueError(f"Unknown BENCHMARK_GRAPH_WEIGHTINGS: {_unknown}")
EFFECTIVE_LAPLACIANS = {w: EFFECTIVE_LAPLACIANS[w] for w in _weightings}

if GRAPH_PENALTY_TEST.startswith("mixing-"):
    from graph_penalty_experiments import confluence_penalties

    with open(MASTER_GRAPH_FILE.with_name("master_compressed_river_graph_merit.pkl"), "rb") as f:
        areas = pickle.load(f)
    pairwise, relaxed = confluence_penalties(_G_master, areas, GRAPH_NODES)
    EFFECTIVE_LAPLACIANS = {
        GRAPH_PENALTY_TEST: pairwise if GRAPH_PENALTY_TEST == "mixing-pairwise" else relaxed
    }

HUBER_GEOMETRY = None
if GRAPH_PENALTY_TEST.startswith("huber-"):
    from graph_penalty_experiments import huber_reach_geometry, prepare_huber_moments, solve_huber

    if list(EFFECTIVE_LAPLACIANS) != ["unweighted_compressed"]:
        raise ValueError("Huber tests require BENCHMARK_GRAPH_WEIGHTINGS=unweighted_compressed")
    HUBER_GEOMETRY = huber_reach_geometry(_G_master, GRAPH_NODES)
    HUBER_THRESHOLD = float(GRAPH_PENALTY_TEST.removeprefix("huber-"))

if BASIN != "whole":
    # Use the report's partition (Lees Ferry is in the excluded group).
    # Eliminate excluded offsets by a Schur complement. This preserves the
    # graph penalty and its scale on the retained nodes without fitting any
    # lower-basin station offsets or using their observations.
    excluded_groups = {"Lower Colorado + Verde"}
    if BASIN == "upper_minus_san_juan":
        excluded_groups.add("San Juan")
    keep = np.array([NODE_SUBBASIN[n] not in excluded_groups for n in GRAPH_NODES])
    retained = np.flatnonzero(keep)
    excluded = np.flatnonzero(~keep)
    for name, penalty in EFFECTIVE_LAPLACIANS.items():
        cross = penalty[np.ix_(retained, excluded)]
        reduced = penalty[np.ix_(retained, retained)] - cross @ np.linalg.solve(
            penalty[np.ix_(excluded, excluded)], cross.T
        )
        EFFECTIVE_LAPLACIANS[name] = (reduced + reduced.T) / 2
    GRAPH_NODES = [GRAPH_NODES[i] for i in retained]
    GRAPH_NODE_INDEX = {int(node): i for i, node in enumerate(GRAPH_NODES)}

if GRAPH_PENALTY_TEST == "geology":
    # Attributes exist at monitored nodes, so adjust effective links after basin reduction.
    attributes = pd.read_csv(BENCHMARK_DIR / "upstream_attributes.csv").set_index("node")
    rock = attributes.loc[GRAPH_NODES, ["ws_sulfur", "ws_cao"]].to_numpy()
    if not np.isfinite(rock).all() or (rock.std(axis=0) == 0).any():
        raise ValueError("Incomplete or constant watershed geology attributes")
    differences = (rock[:, None, :] - rock[None, :, :]) / rock.std(axis=0)
    similarity = 0.5 + 0.5 * np.exp(-0.5 * np.mean(differences ** 2, axis=2))
    for scheme, original in list(EFFECTIVE_LAPLACIANS.items()):
        weights = -original.copy()
        np.fill_diagonal(weights, 0)
        if weights.min() < -1e-10:
            raise ValueError(f"{scheme} is not a pairwise Laplacian")
        weights = np.maximum(weights, 0) * similarity
        adjusted = np.diag(weights.sum(axis=1)) - weights
        EFFECTIVE_LAPLACIANS[scheme + "_geology"] = adjusted * (original.trace() / adjusted.trace())

if GRAPH_PENALTY_TEST.startswith("anchor-"):
    anchor = float(GRAPH_PENALTY_TEST.removeprefix("anchor-"))
    EFFECTIVE_LAPLACIANS = {
        name: penalty + anchor * np.eye(len(GRAPH_NODES))
        for name, penalty in EFFECTIVE_LAPLACIANS.items()
    }

print(f"Basin: {BASIN} | {len(GRAPH_NODES)} eligible monitoring nodes")

# Lambda grid: the saved grid (0.01 ... 100) extended down to 1e-4, or with
# BENCHMARK_GRAPH_EXTENDED=1 widened to 1e-6 ... 3000.
_lambda_env = os.environ.get("BENCHMARK_GRAPH_LAMBDA_GRID", "")
if _lambda_env:
    GRAPH_LAMBDA_GRID = [float(x) for x in _lambda_env.split(",") if x]
elif GRAPH_EXTENDED:
    GRAPH_LAMBDA_GRID = sorted({
        1e-6, 1e-5, 0.0001, 0.001, 0.003,
        *map(float, GRAPH_LAMBDA_GRID),
        300.0, 1000.0, 3000.0
    })
else:
    GRAPH_LAMBDA_GRID = sorted({0.0001, 0.001, 0.003, *map(float, GRAPH_LAMBDA_GRID)})
print("Graph lambda grid:", GRAPH_LAMBDA_GRID)

# Log targets: for these targets the graph model may also be fitted on
# log(1 + y) (turbidity has a few zeros). Predictions are transformed back with
# a node-weighted smearing correction, and raw vs log is chosen by the inner-LOO
# MSE on the original scale. Off by default.
GRAPH_LOG_TARGETS = [
    t for t in os.environ.get(
        "BENCHMARK_GRAPH_LOG_TARGETS",
        "Turbidity,Specific conductance" if GRAPH_EXTENDED else ""
    ).split(",") if t
]

# Averaging: with BENCHMARK_GRAPH_AVERAGE_TOP=k > 1, the graph model takes the
# best (lambda, lambda_beta) within every (feature set, weighting) pair, ranks
# those pairs by inner-LOO MSE, and averages the predictions of the top k with
# equal weights. k = 1 (default) is the single best setting. Applies to raw
# targets; a log-target choice still uses its single best setting.
GRAPH_AVERAGE_TOP = int(os.environ.get("BENCHMARK_GRAPH_AVERAGE_TOP", "1"))
if GRAPH_AVERAGE_TOP < 1:
    raise ValueError("BENCHMARK_GRAPH_AVERAGE_TOP must be >= 1")
print("Graph averaging: top", GRAPH_AVERAGE_TOP)

# Hyperparameter choice (opt-in): BENCHMARK_GRAPH_SELECT=reml chooses the
# weighting and lambda by restricted (REML) likelihood instead of inner-LOO MSE.
# The penalised fit is the posterior mode of
#     node-mean residual r_i = F_i' a + g_i + e_i,   e ~ N(0, s2 I),
#     g ~ N(0, s2 * L_eff^+ / lambda),
# where F holds the intercept and the node-constant (static MERIT) predictors
# and r_i is the node mean minus the time-varying part of the fit. Feature set
# and lambda_beta are still chosen by inner-LOO MSE, with the weighting and
# lambda inside each inner fold set by REML on that fold's training stations.
# The aim is more stable choices: the likelihood uses all training stations at
# once instead of scoring one held-out station at a time.
GRAPH_SELECT = os.environ.get("BENCHMARK_GRAPH_SELECT", "loo")
if GRAPH_SELECT not in ("loo", "reml"):
    raise ValueError("BENCHMARK_GRAPH_SELECT must be 'loo' or 'reml'")

# Network-varying seasonal cycle (opt-in): BENCHMARK_GRAPH_VARYING=annual (or
# "annual,daily") offers every feature set also with station-specific
# coefficients on the first annual (doy_sin_1, doy_cos_1) and/or daily
# harmonic, smoothed over the graph like g:
#     y_it = b0 + z_it' b + g_i + sum_k gamma_ik s_k(t),
#     penalty  lambda * g' L g + lambda_v * sum_k gamma_k' L gamma_k,
# so a station's seasonal amplitude and phase are borrowed from its neighbours.
# lambda_v has its own grid. Such feature sets are named "<set> | vary".
VARYING_SETS = {
    "discharge": ["q_anom"],
    "annual": ["doy_sin_1", "doy_cos_1"],
    "daily": ["hour_sin_1", "hour_cos_1"],
}
GRAPH_VARYING_COLS = [
    c for s in os.environ.get("BENCHMARK_GRAPH_VARYING", "").split(",") if s
    for c in VARYING_SETS[s]
]
GRAPH_VARY_SUFFIX = " | vary"
GRAPH_VARYING_LAMBDA_GRID = [0.01, 0.1, 1.0, 10.0, 100.0]
if GRAPH_VARYING_COLS and GRAPH_SELECT == "reml":
    raise ValueError("BENCHMARK_GRAPH_VARYING is not supported with BENCHMARK_GRAPH_SELECT=reml")
print("Graph hyperparameter choice:", GRAPH_SELECT, "| varying columns:", GRAPH_VARYING_COLS)

# Graph + gradient boosting (opt-in model, BENCHMARK_MODELS="Graph-Laplacian + GB"):
# the graph model as configured above, then HistGradientBoosting fitted to its
# out-of-station residuals (each training station predicted by the graph model
# refitted without it), with the time-varying predictors only (no static MERIT
# columns, which made plain boosting overfit between stations). Prediction =
# graph prediction + boosting correction. The boosting setting is fixed in
# advance (GRAPH_GB_PARAMS), not tuned.
GRAPH_GB_NAME = "Graph-Laplacian + GB"
GRAPH_GB_PARAMS = {
    "learning_rate": 0.05, "max_iter": 200, "max_leaf_nodes": 15, "l2_regularization": 1.0
}
print("Graph log-target candidates:", GRAPH_LOG_TARGETS)

print(
    "Graph-Laplacian:",
    len(EFFECTIVE_LAPLACIANS), "weightings", list(EFFECTIVE_LAPLACIANS), "|",
    len(GRAPH_NODES), "WQ nodes"
)


def graph_node_stats(df, target, features):
    """Per-node moments; every graph fit and MSE below is exact from these."""
    stats = {}
    for node, group in df.groupby("node"):
        X = group[features].to_numpy(dtype=float)
        y = group[target].to_numpy(dtype=float)
        n = len(group)
        stats[int(node)] = {
            "mean_x": X.mean(axis=0),
            "exx": X.T @ X / n,
            "exy": X.T @ y / n,
            "mean_y": y.mean(),
            "mean_y2": np.mean(y ** 2),
        }
    return stats


def _graph_standard_moments(stat, mean_x, std_x):
    mx, exx, exy, my = stat["mean_x"], stat["exx"], stat["exy"], stat["mean_y"]
    zmean = (mx - mean_x) / std_x
    zexx = (
        exx - np.outer(mx, mean_x) - np.outer(mean_x, mx) + np.outer(mean_x, mean_x)
    ) / np.outer(std_x, std_x)
    zexy = (exy - mean_x * my) / std_x
    p = len(mean_x)
    q2 = np.empty((p + 1, p + 1))
    q2[0, 0] = 1.0
    q2[0, 1:] = q2[1:, 0] = zmean
    q2[1:, 1:] = zexx
    return np.concatenate(([1.0], zmean)), q2, np.concatenate(([my], zexy))


def _graph_train_moments(stats, train_nodes):
    # standardise with equal weight per training node
    mean_x = np.mean([stats[n]["mean_x"] for n in train_nodes], axis=0)
    ex2 = np.mean([np.diag(stats[n]["exx"]) for n in train_nodes], axis=0)
    std_x = np.sqrt(np.maximum(ex2 - mean_x ** 2, 1e-12))
    q = len(mean_x) + 1
    A11, rb, qmean, q2s, qys = np.zeros((q, q)), np.zeros(q), {}, {}, {}
    for n in train_nodes:
        qm, q2, qy = _graph_standard_moments(stats[n], mean_x, std_x)
        A11 += q2
        rb += qy
        qmean[n], q2s[n], qys[n] = qm, q2, qy
    return {
        "mean_x": mean_x, "std_x": std_x, "q": q, "A11": A11, "rb": rb,
        "qmean": qmean, "q2": q2s, "qy": qys,
        "mean_y": {n: stats[n]["mean_y"] for n in train_nodes},
    }


def _graph_prepare(tm, L, lam):
    """Eliminate g from the full system with one solve of diag(mask) + lam*L,
    shared across the lambda_beta grid."""
    if GRAPH_PENALTY_TEST == "covariates":
        return {"tm": tm, "covariates": True}
    N, q = L.shape[0], tm["q"]
    Bt, rg, mask = np.zeros((N, q)), np.zeros(N), np.zeros(N)
    for n, qm in tm["qmean"].items():
        j = GRAPH_NODE_INDEX[n]
        Bt[j] += qm
        mask[j] = 1.0
        rg[j] = tm["mean_y"][n]
    c = np.ones(N)                                   # gauge: sum of g = 0
    sol = np.linalg.solve(np.diag(mask) + lam * L, np.column_stack((Bt, rg, c)))
    X, u, v = sol[:, :q], sol[:, q], sol[:, q + 1]
    return {"tm": tm, "X": X, "u": u, "v": v, "BtX": Bt.T @ X, "Btu": Bt.T @ u,
            "Btv": Bt.T @ v, "cX": c @ X, "cu": c @ u, "cv": c @ v,
            "gauge": _is_laplacian(L)}


def _is_laplacian(L):
    """A Laplacian has the constant vector in its null space, so g is only
    defined up to a constant and needs the sum-to-zero gauge. A positive
    definite precision (tail-up) does not."""
    return bool(np.allclose(L.sum(axis=1), 0.0, atol=1e-8))


def _graph_solve(prep, lambda_beta):
    tm, q = prep["tm"], prep["tm"]["q"]
    ridge = np.eye(q)
    ridge[0, 0] = 0.0                                # intercept not penalised
    if prep.get("covariates"):
        beta = np.linalg.solve(tm["A11"] + lambda_beta * ridge, tm["rb"])
        return {"beta": beta, "g": np.zeros(len(GRAPH_NODES)),
                "mean_x": tm["mean_x"], "std_x": tm["std_x"]}
    if not prep["gauge"]:
        beta = np.linalg.solve(
            tm["A11"] + lambda_beta * ridge - prep["BtX"], tm["rb"] - prep["Btu"]
        )
        return {"beta": beta, "g": prep["u"] - prep["X"] @ beta,
                "mean_x": tm["mean_x"], "std_x": tm["std_x"]}
    S = np.empty((q + 1, q + 1))
    S[:q, :q] = tm["A11"] + lambda_beta * ridge - prep["BtX"]
    S[:q, q] = -prep["Btv"]
    S[q, :q] = prep["cX"]
    S[q, q] = prep["cv"]
    z = np.linalg.solve(S, np.concatenate((tm["rb"] - prep["Btu"], [prep["cu"]])))
    beta, mu = z[:q], z[q]
    return {"beta": beta, "g": prep["u"] - prep["X"] @ beta - prep["v"] * mu,
            "mean_x": tm["mean_x"], "std_x": tm["std_x"]}


def _graph_prepare_varying(tm, L, lam, lam_v, vidx):
    """Like _graph_prepare, with station-specific coefficients on the columns
    vidx of [1, z] as well as the intercept: G (N x p) holds g and the gammas,
    column k penalised by lam_k * G_k' L G_k (lam for g, lam_v for the rest),
    each with its own sum-to-zero gauge when L is a Laplacian."""
    N, q = L.shape[0], tm["q"]
    cols = [0, *vidx]
    p = len(cols)
    M = np.kron(np.diag([lam] + [lam_v] * (p - 1)), L)
    B, rg = np.zeros((N * p, q)), np.zeros(N * p)
    for n, q2 in tm["q2"].items():
        idx = GRAPH_NODE_INDEX[n] + N * np.arange(p)
        M[np.ix_(idx, idx)] += q2[np.ix_(cols, cols)]
        B[idx] = q2[cols]
        rg[idx] = tm["qy"][n][cols]
    C = np.kron(np.eye(p), np.ones((N, 1))) if _is_laplacian(L) else np.zeros((N * p, 0))
    sol = np.linalg.solve(M, np.column_stack((B, rg, C)))
    X, u, V = sol[:, :q], sol[:, q], sol[:, q + 1:]
    return {"tm": tm, "X": X, "u": u, "V": V, "cols": cols, "N": N,
            "BtX": B.T @ X, "Btu": B.T @ u, "BtV": B.T @ V,
            "CX": C.T @ X, "Cu": C.T @ u, "CV": C.T @ V}


def _graph_solve_varying(prep, lambda_beta):
    tm, q = prep["tm"], prep["tm"]["q"]
    k = prep["V"].shape[1]
    ridge = np.eye(q)
    ridge[0, 0] = 0.0
    S = np.empty((q + k, q + k))
    S[:q, :q] = tm["A11"] + lambda_beta * ridge - prep["BtX"]
    S[:q, q:] = -prep["BtV"]
    S[q:, :q] = prep["CX"]
    S[q:, q:] = prep["CV"]
    z = np.linalg.solve(S, np.concatenate((tm["rb"] - prep["Btu"], prep["Cu"])))
    beta, mu = z[:q], z[q:]
    G = (prep["u"] - prep["X"] @ beta - prep["V"] @ mu).reshape(len(prep["cols"]), prep["N"]).T
    return {"beta": beta, "g": G[:, 0], "G": G, "cols": prep["cols"],
            "mean_x": tm["mean_x"], "std_x": tm["std_x"]}


def _graph_coef(model, node):
    coef = model["beta"].copy()
    j = GRAPH_NODE_INDEX[int(node)]
    if "G" in model:
        coef[model["cols"]] += model["G"][j]
    else:
        coef[0] += model["g"][j]
    return coef


# Covariance of g up to scale, for the REML criterion: L_eff^+ (the inverse for
# the positive definite tail-up precisions).
GRAPH_COVARIANCE = {name: np.linalg.pinv(L) for name, L in EFFECTIVE_LAPLACIANS.items()}


def _graph_reml(model, tm, nodes, cov, lam, fixed_idx):
    """Restricted log-likelihood (s2 profiled out) of the training stations'
    node-mean residuals r_i = mean y_i - (time-varying part of the fit) under
    r = F a + g + e, Var = s2 (I + cov / lam), F = [1, static columns]."""
    beta = model["beta"]
    tv = np.setdiff1d(np.arange(len(beta)), fixed_idx)
    Qm = np.array([tm["qmean"][n] for n in nodes])
    r = np.array([tm["mean_y"][n] for n in nodes]) - Qm[:, tv] @ beta[tv]
    F = Qm[:, fixed_idx]
    idx = [GRAPH_NODE_INDEX[n] for n in nodes]
    V = np.eye(len(nodes)) + cov[np.ix_(idx, idx)] / lam
    Vi = np.linalg.inv(V)
    FtViF = F.T @ Vi @ F
    P = Vi - Vi @ F @ np.linalg.solve(FtViF, F.T @ Vi)
    m, k = len(nodes), F.shape[1]
    return -0.5 * (
        np.linalg.slogdet(V)[1] + np.linalg.slogdet(FtViF)[1] + (m - k) * np.log(r @ P @ r)
    )


def _graph_fixed_idx(features):
    """Indices in [1, z] of the intercept and the node-constant predictors."""
    return np.array([0, *[1 + i for i, f in enumerate(features) if f in ALL_STATIC]])


def _graph_node_mse(stat, model, node):
    _, q2, qy = _graph_standard_moments(stat, model["mean_x"], model["std_x"])
    coef = _graph_coef(model, node)
    return max(float(stat["mean_y2"] - 2.0 * coef @ qy + coef @ q2 @ coef), 0.0)


def _graph_settings(tm, vidx=(), schemes=None):
    """Yield ((scheme, lambda, lambda_beta[, lambda_v]), fitted model) over the grid."""
    if HUBER_GEOMETRY is not None:
        moments = prepare_huber_moments(tm, HUBER_GEOMETRY, GRAPH_NODES)
        for lam in GRAPH_LAMBDA_GRID:
            for lb in GRAPH_BETA_GRID:
                yield (("unweighted_compressed", float(lam), float(lb)),
                       solve_huber(tm, moments, lam, lb, HUBER_THRESHOLD))
        return
    if schemes is None:
        schemes = EFFECTIVE_LAPLACIANS
    for scheme in schemes:
        L = EFFECTIVE_LAPLACIANS[scheme]
        for lam in GRAPH_LAMBDA_GRID:
            if vidx:
                for lam_v in GRAPH_VARYING_LAMBDA_GRID:
                    prep = _graph_prepare_varying(tm, L, float(lam), float(lam_v), vidx)
                    for lb in GRAPH_BETA_GRID:
                        yield ((scheme, float(lam), float(lb), float(lam_v)),
                               _graph_solve_varying(prep, float(lb)))
            else:
                prep = _graph_prepare(tm, L, float(lam))
                for lb in GRAPH_BETA_GRID:
                    yield (scheme, float(lam), float(lb)), _graph_solve(prep, float(lb))


def _graph_inner_scores(stats, vidx=(), fold_stats=None):
    """Mean per-node inner-LOO MSE for every (scheme, lambda, lambda_beta[, lambda_v])."""
    train_nodes = sorted(stats)
    totals = defaultdict(float)
    def score_fold(val_node, schemes=None):
        current = stats if fold_stats is None else fold_stats[val_node]
        tm = _graph_train_moments(current, [n for n in train_nodes if n != val_node])
        return {key: _graph_node_mse(current[val_node], model, val_node)
                for key, model in _graph_settings(tm, vidx, schemes)}

    jobs = int(os.environ.get("BENCHMARK_GRAPH_INNER_JOBS", "1"))
    if jobs > 1:
        from joblib import Parallel, delayed
        # Different graph weightings share no fits. Split large runs further while
        # retaining the original fold and scheme order for sums and tied scores.
        groups = [None]
        if jobs > len(train_nodes) and HUBER_GEOMETRY is None:
            groups = [(scheme,) for scheme in EFFECTIVE_LAPLACIANS]
        folds = Parallel(n_jobs=min(jobs, len(train_nodes) * len(groups)), backend="loky")(
            delayed(score_fold)(node, group) for node in train_nodes for group in groups
        )
    else:
        folds = map(score_fold, train_nodes)
    for fold in folds:
        for key, mse in fold.items():
            totals[key] += mse
    return {k: t / len(train_nodes) for k, t in totals.items()}


def _graph_reml_choices(tm, nodes, fixed_idx):
    """For every lambda_beta, the (scheme, lambda) with the largest REML
    criterion on these training stations, and its fitted model."""
    best = {}
    for scheme, L in EFFECTIVE_LAPLACIANS.items():
        for lam in GRAPH_LAMBDA_GRID:
            prep = _graph_prepare(tm, L, float(lam))
            for lb in GRAPH_BETA_GRID:
                model = _graph_solve(prep, float(lb))
                ll = _graph_reml(model, tm, nodes, GRAPH_COVARIANCE[scheme], float(lam), fixed_idx)
                if float(lb) not in best or ll > best[float(lb)][0]:
                    best[float(lb)] = (ll, (scheme, float(lam), float(lb)), model)
    return best


def _graph_inner_scores_reml(stats, fixed_idx):
    """Mean per-node inner-LOO MSE for every lambda_beta, with the weighting
    and lambda chosen by REML on each inner fold's training stations."""
    train_nodes = sorted(stats)
    totals = defaultdict(float)
    for val_node in train_nodes:
        nodes = [n for n in train_nodes if n != val_node]
        tm = _graph_train_moments(stats, nodes)
        for lb, (_, _, model) in _graph_reml_choices(tm, nodes, fixed_idx).items():
            totals[lb] += _graph_node_mse(stats[val_node], model, val_node)
    return {k: t / len(train_nodes) for k, t in totals.items()}


def _graph_candidates(candidates):
    """The feature sets the graph model searches: every candidate, plus a
    "<set> | vary" copy when BENCHMARK_GRAPH_VARYING is set."""
    out = dict(candidates)
    if GRAPH_VARYING_COLS:
        for name, features in candidates.items():
            if any(c in features for c in GRAPH_VARYING_COLS):
                out[name + GRAPH_VARY_SUFFIX] = features
    return out


def _graph_vidx(name, features):
    if not name.endswith(GRAPH_VARY_SUFFIX):
        return ()
    return tuple(1 + features.index(c) for c in GRAPH_VARYING_COLS if c in features)


def _graph_search_all(train_df, target, candidates):
    """For every (feature set, weighting) pair, its best (lambda, lambda_beta):
    a list of (inner MSE, feature set, (scheme, lambda, lambda_beta), stats)."""
    out, cache = [], {}
    fold_donors = inner_donor_features(train_df, target, NEIGHBOUR_ORDER, NEIGHBOUR_K) if NEIGHBOUR_NESTED else {}
    for name, features in candidates.items():
        if tuple(features) not in cache:
            cache[tuple(features)] = graph_node_stats(train_df, target, features)
        stats = cache[tuple(features)]
        if GRAPH_SELECT == "reml":
            fixed_idx = _graph_fixed_idx(features)
            scores = _graph_inner_scores_reml(stats, fixed_idx)
            lb = min(scores, key=scores.get)
            nodes = sorted(stats)
            key = _graph_reml_choices(_graph_train_moments(stats, nodes), nodes, fixed_idx)[lb][1]
            out.append((scores[lb], name, key, stats))
            continue
        fold_stats = None
        if fold_donors and NEIGHBOUR_COL in features:
            fold_stats = {
                node: graph_node_stats(train_df.assign(**{NEIGHBOUR_COL: readings}), target, features)
                for node, readings in fold_donors.items()
            }
        scores = _graph_inner_scores(stats, _graph_vidx(name, features), fold_stats)
        for scheme in EFFECTIVE_LAPLACIANS:
            key = min((k for k in scores if k[0] == scheme), key=scores.get)
            out.append((scores[key], name, key, stats))
    return out


def _graph_search(train_df, target, candidates):
    """Best (inner MSE, feature set, (scheme, lambda, lambda_beta), stats)."""
    return min(_graph_search_all(train_df, target, candidates), key=lambda r: r[0])


def _graph_fit(stats, nodes, scheme, lam, lb, lam_v=None, vidx=()):
    tm = _graph_train_moments(stats, nodes)
    if HUBER_GEOMETRY is not None:
        moments = prepare_huber_moments(tm, HUBER_GEOMETRY, GRAPH_NODES)
        return solve_huber(tm, moments, lam, lb, HUBER_THRESHOLD)
    if vidx:
        return _graph_solve_varying(
            _graph_prepare_varying(tm, EFFECTIVE_LAPLACIANS[scheme], lam, lam_v, vidx), lb
        )
    return _graph_solve(_graph_prepare(tm, EFFECTIVE_LAPLACIANS[scheme], lam), lb)


def _graph_predict(model, df, features, node):
    Z = (df[features].to_numpy(dtype=float) - model["mean_x"]) / model["std_x"]
    return np.column_stack((np.ones(len(Z)), Z)) @ _graph_coef(model, node)


def _graph_log_predict(by_node, stats, features, key, train_nodes, test_df, test_node, target):
    """Fit on log(1 + y) of train_nodes, predict test_df on the original scale.
    Back-transform with Duan's smearing factor, averaged with equal weight per
    training node: y_hat = exp(f) * mean(exp(residual)) - 1."""
    scheme, lam, lb = key
    model = _graph_fit(stats, train_nodes, scheme, lam, lb)
    smear = np.mean([
        np.mean(np.exp(
            by_node[n][target].to_numpy(dtype=float) - _graph_predict(model, by_node[n], features, n)
        ))
        for n in train_nodes
    ])
    return np.exp(_graph_predict_nodes(model, test_df, features)) * smear - 1.0


def _graph_predict_nodes(model, df, features):
    """Predict rows that may belong to several stations, each with its own g."""
    out = np.empty(len(df))
    for node, pos in df.groupby("node").indices.items():
        out[pos] = _graph_predict(model, df.iloc[pos], features, node)
    return out


def _fold_id(target, outer_test):
    return (target, len(outer_test), outer_test.index[0], outer_test.index[-1])


def fit_predict_graph_laplacian(outer_train, outer_test, target, candidates):
    """Inner-LOO choice of (feature set, weighting, lambda, lambda_beta), and for
    GRAPH_LOG_TARGETS also raw vs log(1 + y), then refit on the outer training
    nodes and predict the held-out node. Same selection criterion as
    tune_model_inner_loo: the mean of the per-node validation MSE, always on the
    original scale. The search is joint: the graph model is solved exactly from
    per-node moments, so it is cheap. For the log option the settings are tuned
    in log space and then scored on the original scale over the same inner folds."""
    test_node = outer_test["node"].iloc[0]
    candidates = _graph_candidates(candidates)
    ranked = sorted(_graph_search_all(outer_train, target, candidates), key=lambda r: r[0])
    choice = ("none", *ranked[0])

    if target in GRAPH_LOG_TARGETS:
        log_train = outer_train.copy()
        log_train[target] = np.log1p(log_train[target])
        _, name, key, stats = _graph_search(log_train, target, candidates)
        by_node = {int(n): g for n, g in log_train.groupby("node")}
        train_nodes = sorted(stats)
        node_mse = []
        for val in train_nodes:
            pred = _graph_log_predict(
                by_node, stats, candidates[name], key,
                [n for n in train_nodes if n != val], by_node[val], val, target
            )
            y = np.expm1(by_node[val][target].to_numpy(dtype=float))
            node_mse.append(np.mean((y - pred) ** 2))
        log_mse = float(np.mean(node_mse))
        if log_mse < choice[1]:
            choice = ("log1p", log_mse, name, key, stats)

    transform, inner_mse, name, key, stats = choice
    features = candidates[name]
    members = [(name, *key)]
    if transform == "none":
        top = ranked[:GRAPH_AVERAGE_TOP]
        pred = np.mean([
            _graph_predict_nodes(
                _graph_fit(st, sorted(st), *k, vidx=_graph_vidx(n, candidates[n])),
                outer_test, candidates[n]
            )
            for _, n, k, st in top
        ], axis=0)
        members = [(n, *k) for _, n, k, _ in top]
    else:
        pred = _graph_log_predict(
            by_node, stats, features, key, sorted(stats), outer_test, test_node, target
        )
    scheme, lam, lb = key[:3]
    best_params = {"scheme": scheme, "lambda": lam, "lambda_beta": lb, "transform": transform}
    if len(key) > 3:
        best_params["lambda_vary"] = key[3]
    if GRAPH_AVERAGE_TOP > 1:
        best_params["members"] = members
    _GRAPH_LAST.clear()
    _GRAPH_LAST.update({
        "id": _fold_id(target, outer_test), "name": name, "key": key, "stats": stats,
        "features": features, "transform": transform, "pred": pred,
        "best_params": best_params, "inner_mse": inner_mse,
    })
    return name, best_params, inner_mse, pred


_GRAPH_LAST = {}


def fit_predict_graph_gb(outer_train, outer_test, target, candidates):
    """Graph model, then gradient boosting on its out-of-station residuals."""
    if _GRAPH_LAST.get("id") != _fold_id(target, outer_test):
        fit_predict_graph_laplacian(outer_train, outer_test, target, candidates)
    g = dict(_GRAPH_LAST)
    if g["transform"] != "none" or GRAPH_AVERAGE_TOP > 1:
        raise ValueError(f"{GRAPH_GB_NAME} needs raw targets and GRAPH_AVERAGE_TOP=1")
    name, key, stats, features = g["name"], g["key"], g["stats"], g["features"]
    vidx = _graph_vidx(name, features)
    train_nodes = sorted(stats)
    graph_train = np.empty(len(outer_train))
    for n, pos in outer_train.groupby("node").indices.items():
        model = _graph_fit(stats, [m for m in train_nodes if m != int(n)], *key, vidx=vidx)
        graph_train[pos] = _graph_predict(model, outer_train.iloc[pos], features, n)
    gb_features = sorted({
        f for fs in candidates.values() for f in fs if f not in ALL_STATIC
    })
    gb = build_benchmark_model("Gradient Boosting", GRAPH_GB_PARAMS)
    gb.fit(
        outer_train[gb_features].to_numpy(),
        outer_train[target].to_numpy() - graph_train,
        model__sample_weight=equal_node_weights(outer_train, node_col="node"),
    )
    pred = g["pred"] + gb.predict(outer_test[gb_features].to_numpy())
    best_params = {**g["best_params"], "gb": GRAPH_GB_PARAMS, "gb_features": len(gb_features)}
    return name, best_params, g["inner_mse"], pred


# --- option: blend ---
# Graph-GB blend (opt-in model, BENCHMARK_MODELS="Graph-Laplacian,Gradient Boosting,
# Graph-GB blend"): a weighted average of the two models,
#     y_hat = w * graph + (1 - w) * gradient boosting,   w in {0, 0.05, ..., 1}.
# In every outer fold both models are tuned exactly as on their own (the graph model
# by its joint inner-LOO search, gradient boosting by select_and_tune_inner_loo).
# w is then chosen by a second inner leave-one-station-out on the outer training
# stations only: each training station j is predicted by both models fitted without
# j (and without the held-out station) with the settings tuned for this fold, and w
# minimises the mean over j of j's MSE (equal station weights, as everywhere). The
# held-out station never influences w. The gradient-boosting inner fits are refits:
# they repeat exactly (deterministic, same rows) the tuning's fits for the chosen
# setting, n_train extra fits per outer fold, about 8% of the tuning's cost. They use
# the tuning's rows (BENCHMARK_INNER_STRIDE, default every row). The graph refits are
# exact and cheap from the per-node moments. Listed after its two components, the
# blend reuses their outer predictions instead of fitting them again.
BLEND_NAME = "Graph-GB blend"
BLEND_WEIGHTS = np.round(np.linspace(0.0, 1.0, 21), 2)
_GB_LAST = {}


def _blend_gb_component(outer_train, outer_test, target, candidates):
    """Gradient boosting for this outer fold: the cached run of the plain model, or
    the same tuning and fit as the benchmark loop does for it."""
    fold = _fold_id(target, outer_test)
    if _GB_LAST.get("id") != fold:
        name, params, inner_mse = select_and_tune_inner_loo(
            outer_train=outer_train, target=target, candidates=candidates,
            model_name="Gradient Boosting", node_col="node"
        )
        features = candidates[name]
        model = build_benchmark_model("Gradient Boosting", params)
        model.fit(
            outer_train[features].to_numpy(), outer_train[target].to_numpy(),
            model__sample_weight=equal_node_weights(outer_train, node_col="node"),
        )
        _GB_LAST.clear()
        _GB_LAST.update({
            "id": fold, "feature_set": name, "best_params": params,
            "inner_mse": inner_mse, "pred": model.predict(outer_test[features].to_numpy()),
        })
    return dict(_GB_LAST)


def fit_predict_blend(outer_train, outer_test, target, candidates):
    """Graph-GB blend for one outer fold (see the comment above)."""
    fold = _fold_id(target, outer_test)
    if _GRAPH_LAST.get("id") != fold:
        fit_predict_graph_laplacian(outer_train, outer_test, target, candidates)
    g = dict(_GRAPH_LAST)
    if GRAPH_AVERAGE_TOP > 1:
        raise ValueError(f"{BLEND_NAME} needs GRAPH_AVERAGE_TOP=1")
    b = _blend_gb_component(outer_train, outer_test, target, candidates)

    name, key, stats, g_features = g["name"], g["key"], g["stats"], g["features"]
    vidx = _graph_vidx(name, g_features)
    train_nodes = sorted(stats)
    if g["transform"] == "log1p":
        log_train = outer_train.assign(**{target: np.log1p(outer_train[target])})
        by_node = {int(n): grp for n, grp in log_train.groupby("node")}
    b_features = candidates[b["feature_set"]]
    tune_df = thin_rows(outer_train, INNER_STRIDE, "node")

    # per training station j: a = mean (y-B)^2, c = mean (y-B)(G-B), d = mean (G-B)^2,
    # so that j's MSE at weight w is a - 2 w c + w^2 d
    abc = []
    for j, val in tune_df.groupby("node"):
        j = int(j)
        others = [n for n in train_nodes if n != j]
        if g["transform"] == "log1p":
            g_pred = _graph_log_predict(by_node, stats, g_features, key, others, val, j, target)
        else:
            model = _graph_fit(stats, others, *key, vidx=vidx)
            g_pred = _graph_predict(model, val, g_features, j)
        inner_train = tune_df[tune_df["node"] != j]
        gb = build_benchmark_model("Gradient Boosting", b["best_params"])
        gb.fit(
            inner_train[b_features].to_numpy(), inner_train[target].to_numpy(),
            model__sample_weight=equal_node_weights(inner_train, node_col="node"),
        )
        b_pred = gb.predict(val[b_features].to_numpy())
        y = val[target].to_numpy(dtype=float)
        abc.append((np.mean((y - b_pred) ** 2), np.mean((y - b_pred) * (g_pred - b_pred)),
                    np.mean((g_pred - b_pred) ** 2)))
    a, c, d = np.mean(abc, axis=0)
    inner = a - 2 * BLEND_WEIGHTS * c + BLEND_WEIGHTS ** 2 * d
    k = int(np.argmin(inner))
    w = float(BLEND_WEIGHTS[k])

    pred = w * g["pred"] + (1.0 - w) * b["pred"]
    best_params = {
        "w_graph": w,
        "graph_features": name, "graph": g["best_params"],
        "gb_features": b["feature_set"], "gb": b["best_params"],
        "inner_mse_graph_only": float(inner[-1]), "inner_mse_gb_only": float(inner[0]),
    }
    return f"graph: {name} | gb: {b['feature_set']}", best_params, float(inner[k]), pred
# --- end option: blend ---


# Fourier Helpers
def fourier_features(K):
    cols = []

    for k in range(1, K + 1):
        cols.extend([
            f"hour_sin_{k}",
            f"hour_cos_{k}",
            f"doy_sin_{k}",
            f"doy_cos_{k}"
        ])

    return cols


def separate_fourier_features(K_day, K_year):
    cols = []

    for k in range(1, K_day + 1):
        cols.extend([
            f"hour_sin_{k}",
            f"hour_cos_{k}"
        ])

    for k in range(1, K_year + 1):
        cols.extend([
            f"doy_sin_{k}",
            f"doy_cos_{k}"
        ])

    return cols


# Temperature Interactions
TEMP_K4_MAIN = separate_fourier_features(
    K_day=4,
    K_year=4
)

base_cols = set(all_static_df.columns)

extra_cols = [
    c
    for c in fourier_interaction_df.columns
    if c not in base_cols
    and c not in [
        "node",
        "Water temperature"
    ]
]

TEMP_K4_INTERACTION = [
    c
    for c in extra_cols
    if (
        (
            "hour" in c.lower()
            and (
                "doy" in c.lower()
                or "year" in c.lower()
            )
        )
        or "interaction" in c.lower()
    )
]

if len(TEMP_K4_INTERACTION) == 0:
    TEMP_K4_INTERACTION = extra_cols

print(
    "Detected temperature interaction terms:",
    len(TEMP_K4_INTERACTION)
)

for c in TEMP_K4_INTERACTION:
    print(c)


# Temperature Data
REDUCED_STATIC = [
    "elevation_m",
    "log_upa",
    "local_slope"
]

temp_benchmark_df = fourier_interaction_df.copy()

ALL_STATIC = [
    "elevation_m",
    "log_upa",
    "log_width",
    "local_slope"
]

missing_static = [
    c
    for c in ALL_STATIC
    if c not in temp_benchmark_df.columns
]

if missing_static:
    temp_benchmark_df = temp_benchmark_df.merge(
        static_node_df[
            ["node", *missing_static]
        ],
        on="node",
        how="left"
    )

print("Temperature dataframe:", temp_benchmark_df.shape)


# Features
TEMP_FEATURES = [
    "Specific conductance",
    *TEMP_K4_MAIN,
    *TEMP_K4_INTERACTION,
    "elevation_m",
    "log_upa",
    "local_slope"
]

DO_FEATURES = [
    "Water temperature",
    "Specific conductance",
    *fourier_features(2),
    "elevation_m",
    "log_upa",
    "local_slope"
]

COND_FEATURES = [
    "Water temperature",
    "local_slope",
    *separate_fourier_features(
        K_day=1,
        K_year=4
    )
]

PH_FEATURES = [
    "Specific conductance",
    *fourier_features(1)
]

TURB_FEATURES = [
    "local_slope",
    *fourier_features(1)
]


# Target Configs
TARGET_CONFIGS = {
    "Water temperature": {
        "df": temp_benchmark_df,
        "features": TEMP_FEATURES
    },

    "DO concentration": {
        "df": all_static_df,
        "features": DO_FEATURES
    },

    "Specific conductance": {
        "df": all_static_df,
        "features": COND_FEATURES
    },

    "pH": {
        "df": all_static_df,
        "features": PH_FEATURES
    },

    "Turbidity": {
        "df": all_static_df,
        "features": TURB_FEATURES
    }
}


# Feature Candidates
# The chemistry predictors stay fixed per target: they are the only columns
# with missing values, so every candidate uses exactly the same rows as the
# Nov 5 benchmark. The seasonal (Fourier K) and static MERIT parts are chosen
# inside the inner loop. "configured" (the TARGET_CONFIGS set) is always a
# candidate. hand_m is never used: it is 0 at every WQ node.
TARGET_CHEMISTRY = {
    "Water temperature": ["Specific conductance"],
    "DO concentration": ["Water temperature", "Specific conductance"],
    "Specific conductance": ["Water temperature"],
    "pH": ["Specific conductance"],
    "Turbidity": []
}

# Upstream-watershed attributes (opt-in static set "upstream", e.g.
# BENCHMARK_FS_STATIC=none,local_slope,reduced,upstream): three StreamCat
# metrics over each station's whole upstream watershed, chosen before any run
# for specific conductance (fetch_upstream_attributes.py): mean rock sulfur and
# calcium oxide (gypsum, evaporites, carbonates) and row-crop land (irrigation
# return flow). They are added next to local_slope, the one MERIT predictor
# that helps consistently.
UPSTREAM_FEATURES = ["ws_sulfur", "ws_cao", "ws_pctcrop"]

STATIC_SETS = {
    "none": [],
    "local_slope": ["local_slope"],
    "reduced": REDUCED_STATIC,
    "all": ALL_STATIC,
    "upstream": ["local_slope", *UPSTREAM_FEATURES]
}

if "upstream" in FS_STATIC_OPTIONS:
    _up = pd.read_csv(BENCHMARK_DIR / "upstream_attributes.csv").set_index("node")
    for target, cfg in TARGET_CONFIGS.items():
        cfg["df"] = cfg["df"].assign(**{c: cfg["df"]["node"].map(_up[c]) for c in UPSTREAM_FEATURES})

unknown_static = [s for s in FS_STATIC_OPTIONS if s not in STATIC_SETS]
if unknown_static:
    raise ValueError(f"Unknown BENCHMARK_FS_STATIC options: {unknown_static}")


def feature_candidates(target, cfg):
    candidates = {"configured": list(cfg["features"])}

    if FEATURE_SELECTION == "fixed":
        return candidates

    chemistry = TARGET_CHEMISTRY[target]
    if not set(chemistry) <= set(cfg["features"]):
        raise ValueError(f"{target}: chemistry predictors not in TARGET_CONFIGS")

    for K in FS_K_VALUES:
        for static in FS_STATIC_OPTIONS:
            features = [
                *chemistry,
                *fourier_features(K),
                *STATIC_SETS[static]
            ]
            if any(set(features) == set(f) for f in candidates.values()):
                continue
            candidates[f"K={K} | {static}"] = features

    return candidates


for target, cfg in TARGET_CONFIGS.items():
    cfg["candidates"] = feature_candidates(target, cfg)


# Discharge
# Hourly discharge from usgs_all_stations_hourly.csv, mapped to WQ nodes as the
# median over each node's stations, like the WQ variables. The feature is the
# discharge anomaly  q_anom = log(Q) - (that station's mean log Q):  raw log Q
# mostly measures river size (it overlaps log upstream area), while the
# dilution / sediment effects are within-station, over time. It uses only the
# station's own discharge record, never water-quality values.
# Rows without discharge are dropped (complete case); "baseline" uses the same
# rows without the feature, so the two runs are a paired comparison. The task
# becomes "predict water quality at a flow-gauged station with no WQ sensor".
HOURLY_FILE = Path("data/usgs/usgs_all_stations_hourly.csv")

if DISCHARGE_MODE:
    _station_to_node = {}
    for _node, _data in _G_master.nodes(data=True):
        for _cluster in _data.get("usgs_clusters", []):
            _stations = _cluster.get("member_stations", []) or (
                [_cluster["anchor_station"]] if _cluster.get("anchor_station") is not None else []
            )
            for _station in _stations:
                _station_to_node[_station] = _node

    _q = pd.read_csv(HOURLY_FILE, usecols=["station_id", "time", "Discharge"])
    _q["time"] = pd.to_datetime(_q["time"], utc=True, errors="coerce")
    _q["node"] = _q["station_id"].map(_station_to_node)
    _q = _q[_q["node"].notna() & (_q["Discharge"] > 0)].copy()
    _q["node"] = _q["node"].astype(int)
    _q = _q.groupby(["node", "time"], as_index=False)["Discharge"].median()
    _q["log_q"] = np.log(_q["Discharge"])
    reference_rows = _q[_q["time"] < TIME_CUTOFF] if DISCHARGE_REFERENCE == "pre_cutoff" else _q
    reference_mean = reference_rows.groupby("node")["log_q"].mean()
    _q["q_anom"] = _q["log_q"] - _q["node"].map(reference_mean)
    flow_columns = ["q_anom"]
    if DISCHARGE_CHANGE:
        # Shift timestamps before joining so missing hours never shorten the lag.
        previous = _q[["node", "time", "log_q"]].rename(columns={"log_q": "log_q_previous"})
        previous["time"] = previous["time"] + pd.Timedelta(hours=24)
        _q = _q.merge(previous, on=["node", "time"], how="left", validate="one_to_one")
        _q["q_change_24h"] = _q["log_q"] - _q["log_q_previous"]
        flow_columns.append("q_change_24h")
    flow_by_hour = _q.set_index(["node", "time"])[flow_columns]

    print(f"\nDischarge ({DISCHARGE_MODE}): {_q['node'].nunique()} WQ nodes with discharge")
    for target, cfg in TARGET_CONFIGS.items():
        # Retain the original row IDs to pair these predictions with the full-data fit.
        df = cfg["df"].drop(columns=flow_columns, errors="ignore").join(
            flow_by_hour, on=["node", "time"], how="left", validate="many_to_one"
        )
        df = df.dropna(subset=flow_columns)
        cfg["df"] = df
        used = df.dropna(subset=[target, *TARGET_CHEMISTRY[target]])
        per_node = used.groupby("node").size()
        print(
            f"  {target:<22} stations {len(per_node):>2} | rows {len(used):>7,} | "
            f"rows per station min {per_node.min():,}, median {int(per_node.median()):,}"
        )
        if DISCHARGE_MODE in ("on", "required"):
            features_used = flow_columns if DISCHARGE_CHANGE == "on" else ["q_anom"]
            feature_label = "Q + change24h" if DISCHARGE_CHANGE == "on" else "Q"
            cfg["candidates"] = {
                **(cfg["candidates"] if DISCHARGE_MODE == "on" else {}),
                **{f"{name} + {feature_label}": [*features, *features_used]
                   for name, features in cfg["candidates"].items()}
            }


if NEIGHBOUR:
    # placeholder; the value is computed inside every outer fold
    for target, cfg in TARGET_CONFIGS.items():
        cfg["df"] = cfg["df"].assign(**{NEIGHBOUR_COL: 0.0})
        cfg["candidates"] = {
            **cfg["candidates"],
            **{f"{name} + N": [*features, NEIGHBOUR_COL]
               for name, features in cfg["candidates"].items()}
        }


# --- option: dosat (BENCHMARK_DOSAT) ---
if DOSAT:
    _ds = pd.read_pickle(BENCHMARK_DIR / "dosat_features.pkl")
    _ds = _ds[_ds[DOSAT_COLS].notna().all(axis=1)]
    _target = "DO concentration"
    _cfg = TARGET_CONFIGS[_target]
    _df = _cfg["df"].drop(columns=DOSAT_COLS, errors="ignore")
    _merged = _df.merge(_ds, on=["node", "time"], how="left", validate="many_to_one")
    _merged.index = _df.index  # keep the original row index (row_index in the predictions)
    _cfg["df"] = _merged[_merged[DOSAT_COLS].notna().all(axis=1)].copy()
    _used = _cfg["df"].dropna(subset=[_target, *TARGET_CHEMISTRY[_target]])
    _before = _df.dropna(subset=[_target, *TARGET_CHEMISTRY[_target]])
    _per_node = _used.groupby("node").size()
    print(
        f"\nDO saturation ({DOSAT}): {_target} rows restricted to node-hours with do_sat and wt_diel\n"
        f"  stations {len(_per_node):>2} | rows {len(_used):>7,} (of {len(_before):,}) | "
        f"rows per station min {_per_node.min():,}, median {int(_per_node.median()):,}"
    )
    if DOSAT == "on":
        _cfg["candidates"] = {
            **_cfg["candidates"],
            **{f"{name} + S": [*features, "do_sat"]
               for name, features in _cfg["candidates"].items()},
            **{f"{name} + S + WD": [*features, "do_sat", "wt_diel"]
               for name, features in _cfg["candidates"].items()},
        }
# --- end option: dosat ---

# --- option: tailwater (BENCHMARK_TAILWATER) ---
if TAILWATER:
    _tw = pd.read_csv(BENCHMARK_DIR / "tailwater_features.csv").set_index("node")
    print(f"\nTailwater ({TAILWATER}): tw_tail > 0.1 at "
          f"{', '.join(_tw.loc[_tw['tw_tail'] > 0.1, 'stations'])}")
    for target, cfg in TARGET_CONFIGS.items():
        df = cfg["df"].drop(columns=TAILWATER_COLS, errors="ignore")
        _tail = df["node"].map(_tw["tw_tail"])
        if _tail.isna().any():
            raise ValueError(f"{target}: WQ nodes without a tailwater distance")
        cfg["df"] = df.assign(
            tw_tail=_tail,
            **{f"tw_tail_{c}": _tail * df[c] for c in TAILWATER_HARMONICS}
        )
        if TAILWATER == "on":
            cfg["candidates"] = {
                **cfg["candidates"],
                **{f"{name} + TW": [*features, *TAILWATER_COLS]
                   for name, features in cfg["candidates"].items()}
            }
# --- end option: tailwater ---

# --- option: runoff (BENCHMARK_RUNOFF) ---
if RUNOFF and RUNOFF != "event_full":
    _ro = pd.read_pickle(BENCHMARK_DIR / "runoff_features.pkl")
    _cfg = TARGET_CONFIGS["Turbidity"]
    _df = _cfg["df"].drop(columns=RUNOFF_COLS, errors="ignore")
    _merged = _df.merge(_ro, on=["node", "time"], how="left", validate="many_to_one")
    _merged.index = _df.index  # keep the original row index (row_index in the predictions)
    # Event arms use only the trailing features, independent of any whole-record SC mean.
    _required = ["sc_anom", "sc_d6"] if RUNOFF in EVENT_MODES else RUNOFF_COLS
    _cfg["df"] = _merged.dropna(subset=_required)
    _before = _df.dropna(subset=["Turbidity"])
    _used = _cfg["df"].dropna(subset=["Turbidity"])
    _per_node = _used.groupby("node").size()
    print(
        f"\nRunoff ({RUNOFF}): turbidity rows restricted to node-hours with runoff features: "
        f"stations {_before['node'].nunique()} -> {len(_per_node)} | rows {len(_before):,} -> {len(_used):,} | "
        f"rows per station min {_per_node.min():,}, median {int(_per_node.median()):,}"
    )
    if RUNOFF == "on":
        _cfg["candidates"] = {
            **_cfg["candidates"],
            **{f"{name} + R": [*features, "sc_anom", "sc_d6"]
               for name, features in _cfg["candidates"].items()},
            **{f"{name} + RM": [*features, *RUNOFF_COLS]
               for name, features in _cfg["candidates"].items()}
        }
    elif RUNOFF in ("event_additive", "event_seasonal"):
        _drops = runoff_drops(_cfg["df"], seasonal=RUNOFF == "event_seasonal")
        _cfg["df"] = _cfg["df"].join(_drops, validate="one_to_one")
        _cfg["candidates"] = {
            f"{name} + drops": [*features, *_drops.columns]
            for name, features in _cfg["candidates"].items()
        }
# --- end option: runoff ---

# --- option: phdiel (BENCHMARK_PHDIEL) ---
# pH with the diel part of water temperature. wt_diel uses only the station's own
# water-temperature sensor (no target values); its centred 24-hour window reaches
# up to 12 hours after the row, fine for filling in records but not for real-time
# use. Both arms keep exactly the pH rows that have wt_diel (pH rows without water
# temperature drop out), so baseline and on are paired.
if PHDIEL:
    if HISTORY_DIR:
        raise ValueError("BENCHMARK_PHDIEL uses data/benchmark_data only; not with BENCHMARK_HISTORY")
    _wd = pd.read_pickle(BENCHMARK_DIR / "phdiel_features.pkl")
    _wd_cfg = TARGET_CONFIGS["pH"]
    _wd_df = _wd_cfg["df"].drop(columns=PHDIEL_COLS, errors="ignore")
    _wd_merged = _wd_df.merge(_wd, on=["node", "time"], how="left", validate="many_to_one")
    _wd_merged.index = _wd_df.index
    _wd_cfg["df"] = _wd_merged[_wd_merged[PHDIEL_COLS].notna().all(axis=1)].copy()
    _wd_all = _wd_df.dropna(subset=["pH", *TARGET_CHEMISTRY["pH"]])
    _wd_used = _wd_cfg["df"].dropna(subset=["pH", *TARGET_CHEMISTRY["pH"]])
    print(
        f"\nDiel water temperature ({PHDIEL}): pH rows restricted to node-hours with wt_diel\n"
        f"  pH stations {_wd_all['node'].nunique()} -> {_wd_used['node'].nunique()} | "
        f"rows {len(_wd_all):,} -> {len(_wd_used):,}"
    )
    if PHDIEL == "on":
        _wd_cfg["candidates"] = {
            **_wd_cfg["candidates"],
            **{f"{name} + WD": [*features, *PHDIEL_COLS]
               for name, features in _wd_cfg["candidates"].items()}
        }
# --- end option: phdiel ---


if DOSAT_TRAILING or PHDIEL_TRAILING:
    from trailing_temperature_features import temperature_features

    _temperatures = temperature_features(all_static_df, include_saturation=bool(DOSAT_TRAILING))
    _temperatures = _temperatures.replace([np.inf, -np.inf], np.nan)
    for _target, _mode in [("DO concentration", DOSAT_TRAILING), ("pH", PHDIEL_TRAILING)]:
        if not _mode:
            continue
        _cfg = TARGET_CONFIGS[_target]
        _columns = ["wt_diel_trailing", "do_sat"] if _target == "DO concentration" else ["wt_diel_trailing"]
        _joined = _cfg["df"].join(_temperatures[_columns], on=["node", "time"], validate="many_to_one")
        _cfg["df"] = _joined.dropna(subset=_columns)
        if _mode != "baseline":
            # In the departure arm, do_sat is a fixed offset with coefficient one.
            _predictors = ["wt_diel_trailing"] if _mode == "departure" else _columns
            _cfg["candidates"] = {
                f"{name} + {' + '.join(_predictors)}": [*features, *_predictors]
                for name, features in _cfg["candidates"].items()
            }


# --- option: airtemp (BENCHMARK_AIRTEMP) ---
if AIRTEMP:
    _at = pd.read_pickle(BENCHMARK_DIR / "airtemp_features.pkl")
    print(f"\nAir temperature ({AIRTEMP}): rows restricted to node-hours with air-temperature features")
    for target, cfg in TARGET_CONFIGS.items():
        df = cfg["df"].drop(columns=AIRTEMP_COLS, errors="ignore")
        merged = df.merge(_at[["node", "time", *AIRTEMP_COLS]], on=["node", "time"],
                          how="left", validate="many_to_one")
        merged.index = df.index  # keep the row indices of the default run
        merged = merged[merged[AIRTEMP_COLS].notna().all(axis=1)].copy()
        cfg["df"] = merged
        used = merged.dropna(subset=[target, *TARGET_CHEMISTRY[target]])
        per_node = used.groupby("node").size()
        print(
            f"  {target:<22} stations {len(per_node):>2} | rows {len(used):>7,} | "
            f"rows per station min {per_node.min():,}, median {int(per_node.median()):,}"
        )
        if AIRTEMP == "on":
            cfg["candidates"] = {
                **cfg["candidates"],
                **{f"{name} + A": [*features, *AIRTEMP_COLS]
                   for name, features in cfg["candidates"].items()}
            }
# --- end option: airtemp ---

# Allow one downstream-dependent coefficient for recent warming relative to the past week.
TAILWATER_AIR_INTERACTION = os.environ.get("BENCHMARK_TAILWATER_AIR_INTERACTION", "")
if TAILWATER_AIR_INTERACTION:
    if TAILWATER_AIR_INTERACTION != "on" or (AIRTEMP, TAILWATER) != ("on", "on"):
        raise ValueError("Tailwater-air interaction requires the air and tailwater options on")
    temp_cfg = TARGET_CONFIGS["Water temperature"]
    temp_frame = temp_cfg["df"]
    temp_cfg["df"] = temp_frame.assign(
        tw_recent_warming=temp_frame["tw_tail"] * (temp_frame["at_24h"] - temp_frame["at_168h"])
    )
    temp_cfg["candidates"].update({
        f"{name} + TW-air": [*features, "tw_recent_warming"]
        for name, features in temp_cfg["candidates"].items()
        if "tw_tail" in features and "at_24h" in features
    })



if DAYMET:
    _dm = pd.read_pickle(BENCHMARK_DIR / "daymet_features.pkl")
    _dm = _dm[_dm[DAYMET_COLS].notna().all(axis=1)]
    print(f"\nDaymet ({DAYMET}): rows restricted to node-hours with Daymet features")
    for target, cfg in TARGET_CONFIGS.items():
        df = cfg["df"].drop(columns=DAYMET_COLS, errors="ignore")
        merged = df.merge(_dm, on=["node", "time"], how="inner")
        cfg["df"] = merged
        used = merged.dropna(subset=[target, *TARGET_CHEMISTRY[target]])
        per_node = used.groupby("node").size()
        print(
            f"  {target:<22} stations {len(per_node):>2} | rows {len(used):>7,} | "
            f"rows per station min {per_node.min():,}, median {int(per_node.median()):,}"
        )
        if DAYMET == "on":
            cfg["candidates"] = {
                **cfg["candidates"],
                **{f"{name} + D": [*features, *DAYMET_COLS]
                   for name, features in cfg["candidates"].items()}
            }


if RAIN:
    _rain = pd.read_pickle(BENCHMARK_DIR / f"rain_features_{RAIN}.pkl")
    for target, cfg in TARGET_CONFIGS.items():
        df = cfg["df"].drop(columns=RAIN_COLS, errors="ignore")
        merged = df.merge(_rain, on=["node", "time"], how="left")
        merged.index = df.index
        if merged[RAIN_COLS].isna().any().any():
            raise ValueError(f"{target}: node-hours without rainfall features")
        cfg["df"] = merged
        cfg["candidates"] = {
            **cfg["candidates"],
            **{f"{name} + R": [*features, *RAIN_COLS]
               for name, features in cfg["candidates"].items()}
        }
    print(f"Rainfall ({RAIN} graph): {len(RAIN_COLS)} features offered to every candidate")


def period_indicators(time):
    """Indicator columns of the period of each row (BENCHMARK_YEAR_EFFECT)."""
    t = pd.to_datetime(time, utc=True)
    if YEAR_EFFECT == "wy":
        period = (t.dt.year + (t.dt.month >= 10)).clip(2021, 2026).astype(str)
        prefix = "wy_"
    else:
        period = t.dt.strftime("%Y-%m")
        prefix = "ym_"
    levels = sorted(period.unique())
    return pd.DataFrame(
        {f"{prefix}{lv}": (period == lv).astype(float).to_numpy() for lv in levels[1:]},
        index=time.index
    )


if YEAR_EFFECT:
    for target, cfg in TARGET_CONFIGS.items():
        ind = period_indicators(cfg["df"]["time"])
        cfg["df"] = pd.concat([cfg["df"].drop(columns=ind.columns, errors="ignore"), ind], axis=1)
        cfg["candidates"] = {
            name: [*features, *ind.columns] for name, features in cfg["candidates"].items()
        }
        print(f"Year effect ({YEAR_EFFECT}) {target}: {ind.shape[1]} indicators, "
              f"reference {'WY2021' if YEAR_EFFECT == 'wy' else 'first month'}")


# Verify Features
all_ok = True

for target, cfg in TARGET_CONFIGS.items():
    union = sorted({
        f
        for features in cfg["candidates"].values()
        for f in features
    })

    required = [
        "node",
        target,
        *union
    ]

    missing = [
        c
        for c in required
        if c not in cfg["df"].columns
    ]

    if missing:
        all_ok = False
        print(
            target,
            "MISSING:",
            missing
        )
    else:
        print(
            target,
            "OK",
            "| feature candidates:",
            len(cfg["candidates"]),
            "| predictors in union:",
            len(union)
        )

if not all_ok:
    raise ValueError(
        "Fix missing columns before continuing."
    )


# Model Grids
if GRAPH_BETA_GRID is not None:
    RIDGE_ALPHAS = [
        float(x)
        for x in GRAPH_BETA_GRID
        if float(x) > 0
    ]
else:
    RIDGE_ALPHAS = [
        1e-4,
        1e-3,
        1e-2,
        1e-1,
        1.0,
        10.0,
        100.0
    ]

MODEL_CANDIDATES = {
    "Dummy": [
        {}
    ],

    "OLS": [
        {}
    ],

    "Ridge": [
        {
            "alpha": alpha
        }
        for alpha in RIDGE_ALPHAS
    ],

    "Elastic Net": [
        {
            "alpha": 0.001,
            "l1_ratio": 0.25
        },
        {
            "alpha": 0.01,
            "l1_ratio": 0.50
        },
        {
            "alpha": 0.10,
            "l1_ratio": 0.50
        },
        {
            "alpha": 1.00,
            "l1_ratio": 0.75
        }
    ],

    "Spline GAM": [
        {
            "n_knots": 4,
            "alpha": 0.1
        },
        {
            "n_knots": 4,
            "alpha": 1.0
        },
        {
            "n_knots": 6,
            "alpha": 1.0
        },
        {
            "n_knots": 6,
            "alpha": 10.0
        }
    ],

    "Random Forest": [
        {
            "n_estimators": 250,
            "max_depth": 8,
            "min_samples_leaf": 5
        },
        {
            "n_estimators": 250,
            "max_depth": 16,
            "min_samples_leaf": 5
        },
        {
            "n_estimators": 250,
            "max_depth": None,
            "min_samples_leaf": 10
        },
        {
            "n_estimators": 250,
            "max_depth": None,
            "min_samples_leaf": 20
        }
    ],

    "Gradient Boosting": [
        {
            "learning_rate": 0.05,
            "max_iter": 200,
            "max_leaf_nodes": 15,
            "l2_regularization": 0.0
        },
        {
            "learning_rate": 0.05,
            "max_iter": 300,
            "max_leaf_nodes": 15,
            "l2_regularization": 1.0
        },
        {
            "learning_rate": 0.05,
            "max_iter": 300,
            "max_leaf_nodes": 31,
            "l2_regularization": 1.0
        },
        {
            "learning_rate": 0.10,
            "max_iter": 200,
            "max_leaf_nodes": 15,
            "l2_regularization": 1.0
        }
    ]
}

print("Ridge grid:", RIDGE_ALPHAS)


# Model Builder
def build_benchmark_model(
    model_name,
    params
):

    if model_name == "Dummy":
        return Pipeline([
            (
                "model",
                DummyRegressor(
                    strategy="mean"
                )
            )
        ])

    if model_name == "OLS":
        return Pipeline([
            (
                "scale",
                StandardScaler()
            ),
            (
                "model",
                LinearRegression()
            )
        ])

    if model_name == "Ridge":
        return Pipeline([
            (
                "scale",
                StandardScaler()
            ),
            (
                "model",
                Ridge(
                    alpha=params["alpha"]
                )
            )
        ])

    if model_name == "Elastic Net":
        return Pipeline([
            (
                "scale",
                StandardScaler()
            ),
            (
                "model",
                ElasticNet(
                    alpha=params["alpha"],
                    l1_ratio=params["l1_ratio"],
                    max_iter=20000,
                    random_state=RANDOM_STATE
                )
            )
        ])

    if model_name == "Spline GAM":
        return Pipeline([
            (
                "splines",
                SplineTransformer(
                    n_knots=params["n_knots"],
                    degree=3,
                    include_bias=False
                )
            ),
            (
                "scale",
                StandardScaler()
            ),
            (
                "model",
                Ridge(
                    alpha=params["alpha"]
                )
            )
        ])

    if model_name == "Random Forest":
        return Pipeline([
            (
                "model",
                RandomForestRegressor(
                    n_estimators=params["n_estimators"],
                    max_depth=params["max_depth"],
                    min_samples_leaf=params["min_samples_leaf"],
                    random_state=RANDOM_STATE,
                    n_jobs=int(os.environ.get("BENCHMARK_RF_JOBS", "-1"))
                )
            )
        ])

    if model_name == "Gradient Boosting":
        return Pipeline([
            (
                "model",
                HistGradientBoostingRegressor(
                    learning_rate=params["learning_rate"],
                    max_iter=params["max_iter"],
                    max_leaf_nodes=params["max_leaf_nodes"],
                    l2_regularization=params["l2_regularization"],
                    random_state=RANDOM_STATE
                )
            )
        ])

    raise ValueError(
        f"Unknown model: {model_name}"
    )


# Equal Node Weights
def equal_node_weights(
    df,
    node_col="node"
):

    counts = (
        df
        .groupby(node_col)[node_col]
        .transform("size")
        .astype(float)
    )

    return (
        1.0 / counts
    ).to_numpy()


# Inner LOO Tuning
def tune_model_inner_loo(
    outer_train,
    target,
    features,
    model_name,
    node_col="node",
    params_list=None
):

    if params_list is None:
        params_list = MODEL_CANDIDATES[model_name]

    train_nodes = (
        outer_train[node_col]
        .drop_duplicates()
        .tolist()
    )

    best_score = np.inf
    best_params = None

    for params in params_list:

        node_mse = []

        for val_node in train_nodes:

            inner_train = outer_train[
                outer_train[node_col]
                != val_node
            ]

            inner_val = outer_train[
                outer_train[node_col]
                == val_node
            ]

            X_train = (
                inner_train[
                    features
                ]
                .to_numpy()
            )

            y_train = (
                inner_train[
                    target
                ]
                .to_numpy()
            )

            X_val = (
                inner_val[
                    features
                ]
                .to_numpy()
            )

            y_val = (
                inner_val[
                    target
                ]
                .to_numpy()
            )

            train_weights = (
                equal_node_weights(
                    inner_train,
                    node_col=node_col
                )
            )

            model = (
                build_benchmark_model(
                    model_name,
                    params
                )
            )

            model.fit(
                X_train,
                y_train,
                model__sample_weight=
                    train_weights
            )

            pred = (
                model.predict(
                    X_val
                )
            )

            mse = (
                np.mean(
                    (
                        y_val
                        - pred
                    ) ** 2
                )
            )

            node_mse.append(
                mse
            )

        mean_node_mse = (
            np.mean(
                node_mse
            )
        )

        if (
            mean_node_mse
            < best_score
        ):

            best_score = (
                mean_node_mse
            )

            best_params = (
                params.copy()
            )

    return (
        best_params,
        best_score
    )


# Inner LOO Feature Selection
def thin_rows(df, stride, node_col="node"):
    """Every stride-th row of each node (rows are in time order per node)."""
    if stride == 1:
        return df
    return df[df.groupby(node_col).cumcount() % stride == 0]


def select_and_tune_inner_loo(
    outer_train,
    target,
    candidates,
    model_name,
    node_col="node"
):
    """Choose (feature set, settings) by inner-LOO node MSE only.
    Returns (feature set name, settings, inner MSE)."""

    tune_df = thin_rows(outer_train, INNER_STRIDE, node_col)
    grid = MODEL_CANDIDATES[model_name]

    # The dummy model ignores its inputs, so the feature set is irrelevant.
    if model_name == "Dummy":
        candidates = {"configured": candidates["configured"]}

    def tune(name, params_list):
        return tune_model_inner_loo(
            outer_train=tune_df,
            target=target,
            features=candidates[name],
            model_name=model_name,
            node_col=node_col,
            params_list=params_list
        )

    if len(candidates) == 1 or len(grid) == 1 or FS_SEARCH == "joint":
        best = None
        for name in candidates:
            params, score = tune(name, grid)
            if best is None or score < best[2]:
                best = (name, params, score)
        return best

    # two_stage: features at the middle setting of the grid, then settings
    reference = grid[len(grid) // 2]
    stage1 = {name: tune(name, [reference])[1] for name in candidates}
    name = min(stage1, key=stage1.get)
    others = [p for p in grid if p is not reference]
    params, score = tune(name, others)
    if stage1[name] <= score:
        params, score = reference.copy(), stage1[name]
    return name, params, score


# Nested Outer LOO
def outer_fold_masks(work, nodes, node_col):
    """(label, train mask, test mask) for every outer fold of BENCHMARK_SPLIT."""
    node = work[node_col].to_numpy()
    if SPLIT == "loo":
        return [(n, node != n, node == n) for n in nodes]
    rng = np.random.default_rng(RANDOM_STATE)
    if SPLIT in ("station_repeated", "station_single"):
        k = max(1, int(round(SPLIT_TEST_FRACTION * len(nodes))))
        out = []
        for r in range(1 if SPLIT == "station_single" else SPLIT_REPEATS):
            test = rng.choice(np.array(nodes), size=k, replace=False)
            m = np.isin(node, test)
            out.append((f"draw {r + 1}: " + ",".join(map(str, sorted(test))), ~m, m))
        return out
    if SPLIT == "time_within":
        rank = (
            pd.to_datetime(work["time"], utc=True)
            .groupby(work[node_col]).rank(method="first", pct=True).to_numpy()
        )
        m = rank > 1 - SPLIT_TEST_FRACTION
        return [("last 20% of every station", ~m, m)]
    if SPLIT == "subbasin":
        out = []
        for name, _, _ in SUBBASINS:
            test = [n for n in nodes if NODE_SUBBASIN[int(n)] == name]
            if test:
                m = np.isin(node, test)
                out.append((f"{name}: " + ",".join(map(str, sorted(test))), ~m, m))
        return out
    m = rng.random(len(work)) < SPLIT_TEST_FRACTION
    return [("random 20% of rows", ~m, m)]


def neighbour_anomaly(pool, rows, target, node_col="node"):
    """nbr_anom for every row of rows, from the stations in pool (see NEIGHBOUR)."""
    stat = pool.groupby(node_col)[target].agg(["mean", "std"])
    z = (pool[target] - pool[node_col].map(stat["mean"])) / pool[node_col].map(stat["std"])
    Z = pd.DataFrame({
        "t": pool["time"].to_numpy(), "n": pool[node_col].to_numpy(),
        "z": z.replace([np.inf, -np.inf], np.nan).to_numpy(),
    }).pivot_table(index="t", columns="n", values="z", aggfunc="mean")
    out = np.zeros(len(rows))
    for node, pos in rows.groupby(node_col).indices.items():
        cols = [n for n in NEIGHBOUR_ORDER[int(node)] if n in Z.columns]
        if not cols:
            continue
        M = Z.reindex(index=pd.DatetimeIndex(rows["time"].iloc[pos]), columns=cols).to_numpy()
        ok = ~np.isnan(M)
        keep = ok & (np.cumsum(ok, axis=1) <= NEIGHBOUR_K)
        n = keep.sum(axis=1)
        out[pos] = np.where(n > 0, np.where(keep, M, 0.0).sum(axis=1) / np.maximum(n, 1), 0.0)
    return out


def benchmark_target_nested_loo(
    df,
    target,
    candidates,
    node_col="node",
    model_names=None
):

    if model_names is None:

        model_names = [
            "Dummy",
            "OLS",
            "Ridge",
            "Elastic Net",
            "Spline GAM",
            "Random Forest",
            "Gradient Boosting",
            GRAPH_MODEL_NAME
        ]

    if NEIGHBOUR_NESTED and (model_names != [GRAPH_MODEL_NAME] or target != "pH" or SPLIT != "loo"
                             or GRAPH_SELECT != "loo" or target in GRAPH_LOG_TARGETS):
        raise ValueError("Nested pH donors require graph-only raw pH with nested leave-one-node-out tuning")
    if BASIN != "whole":
        df = df.loc[df[node_col].isin(GRAPH_NODES)]

    # every candidate is fitted on the same rows
    features_union = sorted({
        f
        for features in candidates.values()
        for f in features
    })

    do_departure = target == "DO concentration" and DOSAT_TRAILING == "departure"
    required = [
        node_col,
        target,
        *features_union,
        *(["date", "n_hours"] if DAILY_MIN_HOURS is not None else []),
        *(["do_sat"] if do_departure else []),
        *(["time"] if TIME_SPLIT or SPLIT == "time_within" or NEIGHBOUR else []),
        *(["orig"] if HISTORY_DIR else [])
    ]

    work = (
        df[
            required
        ]
        .replace(
            [
                np.inf,
                -np.inf
            ],
            np.nan
        )
        .dropna()
        .copy()
    )

    nodes = (
        work[
            node_col
        ]
        .drop_duplicates()
        .tolist()
    )
    if DAILY_MIN_HOURS is not None and len(nodes) < 3:
        raise ValueError(f"{target}: fewer than three stations have qualifying days for nested LOO")

    if HISTORY_DIR:
        # only stations with current rows are tested; the others always train
        nodes = [n for n in nodes if n in set(work.loc[work["orig"] == 1, node_col])]
        print(
            f"History: {int((work['orig'] == 0).sum()):,} added rows, "
            f"{work[node_col].nunique() - len(nodes)} training-only stations"
        )

    if TIME_SPLIT:
        before = pd.to_datetime(work["time"], utc=True) < TIME_CUTOFF
        n_before = work[before].groupby(node_col).size()
        n_after = work[~before].groupby(node_col).size()
        train_nodes_ok = set(n_before[n_before >= TIME_SPLIT_MIN_HOURS].index)
        nodes = [n for n in nodes if n_after.get(n, 0) >= TIME_SPLIT_MIN_HOURS]
        print(
            f"Time split {TIME_SPLIT}: {len(train_nodes_ok)} training stations, "
            f"{len(nodes)} test stations"
        )

    print(
        "\nTarget:",
        target
    )

    print(
        "Nodes:",
        len(nodes)
    )

    print(
        "Rows:",
        f"{len(work):,}"
    )

    print(
        "Feature candidates:",
        len(candidates)
    )

    prediction_rows = []
    tuning_rows = []

    folds = outer_fold_masks(work, nodes, node_col)

    for (
        fold_number,
        (test_node, train_mask, test_mask)
    ) in enumerate(
        folds,
        start=1
    ):

        print(
            f"\rOuter fold "
            f"{fold_number}/"
            f"{len(folds)} "
            f"| test "
            f"{test_node}",
            end=""
        )

        outer_train = work[train_mask]
        outer_test = work[test_mask]

        if TIME_SPLIT:
            outer_train = outer_train[
                before.loc[outer_train.index]
                & outer_train[node_col].isin(train_nodes_ok)
            ]
            outer_test = outer_test[~before.loc[outer_test.index]]

        if HISTORY_DIR:
            outer_test = outer_test[outer_test["orig"] == 1]

        if NEIGHBOUR_NESTED:
            anomalies = past_standardized_readings(outer_train, target)
            test_feature, test_donors = donor_feature(anomalies, outer_test, NEIGHBOUR_ORDER, NEIGHBOUR_K)
            train_feature, _ = donor_feature(anomalies, outer_train, NEIGHBOUR_ORDER, NEIGHBOUR_K)
            outer_test = outer_test.assign(**{NEIGHBOUR_COL: test_feature})
            outer_train = outer_train.assign(**{NEIGHBOUR_COL: train_feature})
        elif NEIGHBOUR:
            outer_test = outer_test.assign(
                **{NEIGHBOUR_COL: neighbour_anomaly(outer_train, outer_test, target, node_col)}
            )
            outer_train = outer_train.assign(
                **{NEIGHBOUR_COL: neighbour_anomaly(outer_train, outer_train, target, node_col)}
            )

        y_test = (
            outer_test[
                target
            ]
            .to_numpy()
        )

        if do_departure:
            # Subtracting the same known offset from observation and prediction
            # leaves each inner validation error exactly unchanged in mg/L.
            outer_train = outer_train.assign(**{target: outer_train[target] - outer_train["do_sat"]})

        for model_name in model_names:

            # --- option: blend ---
            if model_name == BLEND_NAME:
                feature_set, best_params, inner_mse, pred = fit_predict_blend(
                    outer_train, outer_test, target, candidates
                )
            # --- end option: blend ---

            elif model_name in (GRAPH_MODEL_NAME, GRAPH_GB_NAME):

                (
                    feature_set,
                    best_params,
                    inner_mse,
                    pred
                ) = (
                    fit_predict_graph_laplacian
                    if model_name == GRAPH_MODEL_NAME
                    else fit_predict_graph_gb
                )(
                    outer_train,
                    outer_test,
                    target,
                    candidates
                )

            else:

                (
                    feature_set,
                    best_params,
                    inner_mse
                ) = (
                    select_and_tune_inner_loo(
                        outer_train=
                            outer_train,
                        target=
                            target,
                        candidates=
                            candidates,
                        model_name=
                            model_name,
                        node_col=
                            node_col
                    )
                )

                features = candidates[
                    feature_set
                ]

                X_test = (
                    outer_test[
                        features
                    ]
                    .to_numpy()
                )

                X_train = (
                    outer_train[
                        features
                    ]
                    .to_numpy()
                )

                y_train = (
                    outer_train[
                        target
                    ]
                    .to_numpy()
                )

                train_weights = (
                    equal_node_weights(
                        outer_train,
                        node_col=
                            node_col
                    )
                )

                model = (
                    build_benchmark_model(
                        model_name,
                        best_params
                    )
                )

                model.fit(
                    X_train,
                    y_train,
                    model__sample_weight=
                        train_weights
                )

                pred = (
                    model.predict(
                        X_test
                    )
                )

                # --- option: blend ---
                if model_name == "Gradient Boosting":  # reused by the Graph-GB blend
                    _GB_LAST.clear()
                    _GB_LAST.update({
                        "id": _fold_id(target, outer_test), "feature_set": feature_set,
                        "best_params": best_params, "inner_mse": inner_mse, "pred": pred,
                    })
                # --- end option: blend ---

            if do_departure:
                pred = pred + outer_test["do_sat"].to_numpy()

            for (
                row_index,
                row_node,
                y_true,
                y_pred
            ) in zip(
                outer_test.index,
                outer_test[node_col],
                y_test,
                pred
            ):

                prediction_rows.append({
                    "target":
                        target,
                    "model":
                        model_name,
                    "fold":
                        fold_number,
                    "node":
                        row_node,
                    "row_index":
                        row_index,
                    "y_true":
                        y_true,
                    "y_pred":
                        y_pred
                })

            tuning_rows.append({
                **({"test_hours_with_donors": int((test_donors > 0).sum()),
                    "test_hours": len(test_donors)} if NEIGHBOUR_NESTED else {}),
                "target":
                    target,
                "outer_test_node":
                    test_node,
                "model":
                    model_name,
                "features":
                    feature_set,
                "best_params":
                    best_params,
                "inner_node_mse":
                    inner_mse
            })
            if target == "Turbidity" and RUNOFF in EVENT_MODES:
                tuning_rows[-1]["peak_threshold_fnu"] = peak_threshold(
                    outer_train[target], equal_node_weights(outer_train, node_col=node_col)
                )

    print()

    predictions = (
        pd.DataFrame(
            prediction_rows
        )
    )
    if DAILY_MIN_HOURS is not None:
        predictions = predictions.join(work[["date", "n_hours"]], on="row_index", validate="many_to_one")

    tuning = (
        pd.DataFrame(
            tuning_rows
        )
    )

    metric_rows = []

    for model_name in model_names:

        p = (
            predictions[
                predictions[
                    "model"
                ]
                == model_name
            ]
            .copy()
        )

        weights = (
            equal_node_weights(
                p,
                node_col="node"
            )
        )

        r2 = (
            r2_score(
                p["y_true"],
                p["y_pred"],
                sample_weight=
                    weights
            )
        )

        rmse = (
            np.sqrt(
                mean_squared_error(
                    p["y_true"],
                    p["y_pred"],
                    sample_weight=
                        weights
                )
            )
        )

        metric_rows.append({
            "Target":
                target,
            "Model":
                model_name,
            "Nodes":
                p[
                    "node"
                ].nunique(),
            "Rows":
                len(p),
            "R2":
                r2,
            "RMSE":
                rmse
        })

    results = (
        pd.DataFrame(
            metric_rows
        )
        .sort_values(
            "R2",
            ascending=False
        )
        .reset_index(
            drop=True
        )
    )

    return (
        results,
        predictions,
        tuning
    )


# Run Benchmarks
if RUN_TARGETS:
    TARGET_CONFIGS = {t: TARGET_CONFIGS[t] for t in RUN_TARGETS}

MODEL_NAMES = RUN_MODELS or [*MODEL_CANDIDATES, GRAPH_MODEL_NAME]
if DAILY_MIN_HOURS is not None:
    from daily_graph_data import daily_model_rows

    if MODEL_NAMES != [GRAPH_MODEL_NAME] or SPLIT != "loo" or GRAPH_SELECT != "loo":
        raise ValueError("Daily refits require the graph-only benchmark with nested leave-one-node-out tuning")
    if any((TIME_SPLIT, DISCHARGE_MODE, NEIGHBOUR, HISTORY_DIR, YEAR_EFFECT, RAIN, DAYMET,
            DOSAT, DOSAT_TRAILING, TAILWATER, RUNOFF, PHDIEL, PHDIEL_TRAILING, AIRTEMP,
            GRAPH_PENALTY_TEST, GRAPH_VARYING_COLS, GRAPH_LOG_TARGETS, GRAPH_AVERAGE_TOP != 1,
            GRAPH_EXTENDED, "upstream" in FS_STATIC_OPTIONS)):
        raise ValueError("Daily refits use the baseline graph and its seasonal, static and chemistry predictors")
    for target, cfg in TARGET_CONFIGS.items():
        cfg["df"], cfg["candidates"] = daily_model_rows(cfg["df"], target, cfg["candidates"], DAILY_MIN_HOURS)

if DOSAT_TRAILING == "departure" and (MODEL_NAMES != [GRAPH_MODEL_NAME] or "DO concentration" in GRAPH_LOG_TARGETS):
    raise ValueError("The DO departure experiment requires raw-target Graph-Laplacian regression")
if GRAPH_PENALTY_TEST and (
    MODEL_NAMES != [GRAPH_MODEL_NAME] or GRAPH_SELECT != "loo"
    or GRAPH_VARYING_COLS or GRAPH_LOG_TARGETS
):
    raise ValueError("Graph penalty tests require graph-only raw-target intercept models with inner LOO")

# --- option: blend ---
# the blend runs after its two components in every fold, so it reuses their fits
if BLEND_NAME in MODEL_NAMES:
    MODEL_NAMES = [m for m in MODEL_NAMES if m != BLEND_NAME] + [BLEND_NAME]
# --- end option: blend ---

print("Targets:", list(TARGET_CONFIGS))
print("Models:", MODEL_NAMES)

all_benchmark_results = []
benchmark_predictions = {}
benchmark_tuning = {}

for target, cfg in TARGET_CONFIGS.items():

    print(
        "\n"
        + "=" * 80
    )

    print(
        "STARTING:",
        target
    )

    print(
        "=" * 80
    )

    (
        results,
        predictions,
        tuning
    ) = (
        benchmark_target_nested_loo(
            df=
                cfg["df"],
            target=
                target,
            candidates=
                cfg["candidates"],
            model_names=
                MODEL_NAMES
        )
    )

    all_benchmark_results.append(
        results
    )

    benchmark_predictions[
        target
    ] = predictions

    benchmark_tuning[
        target
    ] = tuning

    safe_name = (
        target
        .lower()
        .replace(
            " ",
            "_"
        )
    )

    results.to_csv(
        RESULTS_DIR
        / f"{safe_name}_metrics.csv",
        index=False
    )

    predictions.to_pickle(
        RESULTS_DIR
        / f"{safe_name}_predictions.pkl"
    )

    tuning.to_pickle(
        RESULTS_DIR
        / f"{safe_name}_tuning.pkl"
    )

    print(
        "\nSaved:",
        target
    )

    print(
        results.to_string(
            index=False
        )
    )


# Combine Results
benchmark_results = (
    pd.concat(
        all_benchmark_results,
        ignore_index=True
    )
)

benchmark_results = (
    benchmark_results
    .sort_values(
        [
            "Target",
            "R2"
        ],
        ascending=[
            True,
            False
        ]
    )
    .reset_index(
        drop=True
    )
)

print(
    benchmark_results.to_string(
        index=False
    )
)


# Save Metrics
benchmark_results.to_csv(
    RESULTS_DIR
    / "benchmark_metrics.csv",
    index=False
)

benchmark_results.to_pickle(
    RESULTS_DIR
    / "benchmark_metrics.pkl"
)

print("Saved master metrics.")


# Save Predictions
all_predictions = (
    pd.concat(
        benchmark_predictions.values(),
        ignore_index=True
    )
)

all_predictions.to_csv(
    RESULTS_DIR
    / "benchmark_predictions.csv",
    index=False
)

all_predictions.to_pickle(
    RESULTS_DIR
    / "benchmark_predictions.pkl"
)

print(
    "Prediction rows:",
    f"{len(all_predictions):,}"
)


# Save Tuning
all_tuning = (
    pd.concat(
        benchmark_tuning.values(),
        ignore_index=True
    )
)

all_tuning.to_pickle(
    RESULTS_DIR
    / "benchmark_tuning.pkl"
)

tuning_csv = (
    all_tuning.copy()
)

tuning_csv[
    "best_params"
] = (
    tuning_csv[
        "best_params"
    ]
    .astype(str)
)

tuning_csv.to_csv(
    RESULTS_DIR
    / "benchmark_tuning.csv",
    index=False
)

print("Saved tuning results.")

# How often each feature set was chosen (one choice per outer fold)
feature_selection_counts = (
    all_tuning
    .groupby(["target", "model", "features"])
    .size()
    .rename("outer_folds")
    .reset_index()
    .sort_values(["target", "model", "outer_folds"], ascending=[True, True, False])
)

feature_selection_counts.to_csv(
    RESULTS_DIR
    / "feature_selection_counts.csv",
    index=False
)

print("\nFEATURE SETS CHOSEN (outer folds)\n")
print(feature_selection_counts.to_string(index=False))


# Save Configs
FEATURE_CONFIGS = {
    target:
        cfg["candidates"]
    for target, cfg
    in TARGET_CONFIGS.items()
}

with open(
    RESULTS_DIR
    / "feature_configs.json",
    "w"
) as f:

    json.dump(
        FEATURE_CONFIGS,
        f,
        indent=2
    )

benchmark_config = {
    "random_state":
        RANDOM_STATE,
    "basin": BASIN,
    "basin_nodes": [int(node) for node in GRAPH_NODES],
    "ridge_alphas":
        RIDGE_ALPHAS,
    "models":
        MODEL_NAMES,
    "graph_laplacian": {
        "laplacians": "data/benchmark_data/effective_laplacians_clean.pkl (Kron-reduced, scaled)"
                      " + unweighted_compressed, length_pow_{0.25,0.5,0.75} and confluence_compressed"
                      " (built from the compressed graph, same Kron/scaling)",
        "extended": GRAPH_EXTENDED,
        "average_top": GRAPH_AVERAGE_TOP,
        "select": GRAPH_SELECT,
        "varying": GRAPH_VARYING_COLS,
        "dam_resistance": DAM_RESISTANCE,
        "dams_on_network": len(DAMS_ON_EDGE),
        "tailup_ranges_km": list(TAILUP_RANGES_KM),
        "graph_gb_params": GRAPH_GB_PARAMS,
        "discharge": DISCHARGE_MODE or "off",
        "neighbour": f"{NEIGHBOUR_MODE}, K={NEIGHBOUR_K}" if NEIGHBOUR else "off",
        "history": HISTORY_DIR or "off",
        "year_effect": YEAR_EFFECT or "off",
        "rain": RAIN or "off",
        "daymet": DAYMET or "off",
        "blend": {"model": BLEND_NAME, "weights": BLEND_WEIGHTS.tolist(),
                  "selected_by": "inner LOO on the outer training stations, tuned settings refit"},
        "dosat": DOSAT or "off",
        "tailwater": TAILWATER or "off",
        "runoff": RUNOFF or "off",
        "phdiel": PHDIEL or "off",
        "airtemp": AIRTEMP or "off",
        "time_split": TIME_SPLIT or "off",
        "split": SPLIT,
        "split_repeats": SPLIT_REPEATS,
        "subbasins": {str(k): v for k, v in sorted(NODE_SUBBASIN.items())},
        "time_split_min_hours": TIME_SPLIT_MIN_HOURS,
        "confluence_eps": CONFLUENCE_EPS,
        "log_target_candidates": GRAPH_LOG_TARGETS,
        "weightings": list(EFFECTIVE_LAPLACIANS),
        "lambda_grid": GRAPH_LAMBDA_GRID,
        "lambda_beta_grid": GRAPH_BETA_GRID,
        "tuned_by": "inner leave-one-node-out, same folds and rows as the other models",
    },
    "feature_selection": {
        "mode": FEATURE_SELECTION,
        "search": FS_SEARCH,
        "fourier_K": FS_K_VALUES,
        "static_options": FS_STATIC_OPTIONS,
        "inner_row_stride": INNER_STRIDE,
        "chemistry": TARGET_CHEMISTRY,
        "selected_by": "inner leave-one-node-out MSE; candidates in feature_configs.json",
    },
    "validation":
        "Nested leave-one-node-out",
    "training_weighting":
        "Equal total weight per monitoring node"
}
if TAILWATER_AIR_INTERACTION:
    benchmark_config["graph_laplacian"]["tailwater_air_interaction"] = TAILWATER_AIR_INTERACTION
if DAILY_MIN_HOURS is not None:
    benchmark_config["daily_aggregation"] = {
        "timezone": "UTC", "min_hours": DAILY_MIN_HOURS,
        "method": "mean over complete benchmark hours at each node; hour-of-day terms removed",
        "key": ["target", "node", "date"], "row_index": "first contributing hourly source row",
    }
if DOSAT_TRAILING:
    benchmark_config["graph_laplacian"]["dosat_trailing"] = DOSAT_TRAILING
if PHDIEL_TRAILING:
    benchmark_config["graph_laplacian"]["phdiel_trailing"] = PHDIEL_TRAILING
if GRAPH_PENALTY_TEST:
    benchmark_config["graph_laplacian"]["penalty_test"] = GRAPH_PENALTY_TEST
if DISCHARGE_CHANGE:
    benchmark_config["graph_laplacian"]["discharge_change_24h"] = DISCHARGE_CHANGE
if DISCHARGE_REFERENCE:
    benchmark_config["graph_laplacian"]["discharge_reference"] = DISCHARGE_REFERENCE

with open(
    RESULTS_DIR
    / "benchmark_config.json",
    "w"
) as f:

    json.dump(
        benchmark_config,
        f,
        indent=2
    )

print("Saved configs.")


# R2 Table
r2_table = (
    benchmark_results
    .pivot(
        index="Target",
        columns="Model",
        values="R2"
    )
)

print(
    "\nR2 TABLE\n"
)

print(
    r2_table.to_string()
)

r2_table.to_csv(
    RESULTS_DIR
    / "r2_comparison_table.csv"
)


# RMSE Table
rmse_table = (
    benchmark_results
    .pivot(
        index="Target",
        columns="Model",
        values="RMSE"
    )
)

print(
    "\nRMSE TABLE\n"
)

print(
    rmse_table.to_string()
)

rmse_table.to_csv(
    RESULTS_DIR
    / "rmse_comparison_table.csv"
)


# Best Conventional Models
best_conventional = (
    benchmark_results[
        ~benchmark_results["Model"].isin([GRAPH_MODEL_NAME, GRAPH_GB_NAME, BLEND_NAME])
    ]
    .sort_values(
        "R2",
        ascending=False
    )
    .groupby(
        "Target",
        as_index=False
    )
    .first()
)

print(
    "\nBEST CONVENTIONAL MODELS\n"
)

print(
    best_conventional.to_string(
        index=False
    )
)

best_conventional.to_csv(
    RESULTS_DIR
    / "best_conventional_models.csv",
    index=False
)


# Tuning Summary
TUNED_MODELS = [
    "Ridge",
    "Elastic Net",
    "Spline GAM",
    "Random Forest",
    "Gradient Boosting"
]

for target in TARGET_CONFIGS:

    print(
        "\n"
        + "=" * 80
    )

    print(target)

    print(
        "=" * 80
    )

    target_tuning = (
        all_tuning[
            all_tuning[
                "target"
            ]
            == target
        ]
    )

    for model_name in TUNED_MODELS:

        print(
            "\n",
            model_name
        )

        summary = (
            target_tuning[
                target_tuning[
                    "model"
                ]
                == model_name
            ][
                "best_params"
            ]
            .astype(str)
            .value_counts()
            .rename_axis(
                "Parameters"
            )
            .reset_index(
                name="Outer folds"
            )
        )

        print(
            summary.to_string(
                index=False
            )
        )


# Graph Results
# The Graph-Laplacian model is now fitted inside the benchmark loop above,
# so it is already in benchmark_results. (Previously its row was read from a
# hand-made graph_laplacian_metrics.csv, fitted on different rows/features.)
final_results = (
    benchmark_results.copy()
)


# Final Table
final_results = (
    final_results
    .sort_values(
        [
            "Target",
            "R2"
        ],
        ascending=[
            True,
            False
        ]
    )
    .reset_index(
        drop=True
    )
)

print(
    "\nFINAL TABLE\n"
)

print(
    final_results.to_string(
        index=False
    )
)


# Save Final
final_results.to_csv(
    RESULTS_DIR
    / "final_model_comparison.csv",
    index=False
)

final_results.to_pickle(
    RESULTS_DIR
    / "final_model_comparison.pkl"
)

print("Finished.")

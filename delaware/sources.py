"""Cache the original public inputs for the Delaware specific-conductance study."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import time
from urllib.parse import urlparse
import zipfile

import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "delaware"
RAW = DATA / "raw"
OUT = ROOT / "results" / "delaware"
FIRST, LAST = "1984-09-30", "2021-12-31"
PREDICTIONS = "output_model_predictions.csv"
# The paper's two Table 1 models are first. The suffix S denotes the spatial split.
REF = ("RFminstatdynS", "RGCNstatdynS", "RFdynS", "RGCNdynS",
       "RFstatdynS", "RGCNminstatdynS")
PAPER = "6365866cd34ebe442507d0c7"
SPATIAL = "5f6a285d82ce38aaa244912e"
WQP = {"sc": "Specific conductance", "temperature": "Temperature, water",
       "ph": "pH", "oxygen": "Dissolved oxygen (DO)"}
USGS = {"00095": "sc", "00010": "temperature", "00060": "discharge",
        "00300": "oxygen", "00400": "ph"}
NHD = "https://dmap-data-commons-ow.s3.amazonaws.com/NHDPlusV21/Data/NHDPlusMA/"
NHD_DIR = RAW / "NHDPlusMA" / "NHDPlus02"
ARCHIVES = {
    "NHDPlusV21_MA_02_NHDPlusAttributes_09.7z": (
        "c0dfab91b6d84e9ec8f708cb29e697b0901b0292008107270bf847579c85fb48",
        ["NHDPlusAttributes/PlusFlowlineVAA.dbf", "NHDPlusAttributes/elevslope.dbf"]),
    "NHDPlusV21_MA_02_NHDSnapshot_04.7z": (
        "232211143c57c866aac978cc7a83826347076e65ef775cebda061e4228b2e27a",
        ["NHDSnapshot/Hydrography/NHDFlowline." + ext for ext in ("dbf", "shp", "shx", "prj")]),
}
FIXED = {
    PREDICTIONS: "bcf3fdb7171e4c74d0b9bddca8040bbb5e2cd3e996faf8552b96dfaab5bf2c61",
    "study_stream_reaches.dbf": "1c98594facc8c8c7449894d2d499e6a5f8b7ec7e73501a3259a5313916f308cf",
    "study_stream_reaches.prj": "a02a27b1d1982c8516d83398e85a3c8b1aef1713c13ef4d84d7bde17430c07c4",
    "study_stream_reaches.shp": "4fc46f52b63397f6f746e5746e54dc3d9ede0f19dc3ba468136fd00640412b19",
    "study_stream_reaches.shx": "a7e266f543b2c0c477ea021d81388b527c349f71fbce4f6136fab0a7f362899d",
}


def sha256(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def session():
    s = requests.Session()
    retries = Retry(total=5, backoff_factor=2, status_forcelist=[429, 500, 502, 503, 504])
    s.mount("https://", HTTPAdapter(max_retries=retries))
    return s


def download(s, url, dest, *, digest=None, params=None):
    if dest.exists() and (digest is None or sha256(dest) == digest):
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".part")
    for attempt in range(3):
        try:
            with s.get(url, params=params, stream=True, timeout=(30, 240)) as r:
                r.raise_for_status()
                with tmp.open("wb") as f:
                    for chunk in r.iter_content(1 << 20):
                        f.write(chunk)
            if digest and sha256(tmp) != digest:
                raise ValueError(f"Unexpected source revision or incomplete file: {dest.name}")
            if dest.suffix == ".zip":
                with zipfile.ZipFile(tmp) as z:
                    if z.testzip() or not any(n.endswith(".csv") for n in z.namelist()):
                        raise ValueError(f"Incomplete archive: {dest.name}")
            tmp.replace(dest)
            print(f"Downloaded {dest.name}", flush=True)
            return
        except (requests.RequestException, zipfile.BadZipFile, ValueError):
            if attempt == 2:
                raise
            time.sleep(5 * (attempt + 1))


def fetch_releases():
    s = session()
    for item, names in [(PAPER, [PREDICTIONS]), (SPATIAL, list(FIXED)[1:])]:
        if all((RAW / f).exists() and sha256(RAW / f) == FIXED[f] for f in names):
            continue
        r = s.get(f"https://www.sciencebase.gov/catalog/item/{item}?format=json", timeout=60)
        r.raise_for_status()
        meta = r.json()
        files = [*meta["files"], *(f for group in meta.get("facets", []) for f in group.get("files", []))]
        for name in names:
            file = next(f for f in files if f["name"] == name)
            download(s, file["url"], RAW / name, digest=FIXED[name])
    for name, (digest, parts) in ARCHIVES.items():
        path = RAW / name
        download(s, NHD + name, path, digest=digest)
        if not all((NHD_DIR / p).is_file() for p in parts):
            executable = shutil.which("bsdtar") or shutil.which("7zz") or shutil.which("7z")
            if not executable:
                raise RuntimeError("Install bsdtar (libarchive-tools) or 7-Zip for the NHDPlus inputs.")
            files = ["NHDPlusMA/NHDPlus02/" + p for p in parts]
            args = ["-xf", name] if "bsdtar" in executable else ["x", "-y", name]
            subprocess.run([executable, *args, *files], cwd=RAW, check=True)


def wqp_path(basin, variable):
    name = WQP.get(variable, "00300" if variable == "00300" else "Station").replace(" ", "_")
    return RAW / "wqp" / f"{basin}_{name}.zip"


def fetch_wqp():
    s = session()
    for variable in ["station", *WQP, "00300"]:
        for basin in [1, 2]:
            hucs = [f"02040{basin}{n:02d}" for n in range(1, 7 + (basin == 2))]
            params = dict(huc=";".join(hucs), siteType="Stream", sampleMedia="Water",
                          startDateLo="09-30-1984", startDateHi="12-31-2021", mimeType="csv", zip="yes")
            profile = "Station" if variable == "station" else "Result"
            if variable == "00300":
                params.update(pCode="00300", dataProfile="resultPhysChem")
            elif profile == "Result":
                params.update(characteristicName=WQP[variable], dataProfile="resultPhysChem")
            download(s, f"https://www.waterqualitydata.us/data/{profile}/search",
                     wqp_path(basin, variable), params=params)


def daily_series(metadata, sites):
    picks = []
    for feature in metadata:
        p = feature["properties"]
        code = p["parameter_code"]
        sid = p["monitoring_location_id"]
        if code not in USGS or not (sid in sites or (code == "00095" and sid.startswith("USGS-014"))):
            continue
        if p["computation_period_identifier"] != "Daily" or p["primary"] != "Primary":
            continue
        if p["statistic_id"] != "00003" and not (code == "00400" and p["statistic_id"] == "00008"):
            continue
        start = max(FIRST, (p["begin"] or FIRST)[:10])
        end = min(LAST, (p["end"] or LAST)[:10])
        if start <= end:
            picks.append((p["id"], (pd.Timestamp(end) - pd.Timestamp(start)).days + 1))
    return sorted(picks)


def batches(series, page_size):
    batch, days = [], 0
    for ident, length in series:
        if batch and (days + length > page_size or len(batch) == 45):
            yield batch
            batch, days = [], 0
        batch.append(ident)
        days += length
    if batch:
        yield batch


def fetch_daily(paper_sites, api_key=None, *, external_sites=None):
    """Cache approved daily values. Each request uses only the official USGS host."""
    key = api_key or os.environ.get("USGS_API_KEY")
    s = session()
    limit = 50000 if key else 10000
    last = 0.0

    def pages(collection, **params):
        nonlocal last
        params.update(f="json", limit=limit)
        url = f"https://api.waterdata.usgs.gov/ogcapi/v1/collections/{collection}/items"
        while url:
            if urlparse(url).hostname != "api.waterdata.usgs.gov" or urlparse(url).scheme != "https":
                raise ValueError("Unexpected pagination link")
            time.sleep(max(0, last + (3.7 if key else 3.8) - time.monotonic()))
            last = time.monotonic()
            r = s.get(url, params=params, timeout=(30, 180),
                      headers={"X-Api-Key": key} if key else {}, allow_redirects=False)
            r.raise_for_status()
            body = r.json()
            yield from body["features"]
            url = next((x["href"] for x in body["links"] if x["rel"] == "next"), None)
            params = None

    cache = RAW / "series.json"
    if not cache.exists():
        features = list(pages("time-series-metadata", bbox="-76.45,38.7,-74.33,42.53",
                              parameter_code="00095,00010,00060,00300,00400"))
        cache.write_text(json.dumps({"features": features}))
    meta = json.loads(cache.read_text())["features"]
    sites = {"USGS-" + k for k in paper_sites if k.isdigit()}
    for basin in (1, 2):
        sites.update(pd.read_csv(wqp_path(basin, "sc"), usecols=["MonitoringLocationIdentifier"])
                     .MonitoringLocationIdentifier)
    sites.update(f["properties"]["monitoring_location_id"] for f in meta
                 if f["properties"]["parameter_code"] == "00095"
                 and f["properties"]["monitoring_location_id"].startswith("USGS-014"))
    if external_sites is None:
        selected = daily_series(meta, sites)
    else:
        # Independent gauges are allowed to contribute non-target variables only.
        sensors = [f for f in meta if f["properties"]["parameter_code"] != "00095"]
        selected = daily_series(sensors, {"USGS-" + k for k in external_sites})
    jobs = list(batches(selected, 47000))
    folder = RAW / "daily"
    folder.mkdir(parents=True, exist_ok=True)
    paths = []
    cols = ["monitoring_location_id", "parameter_code", "statistic_id", "time", "value",
            "unit_of_measure", "time_series_id", "qualifier"]
    for i, ids in enumerate(jobs, 1):
        batch = ",".join(ids)
        path = folder / (hashlib.sha256(batch.encode()).hexdigest()[:20] + ".csv.gz")
        paths.append(path)
        if path.exists():
            continue
        rows = []
        for feature in pages("daily", time_series_id=batch, time=f"{FIRST}/{LAST}"):
            p = feature["properties"]
            if p["time_series_id"] not in ids or not FIRST <= p["time"] <= LAST:
                raise ValueError("Unexpected USGS daily row")
            if p["approval_status"] == "Approved":
                rows.append([p[c] for c in cols])
        tmp = path.with_suffix(".part")
        pd.DataFrame(rows, columns=cols).to_csv(tmp, index=False, compression="gzip")
        tmp.replace(path)
        print(f"Daily observations {i}/{len(jobs)}: {len(rows):,} approved", flush=True)
    return paths


def fetch_locations(all_gauges=False):
    """Get stream type and location for the USGS daily series."""
    cache = RAW / ("gauge_roster.json" if all_gauges else "stream_sites.json")
    if cache.exists():
        return json.loads(cache.read_text())
    meta = json.loads((RAW / "series.json").read_text())["features"]
    candidates = [f["properties"] for f in meta
                  if f["properties"]["monitoring_location_id"].startswith("USGS-014")]
    if all_gauges:
        selected = dict(daily_series(meta, {p["monitoring_location_id"] for p in candidates}))
        ids = sorted({p["monitoring_location_id"] for p in candidates if p["id"] in selected})
    else:
        ids = sorted({p["monitoring_location_id"] for p in candidates
                      if p["parameter_code"] == "00095" and p["statistic_id"] == "00003"})
    features = []
    s = session()
    for i in range(0, len(ids), 80):
        if i:
            time.sleep(3.8)
        params = dict(f="json", limit=200, id=",".join(ids[i:i+80]))
        r = s.get("https://api.waterdata.usgs.gov/ogcapi/v1/collections/monitoring-locations/items",
                  params=params, timeout=90)
        r.raise_for_status()
        rows = r.json()["features"]
        if not rows or any(row["id"] not in ids[i:i+80] for row in rows):
            raise ValueError("USGS station lookup returned unexpected IDs")
        features.extend(rows)
    cache.write_text(json.dumps(features))
    return features


# Watershed-scale attributes, requested by NHDPlus COMID. These are independent
# of all conductance observations, including those used for model selection.
METRICS = ("elev", "pctimp2019", "s", "cao", "pctcrop2019", "rddens", "wwtpalldens",
           "damdens", "bfi", "pctcarbresid", "clay", "runoff", "huden2010",
           "pctdecid2019", "pcthay2019", "perm", "pctconif2019", "pctmxfst2019")


def streamcat(comids, used_files=None):
    ids = sorted(set(map(int, comids)))
    folder = RAW / "streamcat"
    folder.mkdir(parents=True, exist_ok=True)
    s = session()
    rows = []
    for i in range(0, len(ids), 65):
        batch = ids[i:i + 65]
        params = dict(comid=",".join(map(str, batch)), name=",".join(METRICS), aoi="ws")
        cache_key = hashlib.sha256(json.dumps(params).encode()).hexdigest()[:20]
        path = folder / f"{cache_key}.json"
        if used_files is not None:
            used_files.append(path)
        if not path.exists():
            r = s.get("https://api.epa.gov/StreamCat/streams/metrics", params=params, timeout=90)
            r.raise_for_status()
            items = r.json()["items"]
            if not items or not {row["comid"] for row in items} <= set(batch):
                raise ValueError("Unexpected EPA StreamCat response")
            path.write_text(json.dumps(items))
            time.sleep(0.4)
        rows.extend(json.loads(path.read_text()))
    return pd.DataFrame(rows).set_index("comid")[[m + "ws" for m in METRICS]].reindex(ids)

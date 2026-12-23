"""Match other variables to the sites that actually contributed each SC observation."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .sources import USGS, WQP, fetch_locations, wqp_path

SENSORS = ["temperature", "ph", "oxygen", "discharge"]
KEY = ["site", "date"]
UNITS = {"sc": "uS/cm", "temperature": "degC", "ph": "pH Units",
         "oxygen": "mg/l", "discharge": "ft^3/s"}


def site_key(series):
    return series.str.strip().str.upper().str.removeprefix("USGS-")


def alias(series):
    # Some agencies changed their WQP organization code. Never count these as new.
    return site_key(series).str.replace("_WQX-", "-", regex=False)


def clean_samples(frame, variable):
    """Screen routine stream samples. No sample blanks, percentages or censored values."""
    df = frame.loc[
        frame.ActivityTypeCode.isin(["Sample-Routine", "Sample", "Field Msr/Obs",
                                     "Field Msr/Obs-Portable Data Logger"])
        & frame.ActivityMediaName.eq("Water")
        & frame.ResultStatusIdentifier.isin(["Final", "Accepted", "Historical"])
        & frame.ResultValueTypeName.eq("Actual")
        & frame.ResultDetectionConditionText.isna()
        & ~frame.MeasureQualifierCode.fillna("").str.contains(r"(?:^|[-, ])R(?:$|[-, ])")
    ].copy()
    unit = df["ResultMeasure/MeasureUnitCode"].fillna("")
    value = pd.to_numeric(df.ResultMeasureValue, errors="coerce")
    if variable == "sc":
        # Exclude ambiguous mS/cm records, some of which are in the thousands.
        value = value.where(unit.isin(["uS/cm @25C", "uS/cm", "umho/cm"]) & value.gt(0))
    elif variable == "temperature":
        value = value.where(unit.isin(["deg C", "deg F"]))
        value = value.mask(unit.eq("deg F"), (value - 32) / 1.8)
        value = value.where(value.between(-2, 45))
    elif variable == "ph":
        value = value.where(unit.isin(["std units", ""]) & value.between(0, 14))
    elif variable == "oxygen":
        value = value.where(unit.str.lower().eq("mg/l") & value.between(0, 30))
    else:
        raise ValueError(variable)
    return pd.DataFrame(dict(site=site_key(df.MonitoringLocationIdentifier),
                             date=df.ActivityStartDate, variable=variable, value=value)).dropna()


def samples():
    cols = ["MonitoringLocationIdentifier", "ActivityStartDate", "ActivityTypeCode",
            "ActivityMediaName", "ResultMeasureValue", "ResultMeasure/MeasureUnitCode",
            "ResultStatusIdentifier", "ResultDetectionConditionText", "ResultValueTypeName",
            "MeasureQualifierCode", "ResultIdentifier"]
    parts = []
    for variable in WQP:
        keys = [variable, "00300"] if variable == "oxygen" else [variable]
        frame = pd.concat([pd.read_csv(wqp_path(b, k), usecols=cols, dtype=str)
                           for k in keys for b in (1, 2)], ignore_index=True)
        parts.append(clean_samples(frame.drop_duplicates("ResultIdentifier"), variable))
    return pd.concat(parts).groupby([*KEY, "variable"]).value.mean().unstack()


def daily_values(paths, sites):
    # Retain only dates at potentially relevant sites. API queries are already
    # limited to approved, primary daily means (pH also has daily medians).
    parts = []
    for path in paths:
        df = pd.read_csv(path, dtype=str)
        df["site"] = site_key(df.monitoring_location_id)
        df = df.loc[df.site.isin(sites)].copy()
        df["variable"] = df.parameter_code.map(USGS)
        if not df.unit_of_measure.eq(df.variable.map(UNITS)).all():
            raise ValueError(f"Unexpected USGS units in {path}")
        df["value"] = pd.to_numeric(df.value, errors="coerce")
        df = df.loc[np.isfinite(df.value) & ~df.qualifier.fillna("").str.contains("REJECTED")]
        limits = {"temperature": (-2, 45), "oxygen": (0, 30), "ph": (0, 14),
                  "discharge": (0, np.inf), "sc": (0, np.inf)}
        for key, bounds in limits.items():
            df = df.loc[~df.variable.eq(key) | df.value.between(*bounds)]
        df = df.loc[~df.variable.eq("sc") | df.value.gt(0)]
        parts.append(df.rename(columns={"time": "date"})[[*KEY, "variable", "statistic_id", "value"]])
    values = pd.concat(parts, ignore_index=True)
    by = [*KEY, "variable"]
    if values.empty:
        raise ValueError("No approved USGS daily observations")
    # Multiple sublocations with a daily mean receive one vote per site.
    means = values.groupby([*by, "statistic_id"]).value.mean()
    return means.groupby(level=by).first().unstack()


def locations(all_gauges=False):
    wqp = pd.concat([pd.read_csv(wqp_path(i, "station"), dtype=str) for i in (1, 2)])
    wqp = wqp.loc[wqp.MonitoringLocationTypeName.isin(["Stream", "River/Stream",
                                                      "River/Stream Perennial"])]
    wqp = pd.DataFrame(dict(site=site_key(wqp.MonitoringLocationIdentifier),
                            name=wqp.MonitoringLocationName,
                            lat=pd.to_numeric(wqp.LatitudeMeasure, errors="coerce"),
                            lon=pd.to_numeric(wqp.LongitudeMeasure, errors="coerce"),
                            datum=wqp.HorizontalCoordinateReferenceSystemDatumName))
    nwis = []
    for f in fetch_locations(all_gauges):
        p = f["properties"]
        if (p["site_type_code"] == "ST" and (p.get("hydrologic_unit_code") or "").startswith("0204")
                and f.get("geometry")):
            x, y = f["geometry"]["coordinates"][:2]
            nwis.append(dict(site=f["id"].removeprefix("USGS-"), name=p["monitoring_location_name"],
                             lon=x, lat=y, datum="WGS84"))
    return pd.concat([pd.DataFrame(nwis), wqp], ignore_index=True).drop_duplicates("site")


def add_sensors(observations, readings):
    """Average only same-day sensor values at listed contributors, never nearby gauges."""
    idx = observations.reset_index(drop=True)
    long = idx[["date", "sites"]].assign(site=idx.sites.str.split(",")).explode("site")
    long["site"] = site_key(long.site)
    paired = long.join(readings[SENSORS], on=KEY, validate="many_to_one")
    return idx.join(paired.groupby(level=0)[SENSORS].mean())


def new_observations(readings, accepted):
    rows = readings.dropna(subset=["sc"]).reset_index().merge(
        accepted[["site", "node", "group"]], on="site", validate="many_to_one")
    rows = rows.sort_values(["node", "date", "site"])
    return rows.groupby(["node", "group", "date"], as_index=False).agg(
        sc=("sc", "mean"), sites=("site", ",".join),
        **{k: (k, "mean") for k in SENSORS}).assign(partition="added")


def inventory(records, daily, discrete):
    """Count records at each contributing ID, distinguishing gauges from samples.

    For paper SC these are independent matches to the released site/date list.
    The published response itself is never reconstructed from these matches.
    """
    cols = ["partition", "node", "date"]
    ids = records[cols].assign(site=records.sites.str.split(",")).explode("site")
    ids["site"] = site_key(ids.site)
    paired = ids.join(daily, on=KEY, validate="many_to_one")
    found = ids.join(discrete, on=KEY, validate="many_to_one")
    counts = ids[["partition", "node", "site"]].copy()
    for k in ("sc", *SENSORS):
        counts[k + "_daily"] = paired[k].notna()
        if k in discrete:
            counts[k + "_sample"] = paired[k].isna() & found[k].notna()
    return counts.groupby(["partition", "node", "site"], as_index=False).sum()

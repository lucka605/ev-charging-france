"""PW2 / 04 — EV charging infrastructure in France.
Run with: python -m streamlit run app.py
"""
import csv
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

POP = "https://geo.api.gouv.fr/communes"
IRVE = "https://transport.data.gouv.fr/resources/84013/download"
SOURCE = "https://transport.data.gouv.fr/resources/84013"
COLS = ["code_insee_commune", "id_station_itinerance", "id_pdc_itinerance",
        "nom_station", "puissance_nominale", "consolidated_longitude",
        "consolidated_latitude", "deduplication_status"]


def read_points(path):
    # Detect only the separator. Use the fast C reader for the full national CSV.
    with open(path, encoding="utf-8-sig") as file:
        sep = csv.Sniffer().sniff(file.readline(), delimiters=";,\t").delimiter
    return pd.read_csv(path, sep=sep, encoding="utf-8-sig", dtype="string",
                       usecols=COLS, keep_default_na=False)


def download():
    import requests
    params = {"fields": "nom,code,population,codeDepartement", "format": "json"}
    response = requests.get(POP, params=params, timeout=60)
    response.raise_for_status()
    cities = pd.DataFrame(response.json())
    with TemporaryDirectory() as temp:
        path = Path(temp) / "irve.csv"
        with requests.get(IRVE, stream=True, timeout=(15, 180)) as response:
            response.raise_for_status()
            with path.open("wb") as file:
                for block in response.iter_content(1024 * 1024):
                    file.write(block)
        points = read_points(path)
    return cities, points


def clean_codes(series):
    codes = series.astype("string").str.strip().str.upper()
    codes = codes.where(codes.str.fullmatch(r"[0-9]{4,5}|2[AB][0-9]{3}", na=False))
    return codes.str.zfill(5)


def prepare(cities, raw):
    cities = cities[["code", "nom", "population", "codeDepartement"]].copy()
    cities["code"] = clean_codes(cities["code"])
    if cities.code.isna().any() or cities.code.duplicated().any():
        raise ValueError("Invalid or duplicate municipality codes in population data.")
    cities["population"] = pd.to_numeric(cities.population, errors="coerce")
    points = raw.rename(columns={"code_insee_commune": "code",
                                 "id_station_itinerance": "station",
                                 "id_pdc_itinerance": "point",
                                 "consolidated_longitude": "lon",
                                 "consolidated_latitude": "lat",
                                 "puissance_nominale": "kW"}).copy()
    if points.empty:
        raise ValueError("Empty IRVE file.")
    original = points.code.astype("string").fillna("")
    blank = original.str.strip().eq("")
    points["code"] = clean_codes(original)
    # Convert municipal arrondissement codes to parent municipality codes.
    for start, end, parent in [(75101, 75120, "75056"), (69381, 69389, "69123"),
                               (13201, 13216, "13055")]:
        mask = points.code.isin([str(n) for n in range(start, end + 1)])
        points.loc[mask, "code"] = parent

    for key in ["station", "point"]:
        val = points[key].astype("string").str.strip().str.upper()
        points[key] = val.mask(val.isin(["", "NON CONCERNE", "NON CONCERNÉ",
                                         "N/A", "NULL", "INCONNU", "NAN"]))
    for col in ["lat", "lon", "kW"]:
        s = points[col].astype("string").str.replace(",", ".", regex=False)
        points[col] = pd.to_numeric(s, errors="coerce").astype(float)
    gps = (points.lat.between(-90, 90) & points.lon.between(-180, 180)
           & ~((points.lat == 0) & (points.lon == 0)))
    points.loc[~gps, ["lat", "lon"]] = float("nan")
    matched = points.code.isin(cities.code)
    audit = {"Source rows": len(points), "Unmatched rows": int((~matched).sum()),
             "Missing point IDs": int(points.point.isna().sum()),
             "Repeated non-empty point IDs (extra rows)": int(points.point.dropna().duplicated().sum()),
             "Unusable coordinates": int((~gps).sum())}
    invalid = points.code.isna() & ~blank
    unknown = ~matched & points.code.notna()
    audit.update({
        "Matched rows": int(matched.sum()),
        "Blank municipality codes": int(blank.sum()),
        "Invalid nonblank codes": int(invalid.sum()),
        "Codes absent from municipality list (rows)": int(unknown.sum()),
    })
    reasons = pd.Series("Unknown code", index=points.index)
    reasons.loc[blank] = "Blank"
    reasons.loc[invalid] = "Invalid format"
    issues = pd.DataFrame({
        "Reason": reasons[~matched],
        "Raw INSEE code": original[~matched].map(repr),
    })
    audit["examples"] = (issues.groupby(["Reason", "Raw INSEE code"])
                         .size().reset_index(name="Rows")
                         .sort_values("Rows", ascending=False))
    points = points.loc[matched].copy()
    if points.empty:
        raise ValueError("No INSEE codes matched. Check the source files.")
    # Consolidated, deduplicated IRVE source: one row per reported point.
    # Never sum nbre_pdc, which is a station-level quantity repeated across rows.
    totals = points.groupby("code").agg(points=("code", "size"),
                                       stations=("station", "nunique"))
    summary = cities.merge(totals, how="left", on="code", validate="one_to_one")
    for col in ["points", "stations"]:
        summary[col] = summary[col].fillna(0).astype(int)
    summary["per_10k"] = summary.points * 10000 / summary.population.where(summary.population > 0)
    if summary.points.sum() != len(points):
        raise ValueError("The join changed the number of matched points.")
    return summary, points, audit


def main():
    import streamlit as st
    import plotly.express as px

    st.set_page_config(page_title="EV charging in France", page_icon="⚡", layout="wide")

    @st.cache_data(ttl=86400, show_spinner=False)
    def load():
        cities, raw = download()
        return (*prepare(cities, raw), datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"))

    st.title("EV charging in France")
    st.write("Explore reported charging points and compare municipalities per 10,000 residents.")
    if st.sidebar.button("Refresh source data"):
        load.clear()
    try:
        with st.spinner("Loading population and national IRVE data…"):
            cities, points, audit, timestamp = load()
    except Exception as error:
        st.error(f"Could not load the data. Check your connection and source availability. {error}")
        return

    st.sidebar.caption(f"Retrieved {timestamp}")
    departments = sorted(cities.codeDepartement.dropna().unique())
    dep = st.sidebar.selectbox("Department code", ["All"] + departments)
    area = cities if dep == "All" else cities[cities.codeDepartement == dep]
    table = area.sort_values(["nom", "code"]).set_index("code", drop=False)
    labels = {row.code: f"{row.nom} ({row.code})" for row in table.itertuples()}
    codes = list(labels)
    default = "42218" if "42218" in codes else table.points.idxmax()
    selected = st.sidebar.selectbox("Municipality", codes, index=codes.index(default),
                                    format_func=labels.get)
    city = table.loc[selected]
    local = points[points.code == selected]
    st.header(labels[selected])
    a, b, c, d = st.columns(4)
    a.metric("Residents", f"{city.population:,.0f}" if pd.notna(city.population) else "N/A")
    b.metric("Reported points", int(city.points))
    c.metric("Known station IDs", int(city.stations))
    d.metric("Points / 10,000", f"{city.per_10k:.2f}" if pd.notna(city.per_10k) else "N/A")
    st.caption("A zero means no matched records. This indicator measures supply per resident, "
               "not travel time, live availability or guaranteed access.")

    map_tab, compare, quality = st.tabs(["Map", "Compare cities", "Data quality"])
    with map_tab:
        mapped = local.dropna(subset=["lat", "lon"])
        if mapped.empty:
            st.info("No mapped points for this municipality.")
        else:
            sites = mapped.groupby(["lat", "lon"], as_index=False).agg(
                points=("code", "size"), station_name=("nom_station", "first"),
                peak_kW=("kW", "max"))
            st.caption(f"{len(mapped)} of {len(local)} points mapped. Bubbles group identical coordinates.")
            fig = px.scatter_map(sites, lat="lat", lon="lon", size="points",
                                 hover_name="station_name", hover_data=["points", "peak_kW"],
                                 center={"lat": float(sites.lat.median()),
                                         "lon": float(sites.lon.median())},
                                 zoom=11, map_style="open-street-map", height=470,
                                 color_discrete_sequence=["#00796b"])
            fig.update_layout(margin=dict(l=0, r=0, t=0, b=0))
            st.plotly_chart(fig, width="stretch")
        st.dataframe(local[["nom_station", "station", "point", "kW", "lat", "lon"]],
                     hide_index=True, width="stretch")
    with compare:
        minimum = st.number_input("Minimum population for ranking", 0, value=10000, step=1000)
        ranking = area[area.population >= minimum].dropna(subset=["per_10k"])
        top = ranking.nlargest(15, "per_10k").sort_values("per_10k").copy()
        if top.empty:
            st.info("Lower the population threshold to show municipalities.")
        else:
            top["City"] = top.code.map(labels)
            fig = px.bar(top, x="per_10k", y="City", orientation="h",
                         labels={"per_10k": "Points per 10,000 residents"},
                         hover_data=["population", "points"], height=520,
                         color_discrete_sequence=["#00796b"])
            st.plotly_chart(fig, width="stretch")
        st.download_button("Download all municipalities in selected area",
                           area.to_csv(index=False).encode("utf-8-sig"), "ev_charging.csv", "text/csv")
    with quality:
        st.subheader("National checks")
        examples = audit["examples"]
        st.metric("National match rate", f"{len(points) / audit['Source rows']:.2%}")
        st.json({k: v for k, v in audit.items() if k != "examples"})
        if not examples.empty:
            st.warning("Unmatched rows are excluded. Municipal counts and rankings may be incomplete.")
            st.write("Unmatched municipality codes before cleaning")
            st.caption("An empty string appears as ''. Counts are national.")
            st.dataframe(examples, hide_index=True, width="stretch")
            st.download_button("Download unmatched code counts",
                               examples.to_csv(index=False).encode("utf-8-sig"),
                               "unmatched_codes.csv", "text/csv")
        st.write("Municipalities without a positive population:", int((~(cities.population > 0)).sum()))
        st.write("Deduplication labels in matched records")
        st.dataframe(points.deduplication_status.value_counts(dropna=False).rename("Rows").reset_index())
        st.write("Each row in the consolidated static file counts once. Repeated IDs are flagged, "
                 "not dropped automatically. Station counts exclude missing identifiers. "
                 "Paris, Lyon and Marseille arrondissement codes are grouped under their parent city. "
                 "Unmatched records are excluded. Missing or zero populations have no ratio.")
    st.markdown(f"Sources: [National IRVE data]({SOURCE}) · [API Découpage administratif]({POP}) "
                "· Map © OpenStreetMap contributors")


if __name__ == "__main__":
    main()

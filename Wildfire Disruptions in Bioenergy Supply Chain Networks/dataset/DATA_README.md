# Dataset

Everything the course code reads. Paths are fixed in the code, so keep the folder names.

## `network/` — the Texas bioethanol network instance

| File | Rows | Columns | Meaning |
|---|---|---|---|
| `TX_suppliers.csv` | 254 counties | county (FIPS), supply | Biomass available in each Texas county (Mg/yr) |
| `TX_hubs.csv` | 33 | hub, latitude, longitude, invest, capacity | Candidate collection hubs |
| `TX_plants.csv` | 167 | plant, latitude, longitude, tech, invest, capacity, yield | Candidate biorefineries (capacity in gal/yr; yield 232 gal/Mg) |
| `TX_roads.csv` | 8,382 | county, hub, distance, cost | Truck corridors county → hub ($/Mg) |
| `TX_railroads.csv` | 5,511 | hub, plant, distance, cost, loading, capacity | Rail corridors hub → plant |
| `TX_network.csv` | 1 | counties, hubs, plants, techs, demand | Ethanol demand (gal/yr) |

## `gis/` — preprocessed spatial inputs

Built by the project's GIS steps from the public sources listed below.

| File | Used for |
|---|---|
| `county_hops.csv` | Hop distance between every pair of Texas counties (county adjacency graph); defines the hop-balls A_δ(i) |
| `tx_counties.gpkg` | Texas county polygons and areas Ar_i (km²) |
| `loss_alpha_counties.csv` | County loss fraction α_i (column `alpha`: historical burned share from MTBS) |
| `calibration.json` | Severity budgets Γ_L, Γ_M, Γ_H = 52 / 150 / 349 km² (50th / 75th / 90th percentile over 273 MTBS fire events, 1984–2026) |
| `fire_events_monthly.csv` | The 273 historical fire events as county footprints |
| `facility_host_counties.csv` | County hosting each candidate hub and plant |
| `truck_routes.csv`, `rail_routes.csv` | Counties each corridor passes through (`enroute_counties`): a corridor is cut if one of them burns |
| `facility_whp.csv` | Facility loss fractions (USFS Wildfire Hazard Potential near each site) |
| `external_fire_exposure.csv` | Fire exposure of out-of-state biomass suppliers |

## `external/` — public source files read directly by the code

| File | Source | Used for |
|---|---|---|
| `census_counties/cb_2025_us_county_500k/` | U.S. Census Bureau, 2025 cartographic boundary file | County centroids (external supplier locations, truck-cost fit) |
| `census_county_adjacency/county_adjacency2025.txt` | U.S. Census Bureau, county adjacency file 2025 | Which Texas counties lie on each neighboring state line |
| `billion_ton_2023/bt23_agriculture_all_scenarios.csv` | ORNL 2023 Billion-Ton Report, agriculture scenarios — **Texas rows only** (the code uses only Texas) | Texas farm-gate biomass price |
| `derived/bt23_external_biomass_by_county.csv` | Derived from the same Billion-Ton data | Biomass in neighboring states by county and price tier (external suppliers) |

## `footprint_library/` — enumerated wildfire footprints

Output of `code/robust/build_library.py`: every maximal footprint of the spatial set U(Γ, δ) for the three
course cases, used by route E (exact enumeration).

| Case | Γ (km²) | δ | Maximal footprints |
|---|---|---|---|
| `GL_d0_p1` | 52 | 0 | 239 |
| `GM_d1_p1` | 150 | 1 | 112 |
| `GH_d1_p1` | 349 | 1 | 227 |

`.npz`: county membership of each footprint (bit-packed); `.csv`: one row per footprint (counties, severity,
hubs and plants hit, corridors cut). `library_summary.csv` also lists the cases outside the course scope.

## Original data sources

- MTBS burned area boundaries, USGS and USDA Forest Service (Eidenshink et al., 2007), https://www.mtbs.gov
- USFS Wildfire Hazard Potential 2023 (Dillon, 2023)
- U.S. Census Bureau TIGER/Line cartographic boundaries and county adjacency, 2025
- BTS North American Rail Network lines; Census TIGER roads (corridor routing)
- ORNL 2023 Billion-Ton Report (Langholtz, 2024)

"""IE 5340 project: bioenergy supply chain design under wildfire (two-stage robust optimization)
Md Mahbubul Kabir Nishat

    min_x [ design cost(x) + max_u recourse cost(x, u) ]        x = design, u = burned counties

How to run:
    python ie5340_simple.py              check the saved designs and print the result tables (about 20 s)
    python ie5340_simple.py ccg          short C&CG run, medium severity, 3 iterations (about 3 min)
    python ie5340_simple.py duality      dual MILP (route D) against enumeration (route E) (about 6 min)
    python ie5340_simple.py full         the whole experiment (about 27 h), saved in results_simple/
"""
import json
import pickle
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import geopandas as gpd
import gurobipy as gp
import numpy as np
import pandas as pd
from gurobipy import GRB
from scipy.sparse import block_diag, csr_matrix, identity, vstack

# ---------------------------------------------------------------- 1. Parameters
RATE = 0.10                          # discount rate
PRICE = 1.69 * 232                   # ethanol price, $/Mg biomass-equivalent ($1.69/gal x 232 gal/Mg)
PENALTY = 2 * PRICE                  # unmet demand, $/Mg
CONVERSION = 45.0                    # $/Mg
CONTRACT = 250_000.0                 # fixed cost of a biomass or ethanol contract, $/yr
OMEGA = 0.50                         # share of the fire loss avoided by hardening
DT_TO_MG = 0.90718                   # short dry ton to Mg
SPOT = {"L": 1.00, "M": 1.25, "H": 1.50}     # spot price factor by severity
DELTA = {"L": 0, "M": 1, "H": 1}             # fire radius in hops by severity
LEVELS = {"L": "Low", "M": "Medium", "H": "High"}

BASE = Path(__file__).resolve().parent.parent
NET, GIS, EXT = BASE / "dataset/network", BASE / "dataset/gis", BASE / "dataset/external"
SAVED, OUT = BASE / "results", BASE / "results_simple"

ENV = gp.Env(params={"OutputFlag": 0})


# ---------------------------------------------------------------- 2. Data
def annual(rate, years):
    """Capital recovery factor."""
    return rate * (1 + rate) ** years / ((1 + rate) ** years - 1)


def distance_km(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    h = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 2 * 6371.0 * np.arcsin(np.sqrt(h))


def incidence(rows, cols, shape):
    return csr_matrix((np.ones(len(rows)), (rows, cols)), shape=shape)


def external_biomass(hubs, plants, roads):
    """Out-of-state suppliers: one per state and price tier. Delivered cost = farm-gate price + truck cost."""
    g = gpd.read_file(EXT / "census_counties/cb_2025_us_county_500k/cb_2025_us_county_500k.shp",
                      columns=["GEOID"]).to_crs(5070)
    c = g.geometry.centroid
    ll = gpd.GeoSeries(c, crs=5070).to_crs(4326)
    center = pd.DataFrame({"fips": g.GEOID.astype(int), "x": c.x, "y": c.y, "lat": ll.y, "lon": ll.x})

    # truck cost per Mg as a linear function of distance, fitted on the Texas roads
    r = roads.merge(center, left_on="county", right_on="fips").merge(hubs[["hub", "latitude", "longitude"]], on="hub")
    slope, intercept = np.polyfit(distance_km(r.lat, r.lon, r.latitude, r.longitude), r.cost, 1)

    bt = pd.read_csv(EXT / "derived/bt23_external_biomass_by_county.csv").merge(center, on="fips")
    s = pd.DataFrame([{"tier": tier, "cap": t.Mg.sum(), "x": (t.x * t.Mg).sum() / t.Mg.sum(),
                       "y": (t.y * t.Mg).sum() / t.Mg.sum()}
                      for (_, tier), t in bt.groupby(["state", "price_offered_usd_per_dt"])])
    ll = gpd.GeoSeries(gpd.points_from_xy(s.x, s.y), crs=5070).to_crs(4326)
    farm = s.tier.values / DT_TO_MG

    def delivered(sites):
        km = distance_km(ll.y.values[:, None], ll.x.values[:, None], sites.latitude.values, sites.longitude.values)
        return farm[:, None] + intercept + slope * km

    return s.cap.values, farm, delivered(hubs), delivered(plants)


def load_data():
    D = SimpleNamespace()
    sup = pd.read_csv(NET / "TX_suppliers.csv").dropna(subset=["county"])
    hubs, plants, roads, rail = (pd.read_csv(NET / f"TX_{n}.csv") for n in ("hubs", "plants", "roads", "railroads"))
    D.fips, D.hub_id, D.plant_id = sup.county.astype(int).values, hubs.hub.values, plants.plant.values
    county = {f: n for n, f in enumerate(D.fips)}
    hub = {j: n for n, j in enumerate(D.hub_id)}
    plant = {k: n for n, k in enumerate(D.plant_id)}

    # capacities, demand and annual facility costs
    D.supply, D.hub_cap = sup.supply.values, hubs.capacity.values
    D.plant_cap = (plants.capacity / plants["yield"]).values
    D.demand = pd.read_csv(NET / "TX_network.csv").demand[0] / plants["yield"][0]
    D.f, D.g = annual(RATE, 20) * hubs.invest.values, annual(RATE, 30) * plants.invest.values
    D.harden_hub = annual(RATE, 10) * 0.05 * hubs.invest.values
    D.harden_plant = annual(RATE, 10) * 0.05 * plants.invest.values
    D.stock_cap = 0.25 * D.hub_cap

    # truck (county-hub) and rail (hub-plant) corridors
    D.truck_county, D.truck_hub = roads.county.map(county).values, roads.hub.map(hub).values
    D.rail_hub, D.rail_plant = rail.hub.map(hub).values, rail.plant.map(plant).values
    D.truck_cost, D.rail_cost = roads.cost.values, (rail.cost + rail.loading / rail.capacity).values
    D.truck_cap = np.minimum(D.supply[D.truck_county], D.hub_cap[D.truck_hub])
    D.rail_cap = rail.capacity.values
    nI, nJ, nK, nT, nR = len(sup), len(hubs), len(plants), len(roads), len(rail)
    D.county_truck = incidence(D.truck_county, range(nT), (nI, nT))
    D.hub_truck = incidence(D.truck_hub, range(nT), (nJ, nT))
    D.hub_rail = incidence(D.rail_hub, range(nR), (nJ, nR))
    D.plant_rail = incidence(D.rail_plant, range(nR), (nK, nR))

    # farm-gate price, stock costs, external biomass (80% by contract, 20% on the spot market)
    bt = pd.read_csv(EXT / "billion_ton_2023/bt23_agriculture_all_scenarios.csv",
                     usecols=["state_name", "scenario_name", "subclass", "price_offered", "production"])
    bt = bt[(bt.state_name == "Texas") & (bt.scenario_name == "near-term")
            & (bt.subclass == "Agricultural residues") & (bt.production > 0)]
    D.farm = (bt.price_offered * bt.production).sum() / bt.production.sum() / DT_TO_MG
    D.hold = 5.0 + RATE * D.farm
    D.release = D.farm + pd.Series(D.truck_cost).groupby(D.truck_hub).median().values + 5.0
    cap, D.ext_farm, D.ext_hub, D.ext_plant = external_biomass(hubs, plants, roads)
    D.ext_cap, D.contract_cap, D.spot_cap = cap, 0.80 * cap, (1 - 0.80) * cap
    D.reserve = 0.05 * D.ext_farm

    # wildfire: loss fractions, budgets, host counties and the counties each corridor crosses
    a = pd.read_csv(GIS / "loss_alpha_counties.csv").set_index("fips")
    D.alpha = a.alpha.reindex(D.fips).values
    area = gpd.read_file(GIS / "tx_counties.gpkg").set_index("fips").area_km2.reindex(D.fips).values
    D.burned = area * D.alpha                                         # expected burned area, km2
    D.budget = json.load(open(GIS / "calibration.json"))["Gamma_km2"]
    D.hops = pd.read_csv(GIS / "county_hops.csv", index_col=0).values
    fac = pd.read_csv(GIS / "facility_whp.csv").set_index("id")
    fac["loss"] = (fac.host_fips.map(a.alpha) * fac.window_loss / fac.host_fips.map(a.alpha_whp)).clip(upper=1.0)
    h, p = fac[fac.kind == "hub"].loc[D.hub_id], fac[fac.kind == "plant"].loc[D.plant_id]
    D.beta, D.gamma = h.loss.values, p.loss.values
    D.hub_host, D.plant_host = h.host_fips.map(county).values, p.host_fips.map(county).values

    def crossed(file):
        routes = pd.read_csv(GIS / file).enroute_counties.fillna("").str.split()
        pairs = [(n, county[int(f)]) for n, r in enumerate(routes) for f in r]
        return incidence(*zip(*pairs), (len(routes), nI))

    D.truck_path, D.rail_path = crossed("truck_routes.csv"), crossed("rail_routes.csv")
    return D


def fire_scenarios(D, U):
    """Each row of U marks the burned counties. Returns the hubs, plants and corridors hit by each fire."""
    truck, rail = (D.truck_path @ U.T).T > 0, (D.rail_path @ U.T).T > 0
    return [{"county": U[n], "hub": U[n, D.hub_host], "plant": U[n, D.plant_host], "truck": truck[n], "rail": rail[n]}
            for n in range(len(U))]


def no_fire(D):
    return fire_scenarios(D, np.zeros((1, len(D.fips)), bool))[0]


def spatial_fires(D, level):
    """All fires of the spatial set: one epicenter burns every county within DELTA hops, within the budget.
    Only the largest footprints are kept (a smaller fire inside a larger one never costs more)."""
    U = D.hops <= DELTA[level]
    U = U[U @ D.burned <= D.budget[level]]
    U = U[np.sort(np.unique(U, axis=0, return_index=True)[1])]
    inside = (U.astype(int) @ (~U).T.astype(int) == 0) & (U.sum(1)[:, None] < U.sum(1))
    return fire_scenarios(D, U[~inside.any(axis=1)])


def design_cost(D, x):
    return float(D.f @ x["y"] + D.g @ x["z"] + D.harden_hub @ x["h_hub"] + D.harden_plant @ x["h_plant"]
                 + CONTRACT * x["a"].sum() + D.reserve @ x["R"] + CONTRACT * x["b"] + 0.05 * PRICE * x["B"]
                 + D.hold * x["I"].sum())


def spot_premium(D, level):
    return D.ext_farm * (1.20 * SPOT[level] - 1)


# ---------------------------------------------------------------- 3. Recourse LP (fixed design x, fire u)
class RecourseLP:
    """min c'y  s.t.  A y <= b0 - b1*hit,  demand met.  A fire only changes the right-hand side."""

    def __init__(self, D, x, level, closure=1.0):
        self.J, self.K = J, K = np.flatnonzero(x["y"] > 0.5), np.flatnonzero(x["z"] > 0.5)      # open sites
        self.T = T = np.flatnonzero(np.isin(D.truck_hub, J))
        self.R = R = np.flatnonzero(np.isin(D.rail_hub, J) & np.isin(D.rail_plant, K))
        S = len(D.ext_farm)
        m = self.m = gp.Model(env=ENV)
        truck, rail = m.addMVar(len(T)), m.addMVar(len(R))
        ext_hub, ext_plant = m.addMVar((S, len(J))), m.addMVar((S, len(K)))
        spot, stock, buy, unmet = m.addMVar(S), m.addMVar(len(J)), m.addMVar(1), m.addMVar(1)
        inflow = D.hub_truck[J][:, T] @ truck + ext_hub.sum(axis=0)

        # (name, left side, capacity b0, share lost in a fire)
        rows = [("county", D.county_truck[:, T] @ truck, D.supply, D.alpha),
                ("hub", inflow, D.hub_cap[J], D.beta[J] * (1 - OMEGA * x["h_hub"][J])),
                ("plant", D.plant_rail[K][:, R] @ rail + ext_plant.sum(axis=0), D.plant_cap[K],
                 D.gamma[K] * (1 - OMEGA * x["h_plant"][K])),
                ("balance", D.hub_rail[J][:, R] @ rail - inflow - stock, np.zeros(len(J)), 0),
                ("contract", ext_hub.sum(axis=1) + ext_plant.sum(axis=1) - spot, x["R"], 0),
                ("spot", 1 * spot, D.spot_cap, 0),
                ("stock", 1 * stock, x["I"][J], 1),                    # stock is released only in a fire year
                ("ethanol", 1 * buy, np.array([x["B"]]), 0),
                ("truck", 1 * truck, D.truck_cap[T], closure),
                ("rail", 1 * rail, D.rail_cap[R], closure)]
        self.con = [m.addConstr(left <= cap) for _, left, cap, _ in rows]
        m.addConstr(rail.sum() + ext_plant.sum() + buy.sum() + unmet.sum() >= D.demand)
        m.setObjective((D.farm + D.truck_cost[T]) @ truck + (D.rail_cost[R] + CONVERSION) @ rail
                       + (D.ext_hub[:, J] * ext_hub).sum() + ((D.ext_plant[:, K] + CONVERSION) * ext_plant).sum()
                       + spot_premium(D, level) @ spot + D.release[J] @ stock + PRICE * buy.sum() + PENALTY * unmet.sum())
        m.update()
        self.name = np.repeat([r[0] for r in rows], [len(r[2]) for r in rows])
        self.b0 = np.concatenate([r[2] for r in rows])
        self.b1 = np.concatenate([r[2] * r[3] for r in rows])

    def solve(self, fire):
        hit = np.zeros(len(self.b0))
        for name, value in (("county", fire["county"]), ("hub", fire["hub"][self.J]), ("plant", fire["plant"][self.K]),
                            ("truck", fire["truck"][self.T]), ("rail", fire["rail"][self.R]),
                            ("stock", not fire["county"].any())):
            hit[self.name == name] = value
        b, start = self.b0 - self.b1 * hit, 0
        for con in self.con:
            con.RHS = b[start:start + con.size]
            start += con.size
        self.m.optimize()
        return self.m.ObjVal


# ---------------------------------------------------------------- 4. Worst fire for a fixed design
def route_E(lp, fires):
    """Spatial set: solve the recourse LP for every fire and take the worst."""
    cost = [lp.solve(s) for s in fires]
    return max(cost), fires[int(np.argmax(cost))]


def route_D(D, lp, level, spatial, limit=300, start=None):
    """Dual of the recourse LP and the choice of fire in one MILP. The product w = pi * u is linearized with
    McCormick constraints; pi <= PENALTY is a valid bound. Returns cost, fire, upper bound."""
    A = lp.m.getA().tocsr()
    A, a_demand, c = A[:-1], A[-1].toarray().ravel(), np.array(lp.m.getAttr("Obj"))
    cap = np.isin(lp.name, ["county", "hub", "plant", "truck", "rail"])       # rows that a fire can reduce
    active = np.flatnonzero(cap & (lp.b1 > 0))
    nI = len(D.fips)

    m = gp.Model(env=ENV)
    m.Params.MIPGap, m.Params.TimeLimit = 1e-4, limit
    pi = m.addMVar(len(lp.b0), ub=np.where(cap, PENALTY, GRB.INFINITY))
    pd_ = m.addMVar(1)
    m.addConstr(-A.T @ pi + a_demand.reshape(-1, 1) @ pd_ <= c)                # dual feasibility
    u = m.addMVar(nI, vtype=GRB.BINARY)
    truck, rail = m.addMVar(len(lp.T), ub=1.0), m.addMVar(len(lp.R), ub=1.0)
    for var, path in ((truck, D.truck_path[lp.T]), (rail, D.rail_path[lp.R])):  # corridor cut if a county burns
        arc, cty = path.nonzero()
        m.addConstr(var[arc] >= u[cty])
        m.addConstr(var <= path @ u)

    eye = identity(nI, format="csr")
    hit = block_diag((vstack((eye, eye[D.hub_host[lp.J]], eye[D.plant_host[lp.K]])),
                      identity(len(lp.T)), identity(len(lp.R)))).tocsr()
    hit = hit[(np.cumsum(cap) - 1)[active]]
    w = m.addMVar(len(active))
    m.addConstr(w <= pi[active])                                               # McCormick
    m.addConstr(w <= PENALTY * (hit[:, :nI] @ u + hit[:, nI:nI + len(lp.T)] @ truck + hit[:, nI + len(lp.T):] @ rail))

    m.addConstr(D.burned @ u <= D.budget[level])                               # severity budget
    if spatial:                                                                # one epicenter, whole hop-ball burns
        center = m.addMVar(nI, vtype=GRB.BINARY)
        ball = csr_matrix((D.hops <= DELTA[level]).astype(float))
        m.addConstr(center.sum() <= 1)
        i, k = ball.nonzero()
        m.addConstr(u[i] >= center[k])
        m.addConstr(u <= ball @ center)
    m.setObjective(-lp.b0 @ pi + lp.b1[active] @ w + D.demand * pd_.sum(), GRB.MAXIMIZE)
    if start is not None:
        u.Start = start.astype(float)
    m.optimize()
    fire = fire_scenarios(D, (u.X > 0.5).reshape(1, -1))[0]
    return lp.solve(fire), fire, m.ObjBound


def unrestricted_start(D, lp, level):
    """Good scattered fire to start route D: greedy, then add/swap moves for at most 120 s."""
    w, budget = D.burned, D.budget[level]

    def try_adding(u, candidates):
        U = np.repeat(u[None, :], len(candidates), axis=0)
        U[np.arange(len(candidates)), candidates] = True
        return U, np.array([lp.solve(s) for s in fire_scenarios(D, U)])

    u = np.zeros(len(w), bool)
    cost = lp.solve(no_fire(D))
    while True:                                                                # greedy: best cost gain per km2
        cand = np.flatnonzero(~u & (w <= budget - w @ u + 1e-9))
        if len(cand) == 0:
            break
        U, val = try_adding(u, cand)
        k = int(((val - cost) / np.maximum(w[cand], 1e-9)).argmax())
        if val[k] <= cost + 1e-6:
            break
        u, cost = U[k], val[k]

    t0, improved = time.time(), True
    while improved and time.time() - t0 < 120:                                 # add one county or swap one
        improved = False
        for out in [None, *np.flatnonzero(u)]:
            base = u.copy()
            if out is not None:
                base[out] = False
            cand = np.flatnonzero(~u & (w <= budget - w @ u + (w[out] if out is not None else 0) + 1e-9))
            if len(cand) == 0 or time.time() - t0 >= 120:
                continue
            U, val = try_adding(base, cand)
            k = int(val.argmax())
            if val[k] > cost * (1 + 1e-9) + 1e-6:
                u, cost, improved = U[k], val[k], True
                break
    return u, cost


def worst_fire(D, x, level, fires=None, limit=300):
    """Worst recourse cost of design x: over the list 'fires' (spatial set) or the unrestricted set (fires=None).
    Returns cost, fire, proven upper bound."""
    lp = RecourseLP(D, x, level)
    if fires is not None:
        cost, fire = route_E(lp, fires)
        return cost, fire, cost
    u, start_cost = unrestricted_start(D, lp, level)
    cost, fire, bound = route_D(D, lp, level, spatial=False, limit=limit, start=u)
    if start_cost > cost:
        cost, fire = start_cost, fire_scenarios(D, u[None, :])[0]
    return cost, fire, max(bound, cost)


# ---------------------------------------------------------------- 5. Master problem
class Master:
    """Design variables plus one copy of the operations for every fire found so far."""

    def __init__(self, D, level):
        self.D, self.level, self.fires, self.found = D, level, [], {}
        nJ, nK, nS = len(D.hub_cap), len(D.plant_cap), len(D.ext_farm)
        m = self.m = gp.Model(env=ENV)
        m.Params.MIPFocus = 2
        y, z = m.addMVar(nJ, vtype=GRB.BINARY), m.addMVar(nK, vtype=GRB.BINARY)               # open hub, build plant
        h_hub, h_plant = m.addMVar(nJ, vtype=GRB.BINARY), m.addMVar(nK, vtype=GRB.BINARY)     # harden
        a, R = m.addMVar(nS, vtype=GRB.BINARY), m.addMVar(nS)                                 # biomass contracts
        b, B = m.addVar(vtype=GRB.BINARY), m.addVar()                                         # ethanol contract
        stock = m.addMVar(nJ)
        self.W = m.addVar()                                                                   # worst recourse cost
        self.n = m.addVar(ub=nK)                                                              # number of plants
        self.x = {"y": y, "z": z, "h_hub": h_hub, "h_plant": h_plant, "a": a, "R": R, "b": b, "B": B, "I": stock}
        m.addConstr(z.sum() == self.n)
        m.addConstr(h_hub <= y)
        m.addConstr(h_plant <= z)
        m.addConstr(R <= D.contract_cap * a)
        m.addConstr(B <= D.demand * b)
        m.addConstr(stock <= D.stock_cap * y)
        m.setObjective(D.f @ y + D.g @ z + D.harden_hub @ h_hub + D.harden_plant @ h_plant + CONTRACT * a.sum()
                       + D.reserve @ R + CONTRACT * b + 0.05 * PRICE * B + D.hold * stock.sum() + self.W)

    def add_fire(self, fire):
        D, m, x = self.D, self.m, self.x
        nJ, nK, nS = len(D.hub_cap), len(D.plant_cap), len(D.ext_farm)
        T, R = np.flatnonzero(~fire["truck"]), np.flatnonzero(~fire["rail"])                  # corridors still open
        truck, rail = m.addMVar(len(T)), m.addMVar(len(R))
        ext_hub, ext_plant = m.addMVar((nS, nJ)), m.addMVar((nS, nK))
        spot, stock = m.addMVar(nS, ub=D.spot_cap), m.addMVar(nJ)
        buy, unmet = m.addVar(), m.addVar()
        inflow = D.hub_truck[:, T] @ truck + ext_hub.sum(axis=0)
        hub_loss, plant_loss = D.beta * fire["hub"], D.gamma * fire["plant"]

        m.addConstr(D.county_truck[:, T] @ truck <= D.supply * (1 - D.alpha * fire["county"]))
        m.addConstr(inflow <= D.hub_cap * (1 - hub_loss) * x["y"] + D.hub_cap * hub_loss * OMEGA * x["h_hub"])
        m.addConstr(D.plant_rail[:, R] @ rail + ext_plant.sum(axis=0)
                    <= D.plant_cap * (1 - plant_loss) * x["z"] + D.plant_cap * plant_loss * OMEGA * x["h_plant"])
        m.addConstr(D.hub_rail[:, R] @ rail <= inflow + stock)
        m.addConstr(stock <= float(fire["county"].any()) * x["I"])
        m.addConstr(rail <= D.rail_cap[R])
        m.addConstr(ext_hub.sum(axis=1) + ext_plant.sum(axis=1) <= x["R"] + spot)
        m.addConstr(buy <= x["B"])
        m.addConstr(rail.sum() + ext_plant.sum() + buy + unmet >= D.demand)

        # valid inequalities: flow only through open facilities (tighter LP bound)
        j, k = D.rail_hub[R], D.rail_plant[R]
        rail_max = np.minimum(D.rail_cap[R], np.minimum(D.plant_cap[k], (D.hub_cap + D.stock_cap)[j]))
        m.addConstr(truck <= D.truck_cap[T] * x["y"][D.truck_hub[T]])
        m.addConstr(rail <= rail_max * x["z"][k])
        m.addConstr(rail <= rail_max * x["y"][j])
        m.addConstr(ext_hub <= np.minimum(D.ext_cap[:, None], D.hub_cap) * x["y"][None, :])
        m.addConstr(ext_plant <= np.minimum(D.ext_cap[:, None], D.plant_cap) * x["z"][None, :])

        m.addConstr(self.W >= (D.farm + D.truck_cost[T]) @ truck + (D.rail_cost[R] + CONVERSION) @ rail
                    + (D.ext_hub * ext_hub).sum() + ((D.ext_plant + CONVERSION) * ext_plant).sum()
                    + spot_premium(D, self.level) @ spot + D.release @ stock + PRICE * buy + PENALTY * unmet)
        self.fires.append(fire)

    def solve(self, incumbent=None, gap=1e-3, limit=300):
        """Solve with the number of plants fixed at n, starting at the LP optimum and moving down and up.
        A direction stops when the LP bound for n is no better than the best design. Returns design, cost, bound."""
        best_x, best = incumbent if incumbent else (None, np.inf)
        if best_x:
            self.found.setdefault(round(best_x["z"].sum()), best_x)
        m, nK = self.m, len(self.D.plant_cap)
        m.update()
        lp = m.relax()
        lp.Params.TimeLimit = 600
        n_lp, cache = lp.getVars()[self.n.index], {}

        def lp_bound(n_min, n_max):
            if (n_min, n_max) not in cache:
                n_lp.LB, n_lp.UB = n_min, n_max
                lp.optimize()
                if lp.Status != GRB.OPTIMAL:                                   # retry with the barrier method
                    lp.reset()
                    lp.Params.Method = 2
                    lp.optimize()
                    lp.Params.Method = -1
                cache[n_min, n_max] = lp.ObjVal if lp.Status == GRB.OPTIMAL else -np.inf
            return cache[n_min, n_max]

        lp_bound(0, nK)
        middle = int(n_lp.X)
        lower, front = np.inf, {-1: middle, +1: middle + 1}
        while front:
            step = min(front, key=lambda s: lp_bound(front[s], front[s]))
            n, bound = front[step], lp_bound(front[step], front[step])
            if bound >= best * (1 - 1e-9):
                lower = min(lower, bound)
                del front[step]
                continue
            self.n.LB = self.n.UB = n
            m.Params.MIPGap, m.Params.TimeLimit = gap, limit
            start = self.found.get(n)
            for key, var in self.x.items():
                var.Start = start[key] if start else GRB.UNDEFINED
            m.optimize()
            if m.SolCount:
                bound = max(m.ObjBound, bound)
                self.found[n] = {k: v.X if k in "RBI" else np.round(v.X) for k, v in self.x.items()}
                if m.ObjVal < best:
                    best, best_x = m.ObjVal, self.found[n]
            lower = min(lower, bound)
            front[step] = n + step
            if not 0 <= n + step <= nK:
                del front[step]
        self.n.LB, self.n.UB = 0, nK
        return best_x, best, min(lower, best)


# ---------------------------------------------------------------- 6. Column-and-constraint generation
def ccg(D, level, fires=None, max_iter=40, limit=300, polish=True, hours=6):
    """fires = list of spatial fires, or None for the unrestricted set. Stops at a 0.5% gap, at the time limit,
    or when the same fire comes back (after one longer master solve, 'polish')."""
    master = Master(D, level)
    master.add_fire(no_fire(D))
    LB, UB, bound_UB, best, x, seen, history = 0.0, np.inf, np.inf, None, None, set(), []
    t0, long_solve = time.time(), False
    print(f"{'iter':>4} {'LB':>9} {'UB':>9} {'gap':>7} {'plants':>7} {'hubs':>5} {'burned counties':>16} {'time (s)':>9}")
    for it in range(1, max_iter + 1):
        incumbent = None
        if x:                                                                  # last design, with all fires so far
            lp = RecourseLP(D, x, level)
            incumbent = (x, design_cost(D, x) + max(lp.solve(s) for s in master.fires))
        x, _, bound = master.solve(incumbent, limit=1200 if long_solve else limit)
        cost, fire, proven = worst_fire(D, x, level, fires)
        LB = max(LB, bound)
        bound_UB = min(bound_UB, design_cost(D, x) + proven)
        if design_cost(D, x) + cost < UB:
            UB, best = design_cost(D, x) + cost, x
        gap = (UB - LB) / UB
        history.append((LB, UB))
        print(f"{it:4d} {LB / 1e6:9.1f} {UB / 1e6:9.1f} {gap:7.2%} {x['z'].sum():7.0f} {x['y'].sum():5.0f} "
              f"{fire['county'].sum():16d} {time.time() - t0:9.0f}", flush=True)
        if gap <= 0.005 or time.time() - t0 > hours * 3600:
            break
        repeat = fire["county"].tobytes() in seen or not fire["county"].any()
        stuck = it > 3 and history[-4][1] - UB <= 5e-4 * UB and LB - history[-4][0] <= 5e-4 * UB
        if repeat or stuck:
            if long_solve or not polish:
                break
            long_solve = True                                                  # one longer master solve, then stop
            if repeat:
                continue
        elif long_solve:
            long_solve, polish = False, False
        seen.add(fire["county"].tobytes())
        master.add_fire(fire)
    return {"design": best, "LB": LB, "UB": UB, "bound_UB": bound_UB, "fires": master.fires[1:],
            "hours": (time.time() - t0) / 3600}


# ---------------------------------------------------------------- 7. Results
def jaccard(a, b):
    a, b = a > 0.5, b > 0.5
    return 1 - (a & b).sum() / (a | b).sum()


def print_results(D, designs, scattered):
    """Cost of each design with no fire, the worst contiguous fire and the worst scattered fire; the metrics."""
    names, cost, metrics = {"det": "Deterministic", "sp": "Spatial", "ind": "Unrestricted"}, [], []
    for lv in LEVELS:
        C0, CU = {}, {}
        for key, name in names.items():
            x = designs[lv, key]
            lp = RecourseLP(D, x, lv)
            C0[key] = (design_cost(D, x) + lp.solve(no_fire(D))) / 1e6
            CU[key] = (design_cost(D, x) + route_E(lp, spatial_fires(D, lv))[0]) / 1e6
            cost.append([LEVELS[lv], name, x["z"].sum(), x["y"].sum(), C0[key], CU[key], scattered[lv, key] / 1e6])
        metrics.append([LEVELS[lv], CU["ind"] - CU["sp"], CU["det"] - CU["sp"], C0["sp"] - C0["det"],
                        round(jaccard(designs[lv, "det"]["z"], designs[lv, "sp"]["z"]), 2)])
    cost = pd.DataFrame(cost, columns=["Severity", "Design", "Plants", "Hubs", "No fire", "Contiguous", "Scattered"])
    metrics = pd.DataFrame(metrics, columns=["Severity", "VSD", "VRD", "Price of robustness", "Jaccard det-sp"])
    print("\nCost of each design ($M/yr)\n" + cost.astype({"Plants": int, "Hubs": int}).round(1).to_string(index=False))
    print("\nMetrics ($M/yr)\n" + metrics.round({"VSD": 1, "VRD": 1, "Price of robustness": 1}).to_string(index=False))
    return cost, metrics


def saved_design(lv, key):
    file = {"det": f"det_{lv}.pkl", "sp": f"runs/G{lv}_d{DELTA[lv]}_p1_spatial_c392_design.pkl",
            "ind": f"runs/G{lv}_d{DELTA[lv]}_p1_independent_c392_design.pkl"}[key]
    return pickle.load(open(SAVED / file, "rb"))


def check(D):
    """Re-solve the saved designs and compare with the saved costs."""
    designs, scattered, old = {}, {}, []
    for lv in LEVELS:
        saved = json.load(open(SAVED / f"cross_{lv}.json"))
        for key in ("det", "sp", "ind"):
            x = designs[lv, key] = saved_design(lv, key)
            u = np.isin(D.fips, [int(f) for f in saved[key]["worst_Uind"].split()])           # worst scattered fire
            scattered[lv, key] = design_cost(D, x) + RecourseLP(D, x, lv).solve(fire_scenarios(D, u[None, :])[0])
            old.append([saved[key]["C_0"], saved[key]["C_U"], saved[key]["C_Uind"]])
    cost, _ = print_results(D, designs, scattered)
    diff = np.abs(cost[["No fire", "Contiguous", "Scattered"]].values * 1e6 - np.array(old)).max()
    print(f"\nLargest difference from the saved results: ${diff:,.2f} per year")

    x, fires = designs["M", "sp"], spatial_fires(D, "M")
    print("\nFire cost of the medium spatial design ($M/yr)")
    for closure, text in ((1.0, "cut corridors closed all year"), (0.0, "cut corridors never closed")):
        lp = RecourseLP(D, x, "M", closure)
        print(f"  {text:32s} {(route_E(lp, fires)[0] - lp.solve(no_fire(D))) / 1e6:6.2f}")


def duality(D):
    """Route D (dual MILP) and route E (enumeration) must give the same worst fire."""
    lp = RecourseLP(D, saved_design("M", "det"), "M")
    cost_E, fire_E = route_E(lp, spatial_fires(D, "M"))
    cost_D, fire_D, bound = route_D(D, lp, "M", spatial=True, limit=1200)
    print(f"Route E (primal LPs): {cost_E / 1e6:.3f}   Route D (dual MILP): {cost_D / 1e6:.3f}   "
          f"dual bound: {bound / 1e6:.3f} $M/yr")
    print("Same worst fire:", bool((fire_E["county"] == fire_D["county"]).all()))


def full(D):
    """All designs from scratch. Finished runs are kept in results_simple/ and not repeated."""
    OUT.mkdir(exist_ok=True)

    def run(name, solve):
        file = OUT / f"{name}.pkl"
        if not file.exists():
            print(f"\n{name}", flush=True)
            result = solve()
            pickle.dump(result, open(file, "wb"))
        return pickle.load(open(file, "rb"))

    def deterministic(lv):
        master = Master(D, lv)
        master.add_fire(no_fire(D))
        return {"design": master.solve(gap=1e-4)[0]}

    runs = {}
    for lv in LEVELS:
        runs[lv, "det"] = run(f"det_{lv}", lambda: deterministic(lv))
    for lv in LEVELS:
        runs[lv, "sp"] = run(f"sp_{lv}", lambda: ccg(D, lv, spatial_fires(D, lv)))
    for lv in LEVELS:
        runs[lv, "ind"] = run(f"ind_{lv}", lambda: ccg(D, lv))

    def scattered_cost(lv, key):
        """Best known scattered fire: final route D, or a fire found during the unrestricted run."""
        x = runs[lv, key]["design"]
        lp = RecourseLP(D, x, lv)
        cost, _, bound = worst_fire(D, x, lv, limit=1200)
        cost = max(cost, route_E(lp, runs[lv, "ind"]["fires"])[0])
        return design_cost(D, x) + cost, design_cost(D, x) + max(bound, cost)

    scattered = {k: run(f"scattered_{k[0]}_{k[1]}", lambda: scattered_cost(*k)) for k in runs}
    print_results(D, {k: r["design"] for k, r in runs.items()}, {k: s[0] for k, s in scattered.items()})
    print("\nC&CG runs ($M/yr)")
    for (lv, key), r in runs.items():
        if key != "det":
            ub = r["UB"] if key == "sp" else min(r["bound_UB"], scattered[lv, key][1])
            print(f"  {LEVELS[lv]:7s} {key:4s} LB {r['LB'] / 1e6:7.1f}  UB {ub / 1e6:7.1f}  gap {1 - r['LB'] / ub:6.2%}  "
                  f"{r['hours']:.2f} h")


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "check"
    start = time.time()
    data = load_data()
    print(f"{len(data.fips)} counties, {len(data.hub_id)} hubs, {len(data.plant_id)} plants, "
          f"{len(data.truck_cost)} truck and {len(data.rail_cost)} rail corridors, {len(data.ext_farm)} suppliers")
    if mode == "check":
        check(data)
    elif mode == "ccg":
        ccg(data, "M", spatial_fires(data, "M"), max_iter=3, limit=30, polish=False)
    elif mode == "duality":
        duality(data)
    elif mode == "full":
        full(data)
    else:
        sys.exit("use: check, ccg, duality or full")
    print(f"\nDone in {time.time() - start:.0f} s")

"""Shared modelling code for notebook 03 and the quote app.

Same features, bands and reference levels as notebook 02, so numbers are comparable.
"""

import json

import numpy as np
import pandas as pd
import patsy
import statsmodels.api as sm
import statsmodels.formula.api as smf
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import auc

CAT = ["DrivAgeG", "VehAgeG", "VehPowerG", "VehBrand", "VehGas", "Region"]
BASE_FREQ = CAT + ["BonusMalusC", "logDensity"]
SEV_TERMS = ["DrivAgeG", "VehAgeG", "VehGas", "BonusMalusC", "logDensity"]
# GBM works on raw features; GLM term used when the GBM flags a pair
GBM_FEATURES = ["VehPower", "VehAge", "DrivAge", "BonusMalus", "logDensity", "VehBrand", "VehGas", "Region"]
GLM_TERM = {"VehPower": "VehPowerG", "VehAge": "VehAgeG", "DrivAge": "DrivAgeG", "BonusMalus": "BonusMalusC",
            "logDensity": "logDensity", "VehBrand": "VehBrand", "VehGas": "VehGas", "Region": "Region"}
GBM_CATEGORICAL = ["VehBrand", "VehGas", "Region"]


def add_features(df):
    """Banding from notebook 02."""
    df = df.copy()
    df["DrivAgeG"] = pd.cut(df["DrivAge"], [17, 21, 25, 30, 40, 50, 70, 100]).astype(str)
    df["VehAgeG"] = pd.cut(df["VehAge"], [-1, 0, 1, 5, 10, 15, 100]).astype(str)
    df["VehPowerG"] = df["VehPower"].clip(upper=9).astype(str)
    df["BonusMalusC"] = df["BonusMalus"].clip(upper=150)
    df["logDensity"] = np.log(df["Density"])
    for c in ["VehBrand", "VehGas", "Region"]:
        df[c] = df[c].astype(str)
    return df


def cat_levels(train):
    """Levels (reference first = biggest exposure) for every categorical GLM term, fixed from the training data."""
    out = {}
    for c in CAT:
        exp = train.groupby(c)["Exposure"].sum().sort_values(ascending=False)
        out[c] = list(exp.index)  # first = reference
    return out


def term(c, levels):
    if c in levels:
        return f"C({c}, Treatment('{levels[c][0]}'), levels={levels[c]!r})"
    return c


def rhs(terms, levels, interactions=()):
    """Right-hand side. interactions = [(glm_term_a, glm_term_b), ...] with main effects already in `terms`."""
    parts = [term(t, levels) for t in terms]
    parts += [f"{term(a, levels)}:{term(b, levels)}" for a, b in interactions]
    return " + ".join(parts)


def fit_poisson(train, levels, interactions=()):
    f = "ClaimNb ~ " + rhs(BASE_FREQ, levels, interactions)
    return smf.glm(f, data=train, family=sm.families.Poisson(), offset=np.log(train["Exposure"])).fit()


def fit_severity(train, levels):
    s = train[train["NbSev"] > 0].copy()
    s["AvgSev"] = s["ClaimAmount"] / s["NbSev"]
    f = "AvgSev ~ " + rhs(SEV_TERMS, levels)
    return smf.glm(f, data=s, family=sm.families.Gamma(link=sm.families.links.Log()), var_weights=s["NbSev"]).fit()


def fit_tweedie(train, levels, power):
    t = train.copy()
    t["pp"] = t["ClaimAmount"] / t["Exposure"]
    f = "pp ~ " + rhs(BASE_FREQ, levels)
    return smf.glm(f, data=t, family=sm.families.Tweedie(var_power=power, link=sm.families.links.Log()),
                   var_weights=t["Exposure"]).fit()


def freq_rate(model, df):
    """Predicted claims per year of exposure (the Poisson fit has a log-exposure offset, so zero it)."""
    return np.asarray(model.predict(df, offset=np.zeros(len(df))))


# ---- GBM benchmark -------------------------------------------------------------------------------------------

def gbm_matrix(df, codes=None):
    """Numeric matrix for the GBM (category codes for brand/gas/region). `codes` fixes the mapping across calls."""
    X = df[GBM_FEATURES].copy()
    codes = codes or {c: {v: i for i, v in enumerate(sorted(df[c].unique()))} for c in GBM_CATEGORICAL}
    for c in GBM_CATEGORICAL:
        X[c] = X[c].map(codes[c]).fillna(-1).astype(float)
    return X.to_numpy(float), codes


def fit_gbm(train, seed):
    X, codes = gbm_matrix(train)
    mask = [c in GBM_CATEGORICAL for c in GBM_FEATURES]
    m = HistGradientBoostingRegressor(
        loss="poisson", learning_rate=0.05, max_iter=1000, max_leaf_nodes=31, min_samples_leaf=200,
        early_stopping=True, validation_fraction=0.1, n_iter_no_change=30, categorical_features=mask,
        random_state=seed)
    m.fit(X, train["ClaimNb"] / train["Exposure"], sample_weight=train["Exposure"])
    return m, codes


def friedman_h2(model, X, n=700, seed=0):
    """Friedman's H^2 for every feature pair, on the log scale (so 0 = effects multiply, as in a GLM).

    Partial dependence is evaluated at n sample points against n background points per pair
    (n^2 predictions per pair). Returns a DataFrame sorted by H^2 descending.
    """
    rng = np.random.default_rng(seed)
    S = X[rng.choice(len(X), n, replace=False)]
    p = X.shape[1]

    def pd_cols(cols):
        # PD at sample point i over `cols`: mean over background l of log f(S_i[cols], S_l[rest]), one batched predict
        B = np.tile(S, (n, 1))
        B[:, cols] = np.repeat(S[:, cols], n, axis=0)
        return np.log(model.predict(B)).reshape(n, n).mean(axis=1)

    single = {j: pd_cols([j]) for j in range(p)}
    rows = []
    for j in range(p):
        for k in range(j + 1, p):
            pjk = pd_cols([j, k])
            pjk -= pjk.mean()
            pj, pk = single[j] - single[j].mean(), single[k] - single[k].mean()
            rows.append((GBM_FEATURES[j], GBM_FEATURES[k], ((pjk - pj - pk) ** 2).sum() / (pjk ** 2).sum()))
    return pd.DataFrame(rows, columns=["a", "b", "H2"]).sort_values("H2", ascending=False).reset_index(drop=True)


# ---- metrics -------------------------------------------------------------------------------------------------

def lorenz(y, score, w):
    order = np.argsort(score, kind="stable")
    return (np.concatenate([[0], np.cumsum(w[order]) / w.sum()]),
            np.concatenate([[0], np.cumsum(y[order]) / y.sum()]))


def gini(y, score, w):
    cw, cy = lorenz(np.asarray(y, float), np.asarray(score, float), np.asarray(w, float))
    return 1 - 2 * auc(cw, cy)


# ---- portable model for the quote app -------------------------------------------------------------------------

def export_model(path, levels, freq, sev, tail_per_claim, meta):
    """Save everything needed to quote without statsmodels: formulas, coefficients, reference levels."""
    def dump(res):
        return {"formula_rhs": res.model.formula.split("~", 1)[1].strip(), "params": res.params.to_dict()}
    json.dump({"levels": levels, "frequency": dump(freq), "severity": dump(sev),
               "tail_excess_per_claim": tail_per_claim, "meta": meta}, open(path, "w"), indent=1)


def load_model(path):
    return json.load(open(path))


def _eta(part, df):
    X = patsy.dmatrix(part["formula_rhs"], df, return_type="dataframe")
    p = pd.Series(part["params"])
    return X[p.index].to_numpy() @ p.to_numpy()


def quote(model, df):
    """Annual quote per policy row: frequency, severity (capped), tail load per claim, pure premium."""
    f = np.exp(_eta(model["frequency"], df))
    s = np.exp(_eta(model["severity"], df))
    e = model["tail_excess_per_claim"]
    return pd.DataFrame({"frequency": f, "severity_capped": s, "tail_per_claim": e,
                         "pure_premium": f * (s + e)}, index=df.index)


# ---- interaction selection and cross-validation --------------------------------------------------------------

def top_pairs(h, k=3):
    """Top-k GBM interaction pairs, mapped to the GLM terms that represent each feature."""
    return [(GLM_TERM[a], GLM_TERM[b]) for a, b in zip(h["a"][:k], h["b"][:k])]


def cv_fold(df, tr, va, seed, k=3, h_n=500):
    """One CV fold: fit GLM, GBM, pick GBM interactions on the fold's training part only, fit GLM + interactions.

    Selection happens inside the fold, so the validation part never influences which interactions are added.
    """
    from sklearn.metrics import mean_poisson_deviance  # local: keeps worker start-up light
    train, val = df.iloc[tr], df.iloc[va]
    lv = cat_levels(train)
    glm = fit_poisson(train, lv)
    gbm, codes = fit_gbm(train, seed)
    h = friedman_h2(gbm, gbm_matrix(train, codes)[0], n=h_n, seed=seed)
    pairs = top_pairs(h, k)
    gint = fit_poisson(train, lv, pairs)
    y, w = val["ClaimNb"].to_numpy(), val["Exposure"].to_numpy()
    rates = {"Poisson GLM": freq_rate(glm, val), "GLM + interactions": freq_rate(gint, val),
             "GBM": gbm.predict(gbm_matrix(val, codes)[0])}
    return {"pairs": pairs, **{m: {"gini": gini(y, r, w), "deviance": mean_poisson_deviance(y / w, r, sample_weight=w)}
                               for m, r in rates.items()}}

"""Estimate the number of participants needed to detect an old-image ResMem
effect on the r-CDA (or FN400), using the trial-level noise, trial counts and
ResMem values observed in the pilot participants

The effect size (smallest effect of interest) and the between-participant SD
of the ResMem slope cannot be estimated from a few participants; they are
assumptions and should be reported as such.

Two sets of tests are covered:
    average slope (primary): Old ResMem slope averaged across the two roles
    role-specific (secondary): slope on distractor trials, and the target - distractor
        interaction (each at the unadjusted alpha). With balanced roles the interaction has twice
        the standard error of the average slope, so it needs far more participants.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats

RESMEM_SCALE = 0.1      # model units: per 0.1 ResMem (as in the neural LMMs)


def residual_sd(model):
    """Read the residual (trial-level) SD in µV from a fitted pymer4 Lmer model.
    """
    rv = model.ranef_var.reset_index()
    rv = rv.rename(columns={rv.columns[0]: "group"})
    row = rv[rv["group"] == "Residual"]
    return float(row["Std"].iloc[0])


def trials_per_participant(D: pd.DataFrame):
    """Average number of clean, correct trials per participant.
    """
    return int(round(D.groupby("subject").size().mean()))


def analytic_sample_size(sigma, effect, n_trials, tau_slope=0.05, x_sd=1.0,
                         alpha=0.05, power=0.80):
    """Participants needed for the ResMem slope (normal approximation).

    The SE of the average slope is sqrt((tau_slope^2 + sigma^2 / (n_trials * x_sd^2)) / N),
    where x_sd is the SD of ResMem within category in model units (about 1 = 0.1 ResMem).
    """
    z = stats.norm.ppf(1 - alpha / 2) + stats.norm.ppf(power)
    v = tau_slope ** 2 + sigma ** 2 / (n_trials * x_sd ** 2)
    return int(np.ceil(z ** 2 * v / effect ** 2)) + 2     # +2: t instead of normal


def analytic_role_sample_sizes(sigma, effect_distractor, effect_target, n_trials,
                               tau_slope=0.05, tau_role=None, x_sd=1.0,
                               alpha=0.05, power=0.80):
    """Participants needed for the primary and secondary r-CDA tests (normal
    approximation), assuming n_trials / 2 trials per role.

    Effects are Old ResMem slopes in µV per 0.1 ResMem for each role. tau_slope is the SD
    of a participant's slope shared by both roles, tau_role the SD of participant-specific
    role differences (default = tau_slope; neither can be estimated from a pilot).
    Variances of the participant-level estimates (n_role = n_trials / 2):
        distractor slope: tau_slope^2 + tau_role^2 + 2 sigma^2 / (n x_sd^2)
        average slope:    tau_slope^2 + tau_role^2 / 2 + sigma^2 / (n x_sd^2)
        interaction:      2 tau_role^2 + 4 sigma^2 / (n x_sd^2)
    Every test uses the unadjusted alpha (no multiple-comparison correction).
    Returns {test: N} with N = None where the true effect is 0.
    """
    tau_role = tau_slope if tau_role is None else tau_role
    noise = sigma ** 2 / (n_trials * x_sd ** 2)
    tests = {
        "average": ((effect_distractor + effect_target) / 2,
                    tau_slope ** 2 + tau_role ** 2 / 2 + noise, alpha),
        "distractor": (effect_distractor,
                       tau_slope ** 2 + tau_role ** 2 + 2 * noise, alpha),
        "interaction": (effect_target - effect_distractor,
                        2 * tau_role ** 2 + 4 * noise, alpha),
    }
    out = {}
    for name, (effect, var, a) in tests.items():
        if abs(effect) < 1e-12:
            out[name] = None
            continue
        z = stats.norm.ppf(1 - a / 2) + stats.norm.ppf(power)
        out[name] = int(np.ceil(z ** 2 * var / effect ** 2)) + 2
    return out


def simulate_role_power(D: pd.DataFrame, sigma, effect_distractor, effect_target,
                        n_list=(20, 30, 40, 50, 60, 80), n_trials=None, tau_slope=0.05,
                        tau_role=None, item_sd=0.0, n_sims=1000, alpha=0.05, seed=1):
    """Simulated power for the primary (average slope) and secondary (distractor slope,
    target - distractor interaction) r-CDA tests, in µV per 0.1 ResMem.

    Each participant gets n_trials / 2 distractor and n_trials / 2 target trials drawn from
    the observed images (ResMem centered within category). Participant slopes are
    b_role = effect_role + shared deviation (SD tau_slope) + role deviation (SD tau_role,
    default tau_slope). Per-role slopes are fitted for each participant, and the average,
    the distractor slope and the difference are tested against 0 across participants (a
    fast two-stage stand-in for the mixed model). All tests use the unadjusted alpha.

    Typical scenarios: role-general effect (effect_distractor = effect_target = b) and
    distractor-only effect (effect_distractor = b, effect_target = 0).
    Returns a DataFrame: N, power_average, power_distractor, power_interaction.
    """
    rng = np.random.default_rng(seed)
    n_trials = n_trials or trials_per_participant(D)
    tau_role = tau_slope if tau_role is None else tau_role
    n_role = n_trials // 2

    pool = (D.drop_duplicates("old_img")[["old_img", "old_ResMem", "old_scene"]]
            .reset_index(drop=True))
    x_all = ((pool["old_ResMem"] - pool.groupby("old_scene")["old_ResMem"].transform("mean"))
             / RESMEM_SCALE).to_numpy()
    print(f"Simulating from {len(pool)} observed images, {n_trials} trials per participant "
          f"({n_role} per role), sigma = {sigma:.2f} µV, distractor effect = "
          f"{effect_distractor}, target effect = {effect_target} µV per 0.1 ResMem")

    rows = []
    for N in n_list:
        hits = np.zeros(3)
        for _ in range(n_sims):
            item = rng.normal(0, item_sd, len(pool))
            slopes = np.empty((N, 2))                      # columns: distractor, target
            for s in range(N):
                shared = rng.normal(0, tau_slope)
                for j, effect in enumerate((effect_distractor, effect_target)):
                    idx = rng.choice(len(pool), n_role, replace=len(pool) < n_role)
                    x = x_all[idx]
                    b = effect + shared + rng.normal(0, tau_role)
                    y = b * x + item[idx] + rng.normal(0, sigma, n_role)
                    slopes[s, j] = np.polyfit(x, y, 1)[0]
            p_avg = stats.ttest_1samp(slopes.mean(axis=1), 0).pvalue
            p_dist = stats.ttest_1samp(slopes[:, 0], 0).pvalue
            p_int = stats.ttest_1samp(slopes[:, 1] - slopes[:, 0], 0).pvalue
            hits += [p_avg < alpha, p_dist < alpha, p_int < alpha]
        power = hits / n_sims
        rows.append({"N": N, "power_average": power[0], "power_distractor": power[1],
                     "power_interaction": power[2]})
        print(f"N = {N}: average {power[0]:.2f}, distractor {power[1]:.2f}, "
              f"interaction {power[2]:.2f}")
    return pd.DataFrame(rows)


def role_power_curves(df: pd.DataFrame):
    """Split the table from simulate_role_power() into {label: DataFrame(N, power)}
    for plot_power_curve().
    """
    labels = {"power_average": "Average slope (primary)",
              "power_distractor": "Distractor slope",
              "power_interaction": "Role interaction"}
    return {label: df[["N", col]].rename(columns={col: "power"})
            for col, label in labels.items()}


def simulate_power(D: pd.DataFrame, sigma, effect, n_list=(20, 30, 40, 50, 60, 80),
                   n_trials=None, tau_slope=0.05, item_sd=0.0, n_sims=1000,
                   alpha=0.05, seed=1):
    """Simulated power for the old-image ResMem slope (µV per 0.1 ResMem).

    Each simulated participant sees n_trials old images drawn from the observed
    images (ResMem centered within category, equivalent to the category
    covariate). Trial r-CDA = participant slope x ResMem + image effect + noise.
    Each participant's slope is fitted, and the average slope is tested against 0
    (a fast two-stage stand-in for the mixed model).
    """
    rng = np.random.default_rng(seed)
    n_trials = n_trials or trials_per_participant(D)

    pool = (D.drop_duplicates("old_img")[["old_img", "old_ResMem", "old_scene"]]
            .reset_index(drop=True))
    x_all = ((pool["old_ResMem"] - pool.groupby("old_scene")["old_ResMem"].transform("mean"))
             / RESMEM_SCALE).to_numpy()
    print(f"Simulating from {len(pool)} observed images, {n_trials} trials per participant, "
          f"sigma = {sigma:.2f} µV, effect = {effect} µV per 0.1 ResMem")

    rows = []
    for N in n_list:
        hits = 0
        for _ in range(n_sims):
            item = rng.normal(0, item_sd, len(pool))   # shared image effects
            slopes = np.empty(N)
            for s in range(N):
                idx = rng.choice(len(pool), n_trials, replace=len(pool) < n_trials)
                x = x_all[idx]
                b_s = effect + rng.normal(0, tau_slope)
                y = b_s * x + item[idx] + rng.normal(0, sigma, n_trials)
                slopes[s] = np.polyfit(x, y, 1)[0]
            hits += stats.ttest_1samp(slopes, 0).pvalue < alpha
        rows.append({"N": N, "power": hits / n_sims})
        print(f"N = {N}: power = {hits / n_sims:.2f}")
    return pd.DataFrame(rows)


def plot_power_curve(results: dict, filename="Power_curve.png", target=0.80):
    """Plot power against the number of participants.

    results: {label: DataFrame returned by simulate_power()}
    """
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for label, df in results.items():
        ax.plot(df["N"], df["power"], marker="o", lw=2, label=label)
    ax.axhline(target, color="gray", ls="--", lw=1, label=f"{int(target * 100)}% power")
    ax.set(xlabel="Number of participants", ylabel="Power (α = .05, two-sided)",
           title="Power to detect the old-image ResMem effect", ylim=(0, 1.02))
    ax.grid(alpha=0.2)
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(filename, dpi=300, bbox_inches="tight")
    plt.show()
    return fig, ax

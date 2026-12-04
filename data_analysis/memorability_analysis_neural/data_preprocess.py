"""Compute single-trial r-CDA and FN400 amplitudes from the clean epochs, keep
correct trials, and center/scale the predictors for the mixed-effects models
"""

import numpy as np
import pandas as pd

BASELINE = (-0.2, 0.0)

# r-CDA: contralateral minus ipsilateral to the OLD image
RCDA_CHANNELS = ("PO7", "PO8")    # (left, right): thesis ROI (as in Utochkin & Vogel)
RCDA_WINDOW = (0.250, 0.450)      # thesis primary window
# Preprint full window (Utochkin & Vogel), reported as a robustness check
RCDA_ROBUSTNESS = {"rcda_PO_250_800": (("PO7", "PO8"), (0.250, 0.800))}

# Secondary time-resolved analysis (exploratory; the primary window above is unchanged).
# Descriptive time course: 50 ms bins over 0-800 ms (0-250 ms exploratory early period,
# 250-800 ms r-CDA period). Formal comparison: two windows fixed in advance, split at
# 450 ms because find-old and find-new r-CDA diverge at ~430-460 ms (Utochkin & Vogel, 2026).
TIMECOURSE_RANGE = (0.0, 0.800)
BIN_WIDTH = 0.050
TIME_BINS = [(float(round(a, 3)), float(round(a + BIN_WIDTH, 3)))
             for a in np.arange(TIMECOURSE_RANGE[0], TIMECOURSE_RANGE[1] - 1e-9, BIN_WIDTH)]
EARLY_WINDOW = (0.250, 0.450)   # = RCDA_WINDOW: familiarity-dominated, before goal divergence
LATE_WINDOW = (0.450, 0.800)


def bin_name(start, end):
    """Column name of the r-CDA mean in one time bin, e.g. rcda_250_300."""
    return f"rcda_{int(round(start * 1000)):03d}_{int(round(end * 1000)):03d}"


FN400_CHANNELS = ["Fz", "F3", "F4"]   # frontal ROI
FN400_WINDOW = (0.250, 0.500)

RESMEM_SCALE = 0.1                # model units: per 0.1 ResMem
FALSEMEM_SCALE = 0.01             # model units: per 0.01 FalseResMem

NEEDED_CHANNELS = list(dict.fromkeys(
    [*RCDA_CHANNELS,
     *[ch for chs, _ in RCDA_ROBUSTNESS.values() for ch in chs],
     *FN400_CHANNELS]))


def select_epoch_data(epochs, ordinals: np.ndarray):
    """Keep the clean epochs of one phase, baseline them and return their data
    in microvolts (epochs x NEEDED_CHANNELS x time).
    """
    keep = np.flatnonzero(~np.isnan(ordinals))
    if len(epochs) != len(ordinals):
        raise ValueError(f"MNE read {len(epochs)} epochs, but the file lists {len(ordinals)}.")
    missing = set(NEEDED_CHANNELS) - set(epochs.ch_names)
    if missing:
        raise ValueError(f"Missing channels {sorted(missing)}. Available: {epochs.ch_names}")
    if epochs.times[0] > BASELINE[0] + 1e-6:
        raise ValueError(f"Epochs start after {BASELINE[0]} s; cannot baseline.")

    selected = epochs[keep]
    selected.apply_baseline(BASELINE)
    data = selected.get_data(picks=NEEDED_CHANNELS) * 1e6   # volts -> µV
    return data, selected.times, ordinals[keep].astype(int)


def compute_trial_measures(D: pd.DataFrame, data: np.ndarray, times: np.ndarray):
    """Compute single-trial r-CDA (contralateral minus ipsilateral to the old
    image) and FN400 (frontal mean) amplitudes, and keep their waveforms for the
    figures.
    """
    D = D.copy()
    ch = {name: i for i, name in enumerate(NEEDED_CHANNELS)}
    old_left = D["old_side"].eq("LEFT").to_numpy()[:, None]

    def lateralized(left, right):
        L, R = data[:, ch[left]], data[:, ch[right]]
        return np.where(old_left, R - L, L - R)

    def window_mean(wave, window):
        sel = (times >= window[0] - 1e-9) & (times <= window[1] + 1e-9)
        return wave[:, sel].mean(axis=1)

    def half_open_mean(wave, start, end):
        # [start, end): neighbouring bins and windows never share a sample
        sel = (times >= start - 1e-9) & (times < end - 1e-9)
        return wave[:, sel].mean(axis=1)

    if times[-1] < TIMECOURSE_RANGE[1] - 1e-9:
        raise ValueError(f"Epochs end at {times[-1]} s, before the {TIMECOURSE_RANGE[1]} s "
                         "end of the time-course analysis.")

    rcda_wave = lateralized(*RCDA_CHANNELS)
    fn400_wave = data[:, [ch[c] for c in FN400_CHANNELS]].mean(axis=1)

    D["rcda"] = window_mean(rcda_wave, RCDA_WINDOW)
    for name, (channels, window) in RCDA_ROBUSTNESS.items():
        D[name] = window_mean(lateralized(*channels), window)
    D["fn400"] = window_mean(fn400_wave, FN400_WINDOW)
    # Time course and early/late windows come from the same trials and epochs, so the
    # early-late difference is a paired within-trial score.
    for start, end in TIME_BINS:
        D[bin_name(start, end)] = half_open_mean(rcda_wave, start, end)
    D["rcda_early"] = half_open_mean(rcda_wave, *EARLY_WINDOW)
    D["rcda_late"] = half_open_mean(rcda_wave, *LATE_WINDOW)
    D["rcda_delta"] = D["rcda_late"] - D["rcda_early"]
    D["rcda_wave"] = list(rcda_wave)
    D["fn400_wave"] = list(fn400_wave)
    return D


def select_correct_trials(D: pd.DataFrame):
    """Keep correct trials only (as in Utochkin & Vogel).
    """
    D = D.loc[D["correct"]].copy()
    print(f"Correct trials kept: {len(D)}")
    return D


def select_answered_trials(D: pd.DataFrame):
    """Keep trials with a response (correct or error), dropping timeouts. Used for
    recognition, where errors are analyzed instead of discarded: ResMem predicts
    accuracy, so keeping only correct trials would condition on the outcome.
    """
    D = D.loc[D["answered"]].copy()
    print(f"Answered trials kept: {len(D)} ({int(D['correct'].sum())} correct)")
    return D


def prepare_predictors(D: pd.DataFrame):
    """Center and scale the predictors (per 0.1 ResMem, per 0.01 FalseResMem)
    and sum-code the categorical ones (indoor = +0.5, old image target = +0.5).
    """
    D = D.copy()
    D["OldResMem"] = (D["old_ResMem"] - D["old_ResMem"].mean()) / RESMEM_SCALE
    D["NewResMem"] = (D["new_ResMem"] - D["new_ResMem"].mean()) / RESMEM_SCALE
    D["NewFalseResMem"] = ((D["new_FalseResMem"] - D["new_FalseResMem"].mean())
                           / FALSEMEM_SCALE)

    scene = D["old_scene"].astype(str).str.lower()
    if not scene.isin(["indoor", "outdoor"]).all():
        raise ValueError(f"Unexpected old_scene values: {scene.unique()}")
    D["OldCategory"] = np.where(scene == "indoor", 0.5, -0.5)
    D["Role"] = np.where(D["old_is_target"], 0.5, -0.5)
    # Reference-coded copies of Role. In `OldResMem * RoleT` (target = 1, distractor = 0)
    # the OldResMem coefficient is the slope on distractor trials; in `OldResMem * RoleD`
    # (distractor = 1, target = 0) it is the slope on target trials. lme4 then gives the
    # simple slope's SE, df and p directly.
    D["RoleT"] = D["Role"] + 0.5
    D["RoleD"] = 0.5 - D["Role"]
    D["Block"] = D["block"] - D["block"].mean()
    # With SumResMem in the model, the OldResMem coefficient = old - new slope
    D["SumResMem"] = D["OldResMem"] + D["NewResMem"]
    # The r-CDA is a difference between the two items, so model it with the old - new
    # ResMem difference. The r-CDA is contra - ipsi to the old image in µV, so
    # attention toward the old image makes it more negative: a DiffResMem slope < 0
    # means a more memorable old image (or less memorable new image) pulls
    # lateralization toward the old image. A nonzero SumResMem slope means the old
    # and new effects are asymmetric.
    D["DiffResMem"] = D["OldResMem"] - D["NewResMem"]
    # Recognition error analysis (2AFC: an error means the new image was chosen).
    # rcda is signed to the old image; flip it on errors to sign it to the chosen image.
    D["Correct"] = np.where(D["correct"], 0.5, -0.5)
    chosen_sign = np.where(D["correct"], 1.0, -1.0)
    D["rcda_chosen"] = D["rcda"] * chosen_sign
    for name in RCDA_ROBUSTNESS:
        D[f"{name}_chosen"] = D[name] * chosen_sign
    return D

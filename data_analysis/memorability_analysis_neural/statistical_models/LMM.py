"""Linear mixed-effects models (lme4 via pymer4) for the neural questions:
primary: old-image ResMem -> r-CDA during categorization;
secondary: old- vs new-image ResMem -> FN400 during categorization;
secondary (time course): how the ResMem -> r-CDA association and its Role interaction
change across the epoch (50 ms bins, and a prespecified early vs late comparison);
control: old-image ResMem -> r-CDA during recognition.
"""

import re
from pathlib import Path
import numpy as np
import pandas as pd
from pymer4.models import Lmer

from memorability_analysis_neural.load import (
    load_data, load_vmrk_codes, load_eeg_structure, load_epochs)
from memorability_analysis_neural.filter import (
    ONSET_CODE, select_main_trials, match_stimulus_scores,
    epoch_trial_ordinals, match_epochs_to_trials)
from memorability_analysis_neural.data_preprocess import (
    RCDA_ROBUSTNESS, TIME_BINS, bin_name,
    select_epoch_data, compute_trial_measures,
    select_correct_trials, select_answered_trials, prepare_predictors)

LMM_CONTROL = "optimizer='bobyqa', optCtrl=list(maxfun=2e5)"
COVARIATES = " + NewFalseResMem + OldCategory + Block"
# Time-course models: the r-CDA is a difference between the two images, so the new
# image's ResMem is controlled as well, and Role moderates the old-image slope.
# Primary r-CDA model (categorization): average Old ResMem slope across the two roles.
# New ResMem is controlled because the r-CDA is a difference between the two images.
RCDA_PRIMARY = "OldResMem + NewResMem" + COVARIATES + " + Role"
TEMPORAL_FORMULA = "OldResMem * Role + NewResMem + NewFalseResMem + OldCategory + Block"
TIME_COURSE_TERMS = ["OldResMem", "OldResMem:Role"]


def build_phase_dataset(subject, files, phase):
    """Run load, filter and preprocess for one participant and one phase.

    files: dict with the paths "set", "vmrk", "behavior" and "allstim". Optional
    key "unrecorded": {phase: [0-based positions of behavioral trials with no EEG]}
    for sessions where the EEG recording was interrupted (for example Q61:
    recognition [95..99], categorization [80..99]).
    """
    stim, raw = load_data(files["allstim"], files["behavior"])
    trials = select_main_trials(raw, phase)
    trials = match_stimulus_scores(trials, stim, phase)

    eeg = load_eeg_structure(files["set"])
    vmrk_codes = load_vmrk_codes(files["vmrk"])
    ordinals, n_markers = epoch_trial_ordinals(
        eeg, vmrk_codes, ONSET_CODE[phase],
        unrecorded=files.get("unrecorded", {}).get(phase, ()))
    data, times, kept = select_epoch_data(load_epochs(files["set"]), ordinals)

    matched = match_epochs_to_trials(trials, kept, n_markers, phase)
    matched = compute_trial_measures(matched, data, times)
    matched["subject"] = str(subject)
    return matched, times


def build_dataset(subject_files, with_all_answered=False):
    """Run the pipeline for every participant and stack the results.

    subject_files: {subject ID: dict(set=..., vmrk=..., behavior=..., allstim=...)}
    (optional unrecorded={phase: [trial positions]} for interrupted EEG sessions)
    Returns categorization trials (correct only; accuracy is near ceiling),
    recognition trials (all answered trials, errors kept, with Correct and the
    chosen-signed r-CDA) and the epoch time axis. With with_all_answered=True, a
    fourth item is returned: categorization trials with errors kept (timeouts
    dropped), for the correct-only vs all-answered sensitivity check.
    """
    frames = {"categorization": [], "recognition": []}
    times = None
    for subject, files in subject_files.items():
        print(f"\n--- {subject} ---")
        for phase in frames:
            D, t = build_phase_dataset(subject, files, phase)
            if times is not None and not np.allclose(times, t):
                raise ValueError("Epoch time axes differ across files.")
            times = t
            frames[phase].append(D)

    cat_trials = pd.concat(frames["categorization"], ignore_index=True)
    cat = prepare_predictors(select_correct_trials(cat_trials))
    rec = prepare_predictors(select_answered_trials(
        pd.concat(frames["recognition"], ignore_index=True)))
    print(f"\nParticipants: {cat['subject'].nunique()}, categorization trials: "
          f"{len(cat)}, recognition trials: {len(rec)}")
    if with_all_answered:
        return cat, rec, times, prepare_predictors(select_answered_trials(cat_trials))
    return cat, rec, times


def random_effects(random_slope=True):
    """Crossed random effects: subject (+ ResMem slope), old and new image.
    """
    subj = "(1 + OldResMem | subject)" if random_slope else "(1 | subject)"
    return f" + {subj} + (1 | old_img) + (1 | new_img)"


def fit_lmm(formula, D, label, quiet=False):
    """Fit one linear mixed model (REML; Satterthwaite df via lmerTest).
    quiet=True suppresses the printout (used for the many time-bin fits).
    """
    names = set(re.findall(r"[A-Za-z_][A-Za-z0-9_]*", formula))
    data = D[[c for c in D.columns if c in names]].dropna().copy()
    for group in ["subject", "old_img", "new_img"]:
        data[group] = data[group].astype(str)   # grouping factors as strings

    m = Lmer(formula, data=data)
    m.fit(REML=True, control=LMM_CONTROL, summarize=False)

    if not quiet:
        print(f"\n{label.upper()}\n{formula}\nN trials = {len(data)}")
        print(m.coefs.round(4))
        print("\nRandom effects:\n", m.ranef_var)
    if m.warnings:
        print(f"\nWarnings ({label}):", m.warnings)
    return m


def fit_neural_models(cat, rec, random_slope=True, out_dir=None):
    """Fit the primary, secondary, control and robustness models.

    Primary:   rcda ~ OldResMem + NewResMem + covariates + Role   (categorization)
    Secondary (r-CDA, prespecified; each tested at the unadjusted alpha):
               Old ResMem slope on distractor trials, Old ResMem x Role interaction,
               Old ResMem slope on target trials (descriptive)
    Secondary: fn400 ~ OldResMem + NewResMem + ...        (separate slopes)
               fn400 ~ OldResMem + SumResMem + ...        (OldResMem = old - new)
    Control:   rcda ~ OldResMem + covariates              (recognition)
    Relative:  rcda ~ DiffResMem + SumResMem + ...        (categorization)
    Exploratory: DiffResMem x Role; recognition errors (chosen-signed r-CDA)
    """
    if cat["subject"].nunique() < 5:
        print("\nNOTE: fewer than 5 participants. Subject random effects cannot be "
              "estimated reliably; treat these fits as a pipeline check, not results.")

    RE = random_effects(random_slope)
    models = {
        "primary_rcda": fit_lmm(
            "rcda ~ " + RCDA_PRIMARY + RE, cat,
            "Primary: r-CDA ~ old ResMem (categorization)"),
        # Role-specific tests. Distractor trials: familiarity-driven prioritization is
        # most diagnostic when the old image is not the target. Reference coding makes
        # the OldResMem coefficient the simple slope (see prepare_predictors).
        "secondary_rcda_role_interaction": fit_lmm(
            "rcda ~ " + TEMPORAL_FORMULA + RE, cat,
            "Secondary: r-CDA ~ old ResMem x Role (categorization)"),
        "secondary_rcda_distractor_slope": fit_lmm(
            "rcda ~ OldResMem * RoleT + NewResMem" + COVARIATES + RE, cat,
            "Secondary: old ResMem slope on distractor trials (OldResMem term)"),
        "secondary_rcda_target_slope": fit_lmm(
            "rcda ~ OldResMem * RoleD + NewResMem" + COVARIATES + RE, cat,
            "Descriptive: old ResMem slope on target trials (OldResMem term)"),
        "secondary_fn400_slopes": fit_lmm(
            "fn400 ~ OldResMem + NewResMem" + COVARIATES + " + Role" + RE, cat,
            "Secondary: FN400 old and new slopes"),
        "secondary_fn400_contrast": fit_lmm(
            "fn400 ~ OldResMem + SumResMem" + COVARIATES + " + Role" + RE, cat,
            "Secondary: FN400 old - new contrast (OldResMem term)"),
    }
    # Recognition keeps errors, so the control model gets Correct as a covariate and
    # is refit on correct trials only to match the earlier version.
    models["control_recognition_rcda"] = fit_lmm(
        "rcda ~ OldResMem + Correct" + COVARIATES + RE, rec,
        "Control: r-CDA ~ old ResMem (recognition, all answered trials)")
    models["control_recognition_rcda_correct_only"] = fit_lmm(
        "rcda ~ OldResMem" + COVARIATES + RE, rec[rec["correct"]],
        "Control: r-CDA ~ old ResMem (recognition, correct trials only)")
    models["recognition_chosen_rcda"] = fit_lmm(
        "rcda_chosen ~ OldResMem * Correct" + COVARIATES + RE, rec,
        "Exploratory: chosen-signed r-CDA, correct vs error (recognition)")
    # Relative (old - new) ResMem and its interaction with Role (categorization)
    models["relative_rcda"] = fit_lmm(
        "rcda ~ DiffResMem + SumResMem" + COVARIATES + " + Role" + RE, cat,
        "Relative: r-CDA ~ old-minus-new ResMem (categorization)")
    models["role_interaction_rcda"] = fit_lmm(
        "rcda ~ DiffResMem * Role + SumResMem" + COVARIATES + RE, cat,
        "Exploratory: r-CDA ~ ResMem difference x Role (categorization)")
    for name in RCDA_ROBUSTNESS:
        models[f"robust_{name}"] = fit_lmm(
            f"{name} ~ " + RCDA_PRIMARY + RE, cat,
            f"Robustness: {name}")

    role_table = role_secondary_table(models)
    print("\nPRESPECIFIED SECONDARY r-CDA TESTS (unadjusted p; units: µV per 0.1 ResMem)")
    print(role_table.round(4).to_string())

    if out_dir is not None:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        for name, m in models.items():
            m.coefs.to_csv(out_dir / f"{name}_fixed_effects.csv")
        role_table.to_csv(out_dir / "secondary_role_tests.csv")
        waves = ["rcda_wave", "fn400_wave"]
        cat.drop(columns=waves).to_csv(out_dir / "categorization_trials.csv", index=False)
        rec.drop(columns=waves).to_csv(out_dir / "recognition_trials.csv", index=False)
        print(f"\nSaved model tables and trial data to {out_dir}")
    return models


def role_secondary_table(models):
    """Prespecified secondary r-CDA tests from the fitted models (distractor slope and
    interaction; the target slope is descriptive). p-values are not adjusted for
    multiple comparisons. Estimates are in µV per 0.1 ResMem; the r-CDA is contra - ipsi to the old image, so
    a negative slope means more prioritization of the old image as ResMem increases.
    """
    pick = [
        ("Old ResMem slope, distractor trials", "secondary_rcda_distractor_slope", "OldResMem"),
        ("Old ResMem x Role (target - distractor)", "secondary_rcda_role_interaction", "OldResMem:Role"),
        ("Old ResMem slope, target trials (descriptive)", "secondary_rcda_target_slope", "OldResMem"),
    ]
    rows = {}
    for label, key, term in pick:
        c = models[key].coefs.loc[term]
        rows[label] = dict(estimate=c["Estimate"], ci_low=c["2.5_ci"], ci_high=c["97.5_ci"],
                           df=c.get("DF", np.nan), t=c.get("T-stat", np.nan), p=c["P-val"])
    return pd.DataFrame(rows).T


def holm_adjust(p):
    """Holm step-down adjusted p-values (NaNs are ignored and stay NaN).
    """
    p = np.asarray(p, dtype=float)
    out = np.full_like(p, np.nan)
    ok = np.flatnonzero(~np.isnan(p))
    order = ok[np.argsort(p[ok])]
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(order) - rank) * p[i])
        out[i] = min(1.0, running)
    return out


def predictor_correlations(D, columns=("OldResMem", "NewResMem", "NewFalseResMem",
                                       "OldCategory", "Role")):
    """Trial-level correlations among the predictors of the time-course models.
    Check this before interpreting coefficients: strongly correlated predictors make
    estimates unstable, especially with few participants.
    """
    corr = D[list(columns)].corr()
    print("\nPredictor correlations (trial level):\n", corr.round(2))
    off = corr.where(~np.eye(len(corr), dtype=bool)).abs().stack()
    if (off > 0.5).any():
        pairs = ", ".join(f"{a} & {b}" for (a, b), v in off.items() if v > 0.5 and a < b)
        print(f"\nWARNING: |r| > .5 between {pairs}. Consider dropping a covariate.")
    return corr


def fit_time_course(cat, random_slope=True):
    """Descriptive time course: fit the same model in every 50 ms bin (0-800 ms).

    rcda_bin ~ OldResMem * Role + NewResMem + NewFalseResMem + OldCategory + Block
    OldResMem is the average old-image slope across the two roles (Role is sum-coded);
    OldResMem:Role is the target - distractor difference in that slope.

    Returns one row per bin x coefficient with the estimate, SE, pointwise 95% CI, df, t
    and p. p_holm is Holm-corrected within each coefficient (16 tests per family);
    p_holm_all is Holm-corrected across all 32 tests. The CIs are pointwise, not
    corrected for the 16 bins, and bins must not be used to date an onset or offset.
    """
    RE = random_effects(random_slope)
    rows = []
    for start, end in TIME_BINS:
        label = f"{int(start * 1000)}-{int(end * 1000)} ms"
        try:
            m = fit_lmm(f"{bin_name(start, end)} ~ {TEMPORAL_FORMULA}" + RE, cat,
                        f"Time course {label}", quiet=True)
            coefs = m.coefs
        except Exception as err:   # one failed bin should not discard the other fits
            print(f"\nTime-course bin {label} failed: {err}")
            coefs = None
        for term in TIME_COURSE_TERMS:
            c = coefs.loc[term] if coefs is not None else pd.Series(dtype=float)
            rows.append(dict(
                bin_start_ms=int(round(start * 1000)), bin_end_ms=int(round(end * 1000)),
                term=term, estimate=c.get("Estimate", np.nan), se=c.get("SE", np.nan),
                ci_low=c.get("2.5_ci", np.nan), ci_high=c.get("97.5_ci", np.nan),
                df=c.get("DF", np.nan), t=c.get("T-stat", np.nan), p=c.get("P-val", np.nan)))
        print(f"Fitted bin {label}")
    course = pd.DataFrame(rows)
    course["p_holm"] = course.groupby("term")["p"].transform(
        lambda x: pd.Series(holm_adjust(x.to_numpy()), index=x.index))
    course["p_holm_all"] = holm_adjust(course["p"].to_numpy())
    print("\nTIME COURSE (OldResMem and OldResMem x Role per 50 ms bin)")
    print(course.round(4).to_string(index=False))
    return course


def fit_temporal_models(cat, cat_all=None, random_slope=True, out_dir=None):
    """Secondary time-resolved analysis (exploratory).

    Early vs late windows (fixed in advance; split at 450 ms, where goal effects diverge):
        rcda_early: 250-450 ms, rcda_late: 450-800 ms (same trials, same epochs)
    Models (all: OldResMem * Role + NewResMem + NewFalseResMem + OldCategory + Block):
        window_early_rcda / window_late_rcda: the slope in each window
        change_rcda: rcda_delta = late - early. OldResMem tests whether the average
            ResMem slope changes between windows; OldResMem:Role tests whether that
            change differs for target vs distractor. A non-significant change is not
            evidence that the association stayed constant.
        change_rcda_all_answered: the same change model on correct + error trials
            (cat_all from build_dataset(..., with_all_answered=True))
    Also fits the per-bin time course (fit_time_course). Returns (models, course).
    """
    if cat["subject"].nunique() < 5:
        print("\nNOTE: fewer than 5 participants. Treat these fits as a pipeline check.")
    predictor_correlations(cat)

    RE = random_effects(random_slope)
    models = {
        "window_early_rcda": fit_lmm(
            f"rcda_early ~ {TEMPORAL_FORMULA}" + RE, cat,
            "Early window 250-450 ms (categorization)"),
        "window_late_rcda": fit_lmm(
            f"rcda_late ~ {TEMPORAL_FORMULA}" + RE, cat,
            "Late window 450-800 ms (categorization)"),
        "change_rcda": fit_lmm(
            f"rcda_delta ~ {TEMPORAL_FORMULA}" + RE, cat,
            "Change: late - early r-CDA (categorization)"),
    }
    if cat_all is not None:
        models["change_rcda_all_answered"] = fit_lmm(
            f"rcda_delta ~ {TEMPORAL_FORMULA}" + RE, cat_all,
            "Change: late - early r-CDA (all answered trials)")
    course = fit_time_course(cat, random_slope)

    if out_dir is not None:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        for name, m in models.items():
            m.coefs.to_csv(out_dir / f"{name}_fixed_effects.csv")
        course.to_csv(out_dir / "time_course_coefficients.csv", index=False)
        print(f"\nSaved temporal model tables to {out_dir}")
    return models, course

from core.consistency import calculate_consistency
from core.quality_weights import calculate_quality_weights
from core.representative_curve import (
    calculate_representative_curve,
    calculate_representative_fit_residual,
    calculate_total_uncertainty_candidate,
    calculate_total_uncertainty_interval_candidate,
)


def calculate_composition_uncertainty_candidate(
    records,
    config,
    salt,
    property_name,
    composition,
    independent_experiment_pairs,
    relative_uncertainties,
    sample_counts=None,
    step=0.01,
    k=1.96,
):
    """Calculate composition-level uncertainty candidates from existing core stages."""
    consistency = calculate_consistency(records, independent_experiment_pairs, config)
    quality = calculate_quality_weights(
        records,
        consistency,
        config,
        errors=relative_uncertainties,
        sample_counts=sample_counts,
    )
    curve = calculate_representative_curve(
        records, quality, config, salt, property_name, composition, step=step,
        independent_experiment_pairs=independent_experiment_pairs,
    )
    fit_residual = calculate_representative_fit_residual(curve)
    total_candidate = calculate_total_uncertainty_candidate(
        curve,
        fit_residual,
        {
            formula_id: relative_uncertainties[formula_id]
            for formula_id in curve["formula_ids"]
            if formula_id in relative_uncertainties
        },
    )
    interval_candidate = calculate_total_uncertainty_interval_candidate(
        total_candidate, fit_residual, k=k
    )
    return {
        "status": "candidate_only_not_approved_uq_or_95_percent_result",
        "status_detail": "Composition uncertainty candidate; not an approved UQ result or 95% interval.",
        "consistency": consistency,
        "quality": quality,
        "curve": curve,
        "fit_residual": fit_residual,
        "total_candidate": total_candidate,
        "interval_candidate": interval_candidate,
    }

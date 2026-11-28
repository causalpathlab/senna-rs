//! The section jackknife: each gene's deviation refitted without each
//! section in turn.
//!
//! Sections are the replicates, so the spread of these refits is the
//! deviation's jackknife uncertainty. Downstream evaluates any quantity (a
//! state's mean gain, say) on each and takes
//! `(sections − 1) / sections · Σ_s (value_without_s − mean)²` as its
//! variance.
//!
//! A refit is exact but cheap: the same FISTA, on the loss with the
//! section's units left out (`gathered_fit::FitSpec::left_out`), started from
//! the full fit, which differs from the refit's optimum by one section's
//! worth of data. The problem is convex, so the start changes the
//! iterations, not the answer. This is how pinto's `lra` region jackknife refits
//! its nuisance models (`lr_activity::ligand_effect::jackknife`), after
//! Giordano, Stephenson, Liu, Jordan & Broderick (2019, "A Swiss army
//! infinitesimal jackknife", AISTATS, PMLR 89:1139). Each refit stops at
//! its own optimum (`ContrastFitSettings::gradient_mapping_tolerance`).
//!
//! One approximation: each gene's same-section factor is estimated once,
//! from every section, and kept for the refits. The left-out section's
//! units still enter the other sections' factors as matches, so the
//! replicates are not wholly free of it and the variance can come out a
//! little small.

use super::contrast_fit::{ContrastFitSettings, FitOfGene};
#[cfg(test)]
use super::contrast_fit::{ContrastSetsOfGene, UnitStates};
use super::gathered_fit::{fit_together, FitSpec, GatheredSets};

#[cfg(test)]
/// The gene's deviation without each section in turn (section index
/// order), each refitted from its full fit `deviation`, all together on the
/// gene's gathered members (`gathered_fit::fit_together`).
pub fn deviation_without_each_section(
    deviation: &[f32],
    sets: &ContrastSetsOfGene,
    states: &UnitStates,
    section_index_of_unit: &[usize],
    number_of_sections: usize,
    settings: &ContrastFitSettings,
) -> Vec<FitOfGene> {
    let gathered = GatheredSets::new(sets, states, Some(section_index_of_unit));
    refits_on(&gathered, deviation, number_of_sections, settings)
}

/// [`deviation_without_each_section`] on members gathered already.
pub fn refits_on(
    gathered: &GatheredSets,
    deviation: &[f32],
    number_of_sections: usize,
    settings: &ContrastFitSettings,
) -> Vec<FitOfGene> {
    let specs = (0..number_of_sections)
        .map(|left_out| FitSpec {
            left_out: Some(left_out as u32),
            start: deviation.to_vec(),
        })
        .collect();
    fit_together(gathered, specs, settings)
}

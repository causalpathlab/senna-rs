//! The contrast, fitted one gene at a time.
//!
//! For a gene, every anchor unit opens a set: the anchor and its matched
//! other-donor units. The positive is drawn among the set's members in
//! proportion to the gene's activity on them (pooled counts divided by the
//! same-section factor). Every member is scored by ITS OWN donor's deviation
//! of the gene at its state coordinates:
//!
//! ```text
//! score(m)  = deviation[gene, donor(m)] · state_coordinates(m)
//! loss      = Σ_sets Σ_{m in set} activity(m) · (logsumexp_{set} score − score(m))
//!             / Σ_sets Σ_{m in set} activity(m)
//!           + group_lasso_penalty · Σ_donors ‖deviation[gene, donor]‖
//! ```
//!
//! Where every donor's units in a state carry the gene alike, the members of
//! a set are drawn equally and the deviations stay at 0. Where one donor's
//! units carry more of it than their matches, that donor's deviation grows
//! in the direction of those units' state. Scoring every member by its own
//! donor, all donors fitted together, lets the penalty keep the majority at
//! 0, so one deviating donor does not push the others'.
//!
//! The problem is convex and separate for each gene; it is solved exactly
//! (every member of every set, no sampled negatives) by FISTA with the
//! group-lasso proximal step and a gradient-based momentum restart
//! (`gathered_fit`, which runs a gene's fits together). The loss and
//! gradient here are the reference those fits are checked against.

#[cfg(test)]
use super::gathered_fit::{fit_one, GatheredSets};
use super::matched_other_donor_units::MatchedOtherDonorUnits;

/// The members of every set with any activity of one gene.
pub struct ContrastSetsOfGene {
    /// `[sets × members_per_set]`: each set's anchor unit, then its matched
    /// other-donor units.
    pub member_unit: Vec<u32>,
    /// The gene's activity on each member, aligned with `member_unit`.
    pub member_activity: Vec<f32>,
    pub members_per_set: usize,
}

impl ContrastSetsOfGene {
    #[cfg(test)]
    pub fn number_of_sets(&self) -> usize {
        self.member_unit.len() / self.members_per_set.max(1)
    }
}

/// The sets of `anchor_units` in which the gene has any activity
/// (`activity_of_unit`, dense over all units); a set with none adds nothing
/// to the loss and is left out.
pub fn contrast_sets_of_gene(
    activity_of_unit: &[f32],
    anchor_units: &[u32],
    matched: &MatchedOtherDonorUnits,
) -> ContrastSetsOfGene {
    let members_per_set = matched.members_per_set();
    let mut member_unit = Vec::new();
    let mut member_activity = Vec::new();
    for &anchor in anchor_units {
        let set_total: f32 = matched
            .members_of_set(anchor)
            .map(|m| activity_of_unit[m as usize])
            .sum();
        if set_total <= 0.0 {
            continue;
        }
        for m in matched.members_of_set(anchor) {
            member_unit.push(m);
            member_activity.push(activity_of_unit[m as usize]);
        }
    }
    ContrastSetsOfGene {
        member_unit,
        member_activity,
        members_per_set,
    }
}

/// What the deviations are scored on: every unit's state coordinates
/// (row-major, `coordinates_per_unit` wide, intercept first) and its donor.
pub struct UnitStates<'a> {
    pub state_coordinates: &'a [f32],
    pub coordinates_per_unit: usize,
    pub donor_index_of_unit: &'a [usize],
    pub number_of_donors: usize,
}

impl UnitStates<'_> {
    pub(super) fn coordinates_of(&self, unit: u32) -> &[f32] {
        let start = unit as usize * self.coordinates_per_unit;
        &self.state_coordinates[start..start + self.coordinates_per_unit]
    }
}

/// One gene's deviation: `[donors × coordinates_per_unit]`, row-major
/// (donor `d`'s coefficients at `d * coordinates_per_unit ..`).
pub type DeviationOfGene = Vec<f32>;

#[cfg(test)]
/// A section whose units the loss leaves out (for the section jackknife):
/// a set anchored in it is dropped, and its units drop out of every other
/// set (neither drawn as the positive nor in the softmax).
pub struct LeftOutSection<'a> {
    pub section_index_of_unit: &'a [usize],
    pub left_out_section: usize,
}

#[cfg(test)]
impl LeftOutSection<'_> {
    fn leaves_out(&self, unit: u32) -> bool {
        self.section_index_of_unit[unit as usize] == self.left_out_section
    }
}

#[cfg(test)]
/// The smooth part of the loss at `deviation`, optionally without one
/// section's units, normalized by the activity it keeps; its gradient goes
/// into `gradient` (same layout).
pub fn contrast_loss_and_gradient(
    deviation: &[f32],
    sets: &ContrastSetsOfGene,
    states: &UnitStates,
    left_out: Option<&LeftOutSection>,
    gradient: &mut [f32],
) -> f32 {
    let width = states.coordinates_per_unit;
    gradient.iter_mut().for_each(|g| *g = 0.0);
    let kept = |unit: u32| left_out.is_none_or(|l| !l.leaves_out(unit));
    let mut total_activity = 0f64;
    let mut loss = 0f64;
    let mut member_scores = vec![0f32; sets.members_per_set];
    for set in 0..sets.number_of_sets() {
        let range = set * sets.members_per_set..(set + 1) * sets.members_per_set;
        let units = &sets.member_unit[range.clone()];
        let activity = &sets.member_activity[range];
        // the set belongs to its anchor, the first member
        if !kept(units[0]) {
            continue;
        }
        for (score, &unit) in member_scores.iter_mut().zip(units) {
            let donor = states.donor_index_of_unit[unit as usize];
            *score = if kept(unit) {
                dot(
                    &deviation[donor * width..(donor + 1) * width],
                    states.coordinates_of(unit),
                )
            } else {
                f32::NEG_INFINITY
            };
        }
        let set_activity: f32 = units
            .iter()
            .zip(activity)
            .filter(|(&p, _)| kept(p))
            .map(|(_, &a)| a)
            .sum();
        if set_activity <= 0.0 {
            continue;
        }
        total_activity += set_activity as f64;
        let max_score = member_scores
            .iter()
            .copied()
            .fold(f32::NEG_INFINITY, f32::max);
        let partition: f32 = member_scores.iter().map(|s| (s - max_score).exp()).sum();
        let log_partition = max_score + partition.ln();
        for ((&score, &unit), &a) in member_scores.iter().zip(units).zip(activity) {
            if !kept(unit) {
                continue;
            }
            loss += (a * (log_partition - score)) as f64;
            // d loss / d score(m) = set activity · P(m) − activity(m)
            let weight = set_activity * (score - log_partition).exp() - a;
            let donor = states.donor_index_of_unit[unit as usize];
            for (g, x) in gradient[donor * width..(donor + 1) * width]
                .iter_mut()
                .zip(states.coordinates_of(unit))
            {
                *g += weight * x;
            }
        }
    }
    if total_activity <= 0.0 {
        return 0.0;
    }
    gradient
        .iter_mut()
        .for_each(|g| *g = (*g as f64 / total_activity) as f32);
    (loss / total_activity) as f32
}

pub(super) fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// The group-lasso proximal step: each donor's coefficient row shrunk in
/// norm by `threshold`, or set to 0 when its norm is below it.
pub fn shrink_each_donor_row_by_group_lasso(deviation: &mut [f32], width: usize, threshold: f32) {
    for row in deviation.chunks_mut(width) {
        let norm = row.iter().map(|x| x * x).sum::<f32>().sqrt();
        let keep = if norm > threshold {
            1.0 - threshold / norm
        } else {
            0.0
        };
        row.iter_mut().for_each(|x| *x *= keep);
    }
}

/// One fit's result: the deviation, and whether it reached `max_iterations`
/// before its gradient mapping fell below the tolerance (the run warns when
/// any fit did).
pub struct FitOfGene {
    pub deviation: DeviationOfGene,
    pub reached_iteration_cap: bool,
}

/// How the per-gene fit runs.
#[derive(Clone, Copy, Debug, serde::Serialize)]
pub struct ContrastFitSettings {
    pub group_lasso_penalty: f32,
    pub max_iterations: usize,
    /// Stop when the gradient mapping, (y − prox(y − step ∇f(y))) / step,
    /// is below this in norm: the proximal gradient is then near 0, so the
    /// fit is at its optimum whatever it started from (a step-size rule
    /// would stop a warm-started refit almost at once).
    pub gradient_mapping_tolerance: f32,
}

#[cfg(test)]
/// Fit one gene's deviation by FISTA, from 0 or from `start`, optionally
/// without one section's units (a section jackknife replicate, started from
/// the full fit: `section_jackknife`), on its members gathered once
/// (`gathered_fit`, which also sets the step).
pub fn fit_deviation_of_gene(
    sets: &ContrastSetsOfGene,
    states: &UnitStates,
    start: Option<&[f32]>,
    left_out: Option<&LeftOutSection>,
    settings: &ContrastFitSettings,
) -> FitOfGene {
    let gathered = GatheredSets::new(sets, states, left_out.map(|l| l.section_index_of_unit));
    fit_one(
        &gathered,
        left_out.map(|l| l.left_out_section as u32),
        start.map(<[f32]>::to_vec),
        settings,
    )
}

//! A gene's contrast fits run together on its members gathered once.
//!
//! Looking a member's coordinates up by unit across the whole run is
//! scattered reads, again for every fit. Here a gene's members are laid out
//! contiguously once ([`GatheredSets`]): coordinates, donor, section,
//! activity, squared norm. Its full fit and all its section jackknife refits
//! read that layout.
//!
//! The refits, most of the work, run fused ([`fit_together`]): one pass over
//! the sets per FISTA iteration reads each set's members from memory once
//! and scores them, from cache, under every running fit's deviation, each
//! fit with its own left-out section, kept activity per set, step, momentum
//! and stopping test.
//!
//! The step is 1 / L per fit with
//!
//! ```text
//! L = Σ_sets a_s · max_{m in s} ‖z_m‖² / Σ_sets a_s
//! ```
//!
//! over the members and set activity `a_s` the fit keeps. The smooth loss's
//! Hessian is the activity-weighted mean over sets of each set's softmax
//! covariance of its members' (donor-blocked) coordinates, and a covariance
//! is at most its set's largest squared norm, so this bounds the curvature
//! as the largest norm over the whole problem did, but far less loosely:
//! one outlying member no longer sets every fit's step.

use super::contrast_fit::{
    dot, shrink_each_donor_row_by_group_lasso, ContrastFitSettings, ContrastSetsOfGene, FitOfGene,
    UnitStates,
};

/// A gene's sets with their members laid out contiguously.
pub struct GatheredSets {
    width: usize,
    /// A deviation's length: donors × width.
    deviation_size: usize,
    members_per_set: usize,
    /// `[sets × members × width]`: each member's state coordinates.
    coordinates: Vec<f32>,
    /// Each member's donor.
    donor: Vec<u32>,
    /// Each member's section, when gathered for refits that leave one out.
    section: Option<Vec<u32>>,
    activity: Vec<f32>,
    squared_norm: Vec<f32>,
}

impl GatheredSets {
    /// The sets of `sets` gathered from `states` (and each member's section
    /// from `section_index_of_unit`, for refits that leave one out).
    pub fn new(
        sets: &ContrastSetsOfGene,
        states: &UnitStates,
        section_index_of_unit: Option<&[usize]>,
    ) -> Self {
        let width = states.coordinates_per_unit;
        let members = gather_members(&sets.member_unit, states, section_index_of_unit);
        Self {
            width,
            deviation_size: states.number_of_donors * width,
            members_per_set: sets.members_per_set,
            coordinates: members.coordinates,
            donor: members.donor,
            section: members.section,
            activity: sets.member_activity.clone(),
            squared_norm: members.squared_norm,
        }
    }

    /// The members as a fit's step reads them.
    pub(super) fn members(&self) -> MembersOfSets<'_> {
        MembersOfSets {
            activity: &self.activity,
            squared_norm: &self.squared_norm,
            section: self.section.as_deref(),
            members_per_set: self.members_per_set,
        }
    }

    fn coordinates_of(&self, member: usize) -> &[f32] {
        &self.coordinates[member * self.width..(member + 1) * self.width]
    }
}

/// Members' state coordinates (`[members × width]`), the squared norm of
/// each one's coordinates, its donor and (when asked for) its section, in
/// the order of `member_unit`.
pub(super) struct GatheredMembers {
    pub coordinates: Vec<f32>,
    pub squared_norm: Vec<f32>,
    pub donor: Vec<u32>,
    pub section: Option<Vec<u32>>,
}

/// Gather the members `member_unit` from `states` (and each one's section
/// from `section_index_of_unit`, when given): the CPU path's sets of a gene
/// and the device path's sets of every anchor (`batched_contrast_fit`).
pub(super) fn gather_members(
    member_unit: &[u32],
    states: &UnitStates,
    section_index_of_unit: Option<&[usize]>,
) -> GatheredMembers {
    let width = states.coordinates_per_unit;
    let mut coordinates = Vec::with_capacity(member_unit.len() * width);
    let mut squared_norm = Vec::with_capacity(member_unit.len());
    for &unit in member_unit {
        let z = states.coordinates_of(unit);
        coordinates.extend_from_slice(z);
        squared_norm.push(z.iter().map(|x| x * x).sum());
    }
    let unit_index = |table: &[usize]| -> Vec<u32> {
        member_unit
            .iter()
            .map(|&u| table[u as usize] as u32)
            .collect()
    };
    GatheredMembers {
        coordinates,
        squared_norm,
        donor: unit_index(states.donor_index_of_unit),
        section: section_index_of_unit.map(unit_index),
    }
}

/// A fit's step, 1 / its curvature bound, and its step on the summed
/// gradient, step / its total kept activity (0 when it keeps none): the
/// CPU path's and the device path's.
#[derive(Clone, Copy)]
pub(super) struct FitScale {
    pub step: f32,
    pub gradient_step: f32,
}

impl FitScale {
    /// From [`MembersOfSets::kept_activity_and_bound`]'s total and bound.
    pub fn of(total_activity: f64, curvature_bound: f32) -> Self {
        let step = curvature_bound.recip();
        Self {
            step,
            gradient_step: if total_activity > 0.0 {
                (f64::from(step) / total_activity) as f32
            } else {
                0.0
            },
        }
    }
}

/// A gene's set members as a fit's step reads them, `[sets × members]`
/// each: activity, squared norm of the state coordinates and, for refits
/// that leave a section out, section. The device path
/// (`batched_contrast_fit`) takes its steps from here too.
pub(super) struct MembersOfSets<'a> {
    pub activity: &'a [f32],
    pub squared_norm: &'a [f32],
    pub section: Option<&'a [u32]>,
    pub members_per_set: usize,
}

impl MembersOfSets<'_> {
    /// Whether a fit leaving out section `left_out` keeps member `m`.
    fn keeps(&self, left_out: Option<u32>, m: usize) -> bool {
        match (left_out, self.section) {
            (None, _) => true,
            (Some(s), Some(section)) => section[m] != s,
            (Some(_), None) => panic!("a fit leaving a section out needs the sections gathered"),
        }
    }

    fn number_of_sets(&self) -> usize {
        self.activity.len() / self.members_per_set.max(1)
    }

    /// Each set's activity over the members kept without section
    /// `left_out` (0 for a set it drops), their total, and the curvature
    /// bound `Σ_sets a_s · max_{kept m in s} ‖z_m‖² / Σ_sets a_s` (at least
    /// 1e-6).
    pub fn kept_activity_and_bound(&self, left_out: Option<u32>) -> (Vec<f32>, f64, f32) {
        let members = self.members_per_set;
        let keeps = |m: usize| self.keeps(left_out, m);
        let mut set_activity = vec![0f32; self.number_of_sets()];
        let (mut total, mut weighted_bound) = (0f64, 0f64);
        for (s, a) in set_activity.iter_mut().enumerate() {
            let range = s * members..(s + 1) * members;
            // the set belongs to its anchor, the first member
            if !keeps(range.start) {
                continue;
            }
            let kept = range.filter(|&m| keeps(m));
            *a = kept.clone().map(|m| self.activity[m]).sum();
            if *a > 0.0 {
                let largest = kept.map(|m| self.squared_norm[m]).fold(0f32, f32::max);
                total += f64::from(*a);
                weighted_bound += f64::from(*a) * f64::from(largest);
            }
        }
        let bound = if total > 0.0 {
            (weighted_bound / total) as f32
        } else {
            0.0
        };
        (set_activity, total, bound.max(1e-6))
    }
}

/// One fit of a fused run: the section it leaves out (`None` for the full
/// fit) and its start.
pub struct FitSpec {
    pub left_out: Option<u32>,
    pub start: Vec<f32>,
}

/// One fit on the gathered sets, from `start` or 0: [`fit_together`] with a
/// single spec.
pub fn fit_one(
    g: &GatheredSets,
    left_out: Option<u32>,
    start: Option<Vec<f32>>,
    settings: &ContrastFitSettings,
) -> FitOfGene {
    let start = start.unwrap_or_else(|| vec![0f32; g.deviation_size]);
    fit_together(g, vec![FitSpec { left_out, start }], settings)
        .pop()
        .expect("one fit asked for")
}

/// A gene's full fit from 0 and its refits without each of
/// `number_of_sections` sections, started from it
/// ([`super::section_jackknife`]).
pub fn fit_gene(
    g: &GatheredSets,
    number_of_sections: usize,
    settings: &ContrastFitSettings,
) -> (FitOfGene, Vec<FitOfGene>) {
    let full = fit_one(g, None, None, settings);
    let refits =
        super::section_jackknife::refits_on(g, &full.deviation, number_of_sections, settings);
    (full, refits)
}

/// One running fit's state.
struct Running {
    left_out: Option<u32>,
    /// Each set's activity over the members the fit keeps; 0 for a set it
    /// drops (anchored in its section) or that keeps no activity.
    set_activity: Vec<f32>,
    step: f32,
    /// `step / Σ_sets a_s`: the step on the summed gradient (0 with no
    /// activity kept).
    gradient_step: f32,
    threshold: f32,
    deviation: Vec<f32>,
    extrapolated: Vec<f32>,
    gradient: Vec<f32>,
    momentum: f32,
    active: bool,
}

/// The fits `specs` on the gathered sets `g`, run together by FISTA (one
/// pass over the sets per iteration for all of them), each to its own
/// tolerance; in `specs` order. A fit still running after
/// `max_iterations` is marked as having reached the cap.
pub fn fit_together(
    g: &GatheredSets,
    specs: Vec<FitSpec>,
    settings: &ContrastFitSettings,
) -> Vec<FitOfGene> {
    let (width, members) = (g.width, g.members_per_set);
    let kept_members = g.members();
    let sets = kept_members.number_of_sets();
    let mut fits: Vec<Running> = specs
        .into_iter()
        .map(|spec| {
            let left_out = spec.left_out;
            let (set_activity, total, curvature_bound) =
                kept_members.kept_activity_and_bound(left_out);
            let FitScale {
                step,
                gradient_step,
            } = FitScale::of(total, curvature_bound);
            Running {
                left_out,
                set_activity,
                step,
                gradient_step,
                threshold: step * settings.group_lasso_penalty,
                extrapolated: spec.start.clone(),
                gradient: vec![0f32; spec.start.len()],
                deviation: spec.start,
                momentum: 1.0,
                active: sets > 0,
            }
        })
        .collect();

    // per member of the set being scored: exp(score − the set's largest), 0
    // for a member the fit leaves out
    let mut weights = vec![0f32; members];
    for _ in 0..settings.max_iterations {
        if !fits.iter().any(|f| f.active) {
            break;
        }
        for f in fits.iter_mut().filter(|f| f.active) {
            f.gradient.iter_mut().for_each(|x| *x = 0.0);
        }
        // One pass over the sets for every running fit.
        for s in 0..sets {
            let first = s * members;
            for f in fits.iter_mut().filter(|f| f.active) {
                let set_activity = f.set_activity[s];
                if set_activity <= 0.0 {
                    continue;
                }
                for (j, w) in weights.iter_mut().enumerate() {
                    let m = first + j;
                    *w = if kept_members.keeps(f.left_out, m) {
                        let d = g.donor[m] as usize;
                        dot(
                            &f.extrapolated[d * width..(d + 1) * width],
                            g.coordinates_of(m),
                        )
                    } else {
                        f32::NEG_INFINITY
                    };
                }
                let max_score = weights.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let mut partition = 0f32;
                for w in &mut weights {
                    *w = (*w - max_score).exp();
                    partition += *w;
                }
                let activity_per_partition = set_activity / partition;
                for (j, &e) in weights.iter().enumerate() {
                    let m = first + j;
                    // a left-out member adds nothing; a kept one whose P(m)
                    // underflows to 0 still adds −activity(m) · z_m
                    if !kept_members.keeps(f.left_out, m) {
                        continue;
                    }
                    // d loss / d score(m) = set activity · P(m) − activity(m)
                    let weight = activity_per_partition * e - g.activity[m];
                    let d = g.donor[m] as usize;
                    for (x, z) in f.gradient[d * width..(d + 1) * width]
                        .iter_mut()
                        .zip(g.coordinates_of(m))
                    {
                        *x += weight * z;
                    }
                }
            }
        }
        for f in fits.iter_mut().filter(|f| f.active) {
            // the step taken in place: `gradient` becomes the next deviation
            for (x, y) in f.gradient.iter_mut().zip(&f.extrapolated) {
                *x = y - f.gradient_step * *x;
            }
            let next = &mut f.gradient;
            shrink_each_donor_row_by_group_lasso(next, width, f.threshold);
            // restart the momentum when the step goes against the gradient
            let against_gradient: f32 = f
                .extrapolated
                .iter()
                .zip(next.iter())
                .zip(&f.deviation)
                .map(|((y, n), d)| (y - n) * (n - d))
                .sum();
            let blend = if against_gradient > 0.0 {
                f.momentum = 1.0;
                0.0
            } else {
                let next_momentum = (1.0 + (1.0 + 4.0 * f.momentum * f.momentum).sqrt()) / 2.0;
                let blend = (f.momentum - 1.0) / next_momentum;
                f.momentum = next_momentum;
                blend
            };
            // the gradient mapping (y − next) / step: 0 only at an optimum
            let mapping_squared: f32 = f
                .extrapolated
                .iter()
                .zip(next.iter())
                .map(|(y, n)| (y - n) * (y - n))
                .sum::<f32>()
                / (f.step * f.step);
            for ((y, n), d) in f.extrapolated.iter_mut().zip(next.iter()).zip(&f.deviation) {
                *y = n + blend * (n - d);
            }
            std::mem::swap(&mut f.deviation, &mut f.gradient);
            if mapping_squared.sqrt() <= settings.gradient_mapping_tolerance {
                f.active = false;
            }
        }
    }
    fits.into_iter()
        .map(|f| FitOfGene {
            reached_iteration_cap: f.active,
            deviation: f.deviation,
        })
        .collect()
}

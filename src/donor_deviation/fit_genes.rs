//! Fitting every gene, with its section jackknife, in one of two ways:
//!
//! * `fit_genes_on_cpu_threads` (`--device cpu`): one gene per rayon task,
//!   `gathered_fit` (with `section_jackknife`) on the CPU;
//! * `fit_genes_on_device` (`--device cuda`): blocks of genes on the GPU,
//!   `batched_contrast_fit`, as many genes to a block as the device's free
//!   memory takes.
//!
//! Both fit a gene on the same sets (`ActivityInputs::sets_of_gene`): those
//! of the anchors near its counts that hold any of its activity, its
//! pooled counts on each unit divided by its same-section factor.

use super::batched_contrast_fit::{fit_block_of_genes, GeneRows, SetsOnDevice};
use super::contrast_fit::{
    contrast_sets_of_gene, ContrastFitSettings, ContrastSetsOfGene, UnitStates,
};
use super::gathered_fit::{fit_gene, GatheredSets};
use super::matched_other_donor_units::MatchedOtherDonorUnits;
use super::{same_section_gene_factor, IndexedSections};
use indicatif::ParallelProgressIterator;
use rayon::prelude::*;

/// One gene's fit: its deviation, and its deviation without each section
/// (in section index order).
pub(crate) struct FittedGene {
    pub deviation: super::contrast_fit::DeviationOfGene,
    pub deviation_without_section: Vec<super::contrast_fit::DeviationOfGene>,
    /// Of its full fit and refits, how many reached `--max-iterations`.
    pub fits_at_iteration_cap: usize,
}

/// What a gene's activity is read with.
pub(super) struct ActivityInputs<'a> {
    pub matched: &'a MatchedOtherDonorUnits,
    /// For every unit, the units that list it among their matches.
    pub units_matching_unit: &'a [Vec<u32>],
    pub sections: &'a IndexedSections,
}

/// One thread's scratch over all units, all 0 / false between genes.
struct GeneScratch {
    activity_of_unit: Vec<f32>,
    unit_has_signal: Vec<bool>,
}

impl ActivityInputs<'_> {
    fn number_of_units(&self) -> usize {
        self.sections.section_index_of_unit.len()
    }

    fn new_scratch(&self) -> GeneScratch {
        GeneScratch {
            activity_of_unit: vec![0f32; self.number_of_units()],
            unit_has_signal: vec![false; self.number_of_units()],
        }
    }

    /// Write a gene's activity into the scratch at its `nonzero_units`: the
    /// pooled count divided by the exp of its section's log factor.
    /// `clear_activity_of_gene` puts the scratch back to 0. Returns the units
    /// with signal (a count of their own or among their matches): the only
    /// anchors whose set can hold any activity.
    fn write_activity_of_gene(
        &self,
        nonzero_units: &[(u32, f32)],
        scratch: &mut GeneScratch,
    ) -> Vec<u32> {
        for &(unit, count) in nonzero_units {
            scratch.activity_of_unit[unit as usize] = count;
        }
        let units_with_signal = self.units_with_own_or_matched_counts(nonzero_units, scratch);
        let log_factor_of_section = same_section_gene_factor::log_factor_of_section_for_gene(
            &scratch.activity_of_unit,
            &units_with_signal,
            self.matched,
            &self.sections.section_index_of_unit,
            &self.sections.number_of_units_in_section,
        );
        for &(unit, _) in nonzero_units {
            let unit = unit as usize;
            scratch.activity_of_unit[unit] /=
                log_factor_of_section[self.sections.section_index_of_unit[unit]].exp();
        }
        units_with_signal
    }

    /// The units whose log ratio to their matches is not exactly 0 for a
    /// gene: those with a count of their own, and those with one among their
    /// matches; each once (marked in the scratch, then unmarked).
    fn units_with_own_or_matched_counts(
        &self,
        nonzero_units: &[(u32, f32)],
        scratch: &mut GeneScratch,
    ) -> Vec<u32> {
        let mut units = Vec::with_capacity(nonzero_units.len());
        for &(unit, _) in nonzero_units {
            let own_and_matching = std::iter::once(unit)
                .chain(self.units_matching_unit[unit as usize].iter().copied());
            for p in own_and_matching {
                if !scratch.unit_has_signal[p as usize] {
                    scratch.unit_has_signal[p as usize] = true;
                    units.push(p);
                }
            }
        }
        for &p in &units {
            scratch.unit_has_signal[p as usize] = false;
        }
        units
    }

    /// A gene's contrast sets, as both paths fit them: the sets of the
    /// anchors (`is_anchor`) near its counts, in unit order, that hold any
    /// of its activity. The scratch is left at 0.
    fn sets_of_gene(
        &self,
        nonzero_units: &[(u32, f32)],
        is_anchor: impl Fn(u32) -> bool,
        scratch: &mut GeneScratch,
    ) -> ContrastSetsOfGene {
        // only the anchors near the gene's counts: the sets of every other
        // anchor have no activity
        let mut anchors_with_signal = self.write_activity_of_gene(nonzero_units, scratch);
        anchors_with_signal.retain(|&u| is_anchor(u));
        anchors_with_signal.sort_unstable();
        let sets = contrast_sets_of_gene(
            &scratch.activity_of_unit,
            &anchors_with_signal,
            self.matched,
        );
        clear_activity_of_gene(nonzero_units, scratch);
        sets
    }
}

fn clear_activity_of_gene(nonzero_units: &[(u32, f32)], scratch: &mut GeneScratch) {
    for &(unit, _) in nonzero_units {
        scratch.activity_of_unit[unit as usize] = 0.0;
    }
}

/// `--device cpu`: each gene a rayon task, its full fit then its refits
/// without each section, started from it.
pub(super) fn fit_genes_on_cpu_threads(
    nonzero_units_of_gene: &[Vec<(u32, f32)>],
    inputs: &ActivityInputs,
    anchor_units: &[u32],
    states: &UnitStates,
    settings: &ContrastFitSettings,
) -> Vec<FittedGene> {
    let mut is_anchor = vec![false; inputs.number_of_units()];
    for &anchor in anchor_units {
        is_anchor[anchor as usize] = true;
    }
    nonzero_units_of_gene
        .par_iter()
        .progress_count(nonzero_units_of_gene.len() as u64)
        .map_init(
            || inputs.new_scratch(),
            |scratch, nonzero_units| {
                let sets = inputs.sets_of_gene(nonzero_units, |u| is_anchor[u as usize], scratch);
                // The gene's members gathered once, for its full fit and refits.
                let gathered =
                    GatheredSets::new(&sets, states, Some(&inputs.sections.section_index_of_unit));
                let (full_fit, refits) =
                    fit_gene(&gathered, inputs.sections.section_names.len(), settings);
                let fits_at_iteration_cap = std::iter::once(&full_fit)
                    .chain(&refits)
                    .filter(|fit| fit.reached_iteration_cap)
                    .count();
                FittedGene {
                    deviation: full_fit.deviation,
                    deviation_without_section: refits
                        .into_iter()
                        .map(|fit| fit.deviation)
                        .collect(),
                    fits_at_iteration_cap,
                }
            },
        )
        .collect()
}

/// Genes in a block at most, whatever the memory allows: it bounds the
/// block's per-item tensors and host arrays.
const MAX_GENES_PER_BLOCK: usize = 1024;

/// The device memory a block of genes may take where the device reports
/// no free memory.
const BLOCK_BYTES_WITHOUT_MEMORY_QUERY: usize = 1 << 30;

/// `--device cuda`: genes read on CPU threads (their sets and each fit's
/// step) [`MAX_GENES_PER_BLOCK`] at a time, cut into blocks of as many as
/// fit `memory_fraction` of the device's free memory, each block fitted on
/// the device.
pub(super) fn fit_genes_on_device(
    nonzero_units_of_gene: &[Vec<(u32, f32)>],
    inputs: &ActivityInputs,
    sets: &SetsOnDevice,
    settings: &ContrastFitSettings,
    memory_fraction: f32,
) -> anyhow::Result<Vec<FittedGene>> {
    let budget = match legume_numeric::candle::device::gpu_mem_info(sets.device()) {
        Some((free, _total)) => {
            (f64::from(memory_fraction.clamp(0.05, 0.95)) * free as f64) as usize
        }
        None => BLOCK_BYTES_WITHOUT_MEMORY_QUERY,
    };
    log::info!(
        "Blocks of genes within {:.0} MB of device memory, {MAX_GENES_PER_BLOCK} genes at most",
        budget as f64 / 1e6
    );
    let progress = indicatif::ProgressBar::new(nonzero_units_of_gene.len() as u64);
    let mut fitted = Vec::with_capacity(nonzero_units_of_gene.len());
    for read_together in nonzero_units_of_gene.chunks(MAX_GENES_PER_BLOCK) {
        let rows: Vec<GeneRows> = read_together
            .par_iter()
            .map_init(
                || inputs.new_scratch(),
                |scratch, nonzero_units| {
                    sets.rows_of_gene(inputs.sets_of_gene(
                        nonzero_units,
                        |u| sets.is_anchor(u),
                        scratch,
                    ))
                },
            )
            .collect();
        let bytes: Vec<u64> = rows.iter().map(|g| sets.bytes_of_gene(g) as u64).collect();
        for (lb, ub) in legume_numeric::matrix::utils::byte_budget_intervals(&bytes, budget, 1) {
            fitted.extend(fit_block_of_genes(sets, &rows[lb..ub], settings)?);
            progress.inc((ub - lb) as u64);
        }
    }
    progress.finish_and_clear();
    Ok(fitted)
}

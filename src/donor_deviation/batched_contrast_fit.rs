//! The per-gene contrast fit, for a block of genes at once on a candle
//! device: CUDA (`--device cuda`), and the CPU device, which runs the same
//! code for the tests.
//!
//! What every gene shares is built once ([`SetsOnDevice`]): each anchor
//! set's members (the anchor sample, then its matched other-donor samples),
//! with their state coordinates, donors and sections. A gene brings only
//! its sets with activity ([`GeneRows`]: the CPU path's own sets,
//! `contrast_fit::contrast_sets_of_gene`), each with its members'
//! activities, and each fit's total kept activity and step (the CPU path's
//! rule, `gathered_fit::MembersOfSets`). A sparse gene thus costs its few
//! sets, not every anchor's.
//!
//! A batch item is one (gene, fit). One FISTA iteration for all items: the
//! gradient of every running item's loss in one pass over the block's rows
//! (`contrast_gradient_op`), divided by its total activity; then, per item,
//! the group-lasso proximal step on each donor row and momentum with a
//! gradient-based restart, as in `gathered_fit::fit_together`. An item stops
//! at its own tolerance; the gradient skips it from then on, and every few
//! iterations a gene whose fits have all stopped leaves the thread blocks.
//!
//! A block runs in two phases: the genes' full fits, from 0, then their
//! refits without each section, each started from its gene's full fit (the
//! jackknife refits are exact; the start only shortens them,
//! `section_jackknife`).
//!
//! Sums on a GPU are not ordered as on a CPU, nor from one run to the
//! next, so results agree with `gathered_fit`, and between runs, to the
//! fit's tolerance, not bit for bit.

use super::contrast_fit::{ContrastFitSettings, ContrastSetsOfGene, UnitStates};
use super::contrast_gradient_op::{
    ChunkTensors, ContrastGradient, ContrastLaunch, KernelLayout, RowTensors, SetTensors,
    NO_SECTION,
};
use super::fit_genes::FittedGene;
use super::gathered_fit::{gather_members, FitScale, MembersOfSets};
use super::matched_other_donor_units::MatchedOtherDonorUnits;
use legume_numeric::candle::candle_core::{DType, Device, Tensor, D};

/// FISTA iterations between checks of which items have stopped (each check
/// copies a flag per item back from the device).
const ITERATIONS_PER_STOPPING_CHECK: usize = 10;

/// Device tensors an item keeps alive during an iteration, `[donors ×
/// width]` each: its deviation, extrapolation, momentum terms, gradient,
/// step and proximal results.
const LIVE_TENSORS_PER_ITEM: usize = 16;

/// A unit that anchors no set.
const NOT_AN_ANCHOR: u32 = u32::MAX;

/// The anchor sets every gene's fit shares, on the device, and on the host
/// what a gene's rows and steps are read from.
pub struct SetsOnDevice {
    tensors: SetTensors,
    /// For every unit, the set it anchors ([`NOT_AN_ANCHOR`] for none).
    set_of_unit: Vec<u32>,
    /// `[sets × members]`: each member's squared norm of its state
    /// coordinates, and its section.
    squared_norm: Vec<f32>,
    section: Vec<u32>,
    members_per_set: usize,
    coordinates_per_unit: usize,
    number_of_donors: usize,
    number_of_sections: usize,
    layout: KernelLayout,
    device: Device,
}

impl SetsOnDevice {
    /// The sets of `anchor_units` (each with its matched units) on
    /// `device`, each member with its section from `section_index_of_unit`,
    /// the kernel split as `layout` says; a run the layout
    /// [`KernelLayout::cannot_fit`] is refused.
    pub fn new(
        anchor_units: &[u32],
        matched: &MatchedOtherDonorUnits,
        states: &UnitStates,
        section_index_of_unit: &[usize],
        number_of_sections: usize,
        layout: KernelLayout,
        device: &Device,
    ) -> anyhow::Result<Self> {
        let members_per_set = matched.members_per_set();
        let width = states.coordinates_per_unit;
        if let Some(reason) = layout.cannot_fit(members_per_set, states.number_of_donors, width) {
            anyhow::bail!("--device cuda: {reason}");
        }
        anyhow::ensure!(
            number_of_sections < NO_SECTION as usize,
            "{number_of_sections} sections"
        );
        let mut set_of_unit = vec![NOT_AN_ANCHOR; section_index_of_unit.len()];
        for (set, &anchor) in anchor_units.iter().enumerate() {
            set_of_unit[anchor as usize] = set as u32;
        }
        let member_unit: Vec<u32> = anchor_units
            .iter()
            .flat_map(|&anchor| matched.members_of_set(anchor))
            .collect();
        let members = gather_members(&member_unit, states, Some(section_index_of_unit));
        let section = members.section.expect("sections asked for");
        let tensors = SetTensors {
            coordinates: Tensor::new(members.coordinates.as_slice(), device)?,
            donor: Tensor::new(members.donor.as_slice(), device)?,
            section: Tensor::new(section.as_slice(), device)?,
        };
        Ok(Self {
            tensors,
            set_of_unit,
            squared_norm: members.squared_norm,
            section,
            members_per_set,
            coordinates_per_unit: width,
            number_of_donors: states.number_of_donors,
            number_of_sections,
            layout,
            device: device.clone(),
        })
    }

    pub fn device(&self) -> &Device {
        &self.device
    }

    /// Whether `unit` anchors a set.
    pub fn is_anchor(&self, unit: u32) -> bool {
        self.set_of_unit[unit as usize] != NOT_AN_ANCHOR
    }

    fn block_width(&self) -> usize {
        self.number_of_donors * self.coordinates_per_unit
    }

    /// A gene's rows: its sets with activity, as the CPU path picks them
    /// (`sets`, every anchor one of ours), and the full fit's and each
    /// section's refit's [`FitScale`].
    pub fn rows_of_gene(&self, sets: ContrastSetsOfGene) -> GeneRows {
        let m = self.members_per_set;
        debug_assert_eq!(sets.members_per_set, m);
        let row_set: Vec<u32> = sets
            .member_unit
            .chunks(m)
            .map(|members| self.set_of_unit[members[0] as usize])
            .collect();
        debug_assert!(!row_set.contains(&NOT_AN_ANCHOR));
        let squared_norm = members_of_rows(&self.squared_norm, &row_set, m);
        let section = members_of_rows(&self.section, &row_set, m);
        let members = MembersOfSets {
            activity: &sets.member_activity,
            squared_norm: &squared_norm,
            section: Some(&section),
            members_per_set: m,
        };
        let scale_of_fit = std::iter::once(None)
            .chain((0..self.number_of_sections as u32).map(Some))
            .map(|left_out| {
                let (_, total, bound) = members.kept_activity_and_bound(left_out);
                FitScale::of(total, bound)
            })
            .collect();
        GeneRows {
            row_set,
            row_activity: sets.member_activity,
            scale_of_fit,
        }
    }

    /// Device bytes a gene's rows and its items take while its block is
    /// fitted.
    pub fn bytes_of_gene(&self, gene: &GeneRows) -> usize {
        let rows = gene.row_set.len() * (self.members_per_set + 1);
        let items = gene.scale_of_fit.len() * self.block_width() * LIVE_TENSORS_PER_ITEM;
        (rows + items) * std::mem::size_of::<f32>()
    }
}

/// `per_member` (`[sets × members]`) at the sets `row_set`, in their order.
fn members_of_rows<T: Copy>(per_member: &[T], row_set: &[u32], members: usize) -> Vec<T> {
    row_set
        .iter()
        .flat_map(|&s| {
            per_member[s as usize * members..(s as usize + 1) * members]
                .iter()
                .copied()
        })
        .collect()
}

/// One gene's sets with activity and its fits' scales, read on the CPU.
pub struct GeneRows {
    /// The anchor sets with any of the gene's activity.
    row_set: Vec<u32>,
    /// `[rows × members]`: the gene's activity on each member.
    row_activity: Vec<f32>,
    /// The full fit's, then each section's refit's.
    scale_of_fit: Vec<FitScale>,
}

impl GeneRows {
    fn number_of_rows(&self) -> usize {
        self.row_set.len()
    }
}

/// A block of genes' rows on the device; some gene has rows.
fn row_tensors(sets: &SetsOnDevice, genes: &[GeneRows]) -> anyhow::Result<RowTensors> {
    let rows: usize = genes.iter().map(GeneRows::number_of_rows).sum();
    anyhow::ensure!(
        rows < u32::MAX as usize,
        "{rows} rows in one block of genes"
    );
    let mut gene_row_begin = Vec::with_capacity(genes.len() + 1);
    let mut row_set = Vec::with_capacity(rows);
    let mut row_activity = Vec::with_capacity(rows * sets.members_per_set);
    gene_row_begin.push(0u32);
    for gene in genes {
        row_set.extend_from_slice(&gene.row_set);
        row_activity.extend_from_slice(&gene.row_activity);
        gene_row_begin.push(row_set.len() as u32);
    }
    Ok(RowTensors {
        gene_row_begin,
        row_set: Tensor::new(row_set.as_slice(), &sets.device)?,
        row_activity: Tensor::new(row_activity.as_slice(), &sets.device)?,
    })
}

/// The rows of each gene with a fit still running (`running`, by gene, at
/// least one with rows) cut into chunks of `rows_per_chunk`, a thread block
/// each, so a gene whose fits have all stopped takes no block.
fn chunk_tensors(
    sets: &SetsOnDevice,
    rows: &RowTensors,
    running: &[bool],
    rows_per_chunk: usize,
) -> anyhow::Result<ChunkTensors> {
    let (mut chunk_gene, mut chunk_row_begin, mut chunk_row_end) =
        (Vec::new(), Vec::new(), Vec::new());
    for (g, bounds) in rows
        .gene_row_begin
        .windows(2)
        .enumerate()
        .filter(|&(g, _)| running[g])
    {
        for begin in (bounds[0]..bounds[1]).step_by(rows_per_chunk) {
            chunk_gene.push(g as u32);
            chunk_row_begin.push(begin);
            chunk_row_end.push((begin + rows_per_chunk as u32).min(bounds[1]));
        }
    }
    let device = &sets.device;
    Ok(ChunkTensors {
        chunk_gene: Tensor::new(chunk_gene.as_slice(), device)?,
        chunk_row_begin: Tensor::new(chunk_row_begin.as_slice(), device)?,
        chunk_row_end: Tensor::new(chunk_row_end.as_slice(), device)?,
    })
}

/// Fit a block of genes: each gene's full fit, then its refits without
/// each section, with how many reached the iteration cap.
pub fn fit_block_of_genes(
    sets: &SetsOnDevice,
    genes: &[GeneRows],
    settings: &ContrastFitSettings,
) -> anyhow::Result<Vec<FittedGene>> {
    let sections = sets.number_of_sections;
    // a gene without sets is never fitted (0, as on the cpu)
    if genes.iter().all(|g| g.number_of_rows() == 0) {
        let zeros = vec![0f32; sets.block_width()];
        return Ok(genes
            .iter()
            .map(|_| FittedGene {
                deviation: zeros.clone(),
                deviation_without_section: vec![zeros.clone(); sections],
                fits_at_iteration_cap: 0,
            })
            .collect());
    }
    let rows = row_tensors(sets, genes)?;
    // phase 1: each gene's full fit, from 0
    let full_scales: Vec<FitScale> = genes.iter().map(|g| g.scale_of_fit[0]).collect();
    let full_fits = fista_on_items(sets, &rows, &[NO_SECTION], None, &full_scales, settings)?;
    let mut fits = full_fits
        .deviation
        .to_vec2::<f32>()?
        .into_iter()
        .zip(&full_fits.reached_iteration_cap)
        .map(|(deviation, &reached_cap)| FittedGene {
            deviation,
            deviation_without_section: Vec::with_capacity(sections),
            fits_at_iteration_cap: usize::from(reached_cap),
        })
        .collect::<Vec<_>>();
    // phase 2: each gene's refit without each section, from its full fit
    if sections > 0 {
        let item_gene: Vec<u32> = (0..genes.len() as u32)
            .flat_map(|g| std::iter::repeat_n(g, sections))
            .collect();
        let starts = legume_numeric::candle::fast_index::gather_rows(
            &full_fits.deviation,
            &Tensor::new(item_gene.as_slice(), &sets.device)?,
        )?;
        let refit_scales: Vec<FitScale> = genes
            .iter()
            .flat_map(|g| g.scale_of_fit[1..].iter().copied())
            .collect();
        let left_out: Vec<u32> = (0..sections as u32).collect();
        let refits = fista_on_items(
            sets,
            &rows,
            &left_out,
            Some(starts),
            &refit_scales,
            settings,
        )?;
        for ((refit, &reached_cap), &g) in refits
            .deviation
            .to_vec2::<f32>()?
            .into_iter()
            .zip(&refits.reached_iteration_cap)
            .zip(&item_gene)
        {
            let fit = &mut fits[g as usize];
            fit.deviation_without_section.push(refit);
            fit.fits_at_iteration_cap += usize::from(reached_cap);
        }
    }
    Ok(fits)
}

/// A batch's fitted items: `[items, donors × width]`, and per item whether
/// it reached `max_iterations` before converging.
struct ItemFits {
    deviation: Tensor,
    reached_iteration_cap: Vec<bool>,
}

/// FISTA on the items of a block: gene `g`'s fit `f` is item `g · fits +
/// f`, `fits = left_out.len()`, fit `f` leaving out section `left_out[f]`
/// ([`NO_SECTION`]: none), scaled by `scales[item]`, from `start` (`[items,
/// donors × width]`) or 0. A gene's fits run when it has sets, as on the
/// cpu (`gathered_fit::fit_together`); one that keeps no activity has a
/// zero gradient and shrinks to its proximal point.
fn fista_on_items(
    sets: &SetsOnDevice,
    rows: &RowTensors,
    left_out: &[u32],
    start: Option<Tensor>,
    scales: &[FitScale],
    settings: &ContrastFitSettings,
) -> anyhow::Result<ItemFits> {
    let device = &sets.device;
    let items = scales.len();
    let fits = left_out.len();
    let width = sets.coordinates_per_unit;
    let donors = sets.number_of_donors;
    let block_width = sets.block_width();
    let column = |values: Vec<f32>| Tensor::from_vec(values, (items, 1), device);
    let step = column(scales.iter().map(|s| s.step).collect())?;
    let gradient_step = column(scales.iter().map(|s| s.gradient_step).collect())?;
    let threshold = step.affine(settings.group_lasso_penalty as f64, 0.0)?;
    let left_out_of_fit = Tensor::new(left_out, device)?;
    // at least 1: `SetsOnDevice::new` refuses a layout that takes no fit
    let fits_per_launch = sets.layout.fits_per_launch(block_width);
    let rows_per_chunk = sets.layout.rows_per_chunk(fits_per_launch.min(fits));
    let launches: Vec<ContrastLaunch> = (0..fits)
        .step_by(fits_per_launch)
        .map(|fit_begin| ContrastLaunch {
            fits: fits as u32,
            fit_begin: fit_begin as u32,
            fit_count: fits_per_launch.min(fits - fit_begin) as u32,
            block_width: block_width as u32,
            width: width as u32,
            members: sets.members_per_set as u32,
            threads: sets.layout.threads as u32,
        })
        .collect();
    let mut running_genes: Vec<bool> = rows
        .gene_row_begin
        .windows(2)
        .map(|bounds| bounds[1] > bounds[0])
        .collect();
    let mut chunks = chunk_tensors(sets, rows, &running_genes, rows_per_chunk)?;
    // 1 while the item is still being fitted
    let mut active = column(
        running_genes
            .iter()
            .flat_map(|&running| std::iter::repeat_n(f32::from(u8::from(running)), fits))
            .collect(),
    )?;
    let mut deviation = match start {
        Some(start) => start,
        None => Tensor::zeros((items, block_width), DType::F32, device)?,
    };
    let mut extrapolated = deviation.clone();
    let mut momentum = Tensor::ones((items, 1), DType::F32, device)?;
    let tolerance_squared = (settings.gradient_mapping_tolerance as f64).powi(2);
    let step_tolerance = step.sqr()?.affine(tolerance_squared, 0.0)?;
    for iteration in 0..settings.max_iterations {
        let gradient = Tensor::zeros((items, block_width), DType::F32, device)?;
        for &launch in &launches {
            gradient.inplace_op1(&ContrastGradient {
                extrapolated: &extrapolated,
                active: &active,
                left_out: &left_out_of_fit,
                rows,
                chunks: &chunks,
                sets: &sets.tensors,
                launch,
            })?;
        }
        let stepped = extrapolated.sub(&gradient.broadcast_mul(&gradient_step)?)?;
        let next = shrink_each_donor_row(&stepped, &threshold, donors, width)?;
        // restart the momentum when the step goes against the gradient
        let against_gradient = extrapolated
            .sub(&next)?
            .mul(&next.sub(&deviation)?)?
            .sum_keepdim(1)?;
        let restart = against_gradient.gt(0.0)?;
        let next_momentum = momentum.sqr()?.affine(4.0, 1.0)?.sqrt()?.affine(0.5, 0.5)?;
        let blend = momentum.affine(1.0, -1.0)?.div(&next_momentum)?;
        let blend = restart.where_cond(&blend.zeros_like()?, &blend)?;
        momentum = restart.where_cond(&momentum.ones_like()?, &next_momentum)?;
        // stop at the gradient mapping (y − next) / step, 0 only at an optimum:
        // ‖y − next‖² ≤ (tolerance · step)²
        let stopped = extrapolated
            .sub(&next)?
            .sqr()?
            .sum_keepdim(1)?
            .le(&step_tolerance)?
            .to_dtype(DType::F32)?;
        // stopped items keep their coefficients; running ones take the step
        let next = blend_where_active(&next, &deviation, &active)?;
        // a stopped item's next is its deviation, so its extrapolation is too
        extrapolated = next.add(&next.sub(&deviation)?.broadcast_mul(&blend)?)?;
        deviation = next;
        active = active.mul(&stopped.affine(-1.0, 1.0)?)?;
        // every few iterations: stop when every item has, and drop the genes
        // whose fits have all stopped from the thread blocks
        if (iteration + 1) % ITERATIONS_PER_STOPPING_CHECK == 0 {
            let running = genes_running(&items_running(&active)?, fits);
            if !running.contains(&true) {
                break;
            }
            if running != running_genes {
                chunks = chunk_tensors(sets, rows, &running, rows_per_chunk)?;
                running_genes = running;
            }
        }
    }
    Ok(ItemFits {
        deviation,
        // an item still running ran out of iterations before it converged
        reached_iteration_cap: items_running(&active)?,
    })
}

/// Which items are still running, from `active` (`[items, 1]`, 1 or 0).
fn items_running(active: &Tensor) -> anyhow::Result<Vec<bool>> {
    Ok(active
        .flatten_all()?
        .to_vec1::<f32>()?
        .into_iter()
        .map(|a| a > 0.0)
        .collect())
}

/// Per gene, whether any of its `fits` items (gene-major) is running.
fn genes_running(running_of_item: &[bool], fits: usize) -> Vec<bool> {
    running_of_item
        .chunks(fits.max(1))
        .map(|of_gene| of_gene.contains(&true))
        .collect()
}

/// `value` where `active` (`[items, 1]`) is 1, `otherwise` where it is 0.
fn blend_where_active(
    value: &Tensor,
    otherwise: &Tensor,
    active: &Tensor,
) -> anyhow::Result<Tensor> {
    Ok(otherwise.add(&value.sub(otherwise)?.broadcast_mul(active)?)?)
}

/// The group-lasso proximal step on `[items, donors × width]`: each donor
/// row shrunk in norm by the item's `threshold` (`[items, 1]`), or set to 0
/// when its norm is below it.
fn shrink_each_donor_row(
    deviation: &Tensor,
    threshold: &Tensor,
    donors: usize,
    width: usize,
) -> anyhow::Result<Tensor> {
    let items = deviation.dim(0)?;
    let rows = deviation.reshape((items, donors, width))?;
    let norm = rows.sqr()?.sum_keepdim(D::Minus1)?.sqrt()?.maximum(1e-30)?;
    let keep = norm
        .broadcast_div(&threshold.unsqueeze(2)?)?
        .recip()?
        .affine(-1.0, 1.0)?
        .relu()?;
    Ok(rows
        .broadcast_mul(&keep)?
        .reshape((items, donors * width))?)
}

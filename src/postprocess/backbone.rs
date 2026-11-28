//! `--backbone`: lay the PBs out on a dynamics-preserving backbone of the
//! graph between them (DSE, Fitz-Gibbon et al. 2026; `legume_numeric`'s
//! `matrix::sparsify`) rather than on the whole graph, a sparse subgraph
//! whose diffusion follows the full graph's, slow modes first.
//!
//! The diffusion map and PHATE lay out exactly that diffusion, so they use a
//! backbone of a quarter of the edges by default (`--no-backbone` turns it
//! off); the other layouts take one only when asked. Cells (or features)
//! are still placed on the full graph. On three runs the backbone kept the
//! diffusion map and PHATE to Procrustes R² ≥ 0.98 of the full graph's at a
//! quarter of the edges; LLE, which reads each node's neighbours rather
//! than a diffusion, could lose more.
//!
//! A backbone is written beside the layout (`{out}.pb_backbone.json`,
//! `{out}.joint_pb_backbone.json`,
//! `{out}.feature_pb_backbone.json`) with the graph it came from, and taken
//! up again by the next layout of the same graph at the same fraction.
//! A joint graph (`--joint`) varies a little from run to run (its features'
//! nearest cells come from an approximate search), so its backbone is
//! usually made again.

use super::fit_layout_common::LayoutCommonArgs;
use super::fit_layout_features::LayoutTarget;
use clap::Args;
use legume_numeric::matrix::graph::{num_connected_components, AdjListGraph};
use legume_numeric::matrix::layout::Coarsened;
use legume_numeric::matrix::sparsify::{
    dse_sparsify, dse_sparsify_slow_modes, DseArgs, SlowModeArgs, Sparsified,
};
use log::{info, warn};
use std::borrow::Cow;
use std::hash::{Hash, Hasher};

type Edges = [(usize, usize, f32)];

/// The share of the edges a backbone keeps when none is given.
pub(crate) const DEFAULT_FRACTION: f32 = 0.25;

/// The layouts that use a backbone unless told not to.
const BY_DEFAULT: [&str; 2] = ["diffusion", "phate"];

/// PB graphs up to this many PBs get the exact search; larger ones the
/// slow-mode one, which needs no dense decomposition.
const EXACT_MAX_NODES: usize = 2000;

#[derive(Args, Debug, Clone, Default)]
pub struct BackboneArgs {
    #[arg(
        long,
        value_name = "FRAC",
        conflicts_with = "no_backbone",
        value_parser = fraction,
        help = "Lay the PBs out on a DSE backbone keeping FRAC of the PB graph's edges",
        long_help = "Lay the PBs out on a dynamics-preserving backbone of the graph between\n\
                     them, keeping FRAC (0 < FRAC ≤ 1) of its edges: a sparse subgraph whose\n\
                     diffusion follows the full graph's, slow modes first (DSE).\n\
                     diffusion and phate use one at 0.25 by default; the other layouts only\n\
                     when this is given. Cells are still placed on the full graph.\n\
                     About a minute per 1000 PBs, once: the backbone is written beside the\n\
                     layout ({out}.pb_backbone.json) and taken up by the next layout of the\n\
                     same graph at the same FRAC. lle reads each PB's neighbours rather than\n\
                     a diffusion, and can change more on a backbone."
    )]
    pub backbone: Option<f32>,

    #[arg(
        long,
        help = "Lay out the whole PB graph (diffusion and phate use a DSE backbone by default)"
    )]
    pub no_backbone: bool,
}

fn fraction(s: &str) -> Result<f32, String> {
    match s.parse::<f32>() {
        Ok(f) if f > 0.0 && f <= 1.0 => Ok(f),
        _ => Err(format!("{s} is not a fraction in (0, 1]")),
    }
}

impl BackboneArgs {
    /// The fraction `method` keeps, or `None` for the whole graph.
    #[must_use]
    pub fn fraction(&self, method: &str) -> Option<f32> {
        if self.no_backbone {
            return None;
        }
        self.backbone
            .or_else(|| BY_DEFAULT.contains(&method).then_some(DEFAULT_FRACTION))
    }
}

/// A backbone as written: the graph it came from and what was kept.
#[derive(serde::Serialize, serde::Deserialize)]
struct Written {
    /// The full graph's fingerprint ([`fingerprint`]).
    graph: String,
    fraction: f32,
    search: String,
    /// Φ for the exact search, Φ_k (the slowest modes only) for the
    /// slow-mode one.
    diffusion_error: f64,
    converged: bool,
    edges: Vec<(usize, usize, f32)>,
}

/// A graph's PB count and edges, hashed.
fn fingerprint(n: usize, edges: &Edges) -> String {
    let mut h = rustc_hash::FxHasher::default();
    n.hash(&mut h);
    for &(i, j, w) in edges {
        (i, j, w.to_bits()).hash(&mut h);
    }
    format!("{:016x}", h.finish())
}

/// The edges `method` lays `pbs` out on: the whole graph, or its backbone
/// (written beside the layout, or taken up from there).
pub(crate) fn backbone_edges<'a>(
    common: &LayoutCommonArgs,
    pbs: &'a Coarsened,
    method: &str,
) -> anyhow::Result<Cow<'a, Edges>> {
    // A backbone of every edge is the graph itself.
    let Some(frac) = common.backbone.fraction(method).filter(|&f| f < 1.0) else {
        return Ok(Cow::Borrowed(&pbs.pb_edges));
    };
    let (n, edges) = (pbs.n_pb(), &pbs.pb_edges[..]);
    let path = written_path(common);
    let graph = fingerprint(n, edges);
    if let Some(kept) = read_written(&path, &graph, frac) {
        info!(
            "PB backbone: {} of {} edges, from {path}",
            kept.len(),
            edges.len()
        );
        return Ok(Cow::Owned(kept));
    }
    let (found, search) = sparsify(n, edges, frac)?;
    let written = Written {
        graph,
        fraction: frac,
        search: search.into(),
        diffusion_error: found.diffusion_error,
        converged: found.converged,
        edges: found.edges,
    };
    let saved = serde_json::to_string(&written)
        .map_err(anyhow::Error::from)
        .and_then(|s| Ok(std::fs::write(&path, s)?));
    match saved {
        Ok(()) => info!("Wrote {path}"),
        Err(e) => warn!("{path}: {e}; the backbone is not kept for the next layout"),
    }
    Ok(Cow::Owned(written.edges))
}

/// Where the backbone of the layout `common` asks for is written.
fn written_path(common: &LayoutCommonArgs) -> String {
    let prefix = senna::run_manifest::out_prefix(common.out.as_deref(), &common.from);
    let which = match (common.target, common.joint) {
        (LayoutTarget::Features, _) => "feature_pb_backbone",
        (LayoutTarget::Cells, true) => "joint_pb_backbone",
        (LayoutTarget::Cells, false) => "pb_backbone",
    };
    format!("{prefix}.{which}.json")
}

/// The edges of a backbone written at `path` from the graph `graph` at
/// `frac`; `None` when none was, or of another graph or fraction.
fn read_written(path: &str, graph: &str, frac: f32) -> Option<Vec<(usize, usize, f32)>> {
    let w: Written = serde_json::from_str(&std::fs::read_to_string(path).ok()?).ok()?;
    (w.graph == graph && w.fraction == frac).then_some(w.edges)
}

/// The DSE backbone of the `n`-PB graph `edges` keeping `frac` of them (at
/// least a spanning forest), and which search found it: exact up to
/// [`EXACT_MAX_NODES`] PBs, else by the slowest modes.
fn sparsify(n: usize, edges: &Edges, frac: f32) -> anyhow::Result<(Sparsified, &'static str)> {
    let pieces = num_connected_components(&AdjListGraph::from_edges(n, edges));
    let keep = ((edges.len() as f64 * f64::from(frac)).ceil() as usize).max(n - pieces);
    let started = std::time::Instant::now();
    let (found, search) = if n <= EXACT_MAX_NODES {
        let mut args = DseArgs::keeping(keep);
        args.max_nodes = EXACT_MAX_NODES;
        (dse_sparsify(n, edges, &args)?, "exact")
    } else {
        (
            dse_sparsify_slow_modes(n, edges, &SlowModeArgs::keeping(keep))?,
            "slow_modes",
        )
    };
    info!(
        "PB backbone (DSE, {search}): {} of {} edges, error {:.4}{} in {:.1}s",
        found.edges.len(),
        edges.len(),
        found.diffusion_error,
        if found.converged {
            ""
        } else {
            " (solves not converged)"
        },
        started.elapsed().as_secs_f64()
    );
    Ok((found, search))
}

#[cfg(test)]
#[path = "backbone_tests.rs"]
mod tests;

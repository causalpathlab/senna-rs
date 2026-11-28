//! `senna layout {stress|forceatlas2|diffusion|radial}`: graph layouts of
//! the run's PBs on the graph between them (its cell kNN graph, coarsened
//! and collapsed). Each reads only that graph; cells are then placed by
//! cheap Nyström.

use super::backbone::backbone_edges;
use super::fit_layout_common::{
    finalize_viz, preprocess_layout_data, resolve_inputs, LayoutCommonArgs,
};
use super::fit_layout_features::{feature_pb_layout, LayoutTarget};
use legume_numeric::matrix::layout::{
    diffusion_map_2d_on_graph, forceatlas2_layout_2d_on_graph, radial_tree_layout_2d_on_graph,
    stress_layout_2d_on_graph, Coarsened,
};
use senna::embed_common::*;

pub(crate) type Edges = [(usize, usize, f32)];

/// Lay the run's PBs out by `layout` (given the PBs and the edges to lay
/// them out on: the graph between them, or its `--backbone`), place the
/// cells (and, with `--joint`, the features) and write it all under
/// `method`. With `--target features`, the feature embedding's PBs instead,
/// for a method that lays out features (`features_too`).
pub(crate) fn lay_out_pbs(
    common: &LayoutCommonArgs,
    method: &str,
    features_too: bool,
    layout: impl FnOnce(&Coarsened, &Edges) -> anyhow::Result<Mat>,
) -> anyhow::Result<()> {
    if common.target == LayoutTarget::Features {
        anyhow::ensure!(
            features_too,
            "`layout {method}` lays out cells only; use `layout umap`, `layout phate` or \
             `layout tsne` with --target features"
        );
        return feature_pb_layout(common, method, layout);
    }
    let mut resolved = resolve_inputs(common)?;
    let prep = preprocess_layout_data(common, &resolved)?;
    let edges = backbone_edges(common, &prep.pbs, method)?;
    let pb_coords = layout(&prep.pbs, &edges)?;
    finalize_viz(common, &mut resolved, &prep, &pb_coords, method)
}

#[derive(Args, Debug)]
pub struct LayoutStressArgs {
    #[clap(flatten)]
    common: LayoutCommonArgs,
}

pub fn fit_layout_stress(args: &LayoutStressArgs) -> anyhow::Result<()> {
    let seed = args.common.seed;
    lay_out_pbs(&args.common, "stress", false, |pbs, e| {
        Ok(stress_layout_2d_on_graph(pbs.n_pb(), e, seed))
    })
}

#[derive(Args, Debug)]
pub struct LayoutForceAtlas2Args {
    #[clap(flatten)]
    common: LayoutCommonArgs,

    #[arg(long, default_value_t = 500, help = "ForceAtlas2 iterations")]
    iterations: usize,
}

pub fn fit_layout_forceatlas2(args: &LayoutForceAtlas2Args) -> anyhow::Result<()> {
    let (iterations, seed) = (args.iterations, args.common.seed);
    lay_out_pbs(&args.common, "forceatlas2", false, |pbs, e| {
        Ok(forceatlas2_layout_2d_on_graph(
            pbs.n_pb(),
            e,
            iterations,
            seed,
        ))
    })
}

#[derive(Args, Debug)]
pub struct LayoutDiffusionArgs {
    #[clap(flatten)]
    common: LayoutCommonArgs,

    #[arg(
        long,
        default_value_t = 1,
        help = "Diffusion time t: each component is scaled by its eigenvalue to the t"
    )]
    diffusion_t: usize,
}

pub fn fit_layout_diffusion(args: &LayoutDiffusionArgs) -> anyhow::Result<()> {
    let t = args.diffusion_t;
    lay_out_pbs(&args.common, "diffusion", false, |pbs, e| {
        Ok(diffusion_map_2d_on_graph(pbs.n_pb(), e, t))
    })
}

#[derive(Args, Debug)]
pub struct LayoutRadialArgs {
    #[clap(flatten)]
    common: LayoutCommonArgs,
}

pub fn fit_layout_radial(args: &LayoutRadialArgs) -> anyhow::Result<()> {
    lay_out_pbs(&args.common, "radial", false, |pbs, e| {
        Ok(radial_tree_layout_2d_on_graph(pbs.n_pb(), e, None))
    })
}

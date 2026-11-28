//! `senna layout phate`: PHATE on the graph between the run's PBs (its cell
//! kNN graph, coarsened and collapsed). Cells placed by cheap Nyström.

use super::fit_layout_common::{LayoutCommonArgs, PhateCliArgs};
use super::fit_layout_graph::lay_out_pbs;
use legume_numeric::matrix::layout::phate_layout_2d_on_graph;
use senna::embed_common::*;

#[derive(Args, Debug)]
pub struct LayoutPhateArgs {
    #[clap(flatten)]
    common: LayoutCommonArgs,

    #[clap(flatten)]
    phate: PhateCliArgs,
}

pub fn fit_layout_phate(args: &LayoutPhateArgs) -> anyhow::Result<()> {
    // PHATE is PB-level (diffusion-MDS, O(n³) MDS): it diffuses on the
    // graph between the PBs, the run's cell graph collapsed onto them;
    // cells are then placed by Nyström.
    let phate = (&args.phate).into();
    lay_out_pbs(&args.common, "phate", true, |pbs, e| {
        Ok(phate_layout_2d_on_graph(pbs.n_pb(), e, &phate))
    })
}

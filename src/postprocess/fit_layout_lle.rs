//! `senna layout lle`: modified LLE of the run's PBs on the graph between
//! them (its cell kNN graph, coarsened and collapsed), each PB rebuilt from
//! its graph neighbours' mean features. Cells placed by cheap Nyström.

use super::fit_layout_common::LayoutCommonArgs;
use super::fit_layout_graph::lay_out_pbs;
use legume_numeric::matrix::layout::lle_layout_2d_on_graph;
use senna::embed_common::*;

#[derive(Args, Debug)]
pub struct LayoutLleArgs {
    #[clap(flatten)]
    common: LayoutCommonArgs,
}

pub fn fit_layout_lle(args: &LayoutLleArgs) -> anyhow::Result<()> {
    // PB-level, as PHATE: the PBs' mean features, their neighbours in the
    // graph between them; cells then placed by Nyström.
    lay_out_pbs(&args.common, "lle", false, |pbs, e| {
        Ok(lle_layout_2d_on_graph(&pbs.pb_features.transpose(), e))
    })
}

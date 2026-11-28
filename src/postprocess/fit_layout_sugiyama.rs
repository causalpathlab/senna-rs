//! `senna layout sugiyama`: a layered drawing of the run's PBs on the graph
//! between them (its cell kNN graph, coarsened and collapsed), top to
//! bottom from a root, layers its breadth-first levels and branches side
//! by side. Cells placed by cheap Nyström.
//!
//! The root is one end of the graph's longest path for now; a run that
//! knows its root (a lineage's start) can give it later.

use super::fit_layout_common::LayoutCommonArgs;
use super::fit_layout_graph::lay_out_pbs;
use legume_numeric::matrix::layout::sugiyama_layout_2d_on_graph;
use senna::embed_common::*;

#[derive(Args, Debug)]
pub struct LayoutSugiyamaArgs {
    #[clap(flatten)]
    common: LayoutCommonArgs,
}

pub fn fit_layout_sugiyama(args: &LayoutSugiyamaArgs) -> anyhow::Result<()> {
    lay_out_pbs(&args.common, "sugiyama", false, |pbs, e| {
        Ok(sugiyama_layout_2d_on_graph(pbs.n_pb(), e, None))
    })
}

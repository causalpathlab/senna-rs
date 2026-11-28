//! `--joint`: cells and the run's co-embedded features laid out together.
//! Both sit in one embedding (bge, simba, resolve-embedding-space), so they
//! are the columns of one table and one graph (a kNN over all of them, plus
//! each feature's nearest cells, `legume_numeric`'s
//! `joint_graph_of_columns`), coarsened into PBs as a cell graph is. Any PB
//! layout then lays those PBs out (on a `--backbone` too), and every cell
//! and feature is placed on it by Nyström. Features so pull on the map and
//! sit among the cells they belong to, rather than being placed on a
//! finished cell map. Recorded as `{method}_joint`.

use super::fit_layout_common::{CellTable, LayoutCommonArgs, ResolvedViz};
use super::fit_layout_features::read_coembedding;
use legume_numeric::matrix::layout::{coarsened_on_graph, joint_graph_of_columns, Coarsened};
use senna::embed_common::*;
use senna::run_manifest::CellSpace;

/// The run's co-embedded features, column-per-feature, in the cells' space.
pub(crate) struct FeatureTable {
    pub names: Vec<Box<str>>,
    pub features_kn: Mat,
}

impl FeatureTable {
    /// The run's feature co-embedding, for a joint layout of cells of
    /// `dims` dimensions; refused for a run that has none in their space.
    pub(crate) fn read(resolved: &ResolvedViz, dims: usize) -> anyhow::Result<Self> {
        let kind = resolved.manifest.kind;
        anyhow::ensure!(
            kind.cell_space() == CellSpace::Embedding,
            "--joint needs a run whose cells and features share one embedding \
             (bge, simba, resolve-embedding-space), not a `{kind}` run"
        );
        anyhow::ensure!(
            resolved.manifest.outputs.feature_coembedding.is_some(),
            "--joint needs the run's feature co-embedding (outputs.feature_coembedding), in \
             the cells' space; this run has none"
        );
        let (names, coembed_dh) =
            read_coembedding(&resolved.manifest, &resolved.manifest_path, dims)?.ok_or_else(
                || {
                    anyhow::anyhow!(
                        "--joint: the run's feature co-embedding is not as wide as the cell \
                         table laid out ({dims} dims), so they share no space"
                    )
                },
            )?;
        Ok(Self {
            names,
            features_kn: coembed_dh.transpose(),
        })
    }

    /// The features `keep` keeps, in order.
    pub(crate) fn keep_cols(&self, keep: impl Fn(usize) -> bool) -> Self {
        let cols: Vec<usize> = (0..self.names.len()).filter(|&f| keep(f)).collect();
        Self {
            names: cols.iter().map(|&f| self.names[f].clone()).collect(),
            features_kn: self.features_kn.select_columns(&cols),
        }
    }
}

/// A joint layout's features and the table its PBs group and place: the
/// cells' columns, then the features'.
pub(crate) struct Joint {
    pub features: FeatureTable,
    pub table_kn: Mat,
}

/// Cells and features grouped into `--n-landmarks` PBs on their joint graph,
/// a PB's membership over the cells then the features, and the table of
/// both (cells first).
pub(crate) fn joint_pbs(
    cells: &CellTable,
    features: &FeatureTable,
    args: &LayoutCommonArgs,
) -> anyhow::Result<(Coarsened, Mat)> {
    let (joint_kn, edges) = joint_graph_of_columns(
        &cells.cells_kn,
        &features.features_kn,
        args.knn,
        args.block_size.unwrap_or(1000),
    )?;
    let n = joint_kn.ncols();
    info!(
        "PBs: {} cells and {} features coarsened together to {}",
        cells.cells_kn.ncols(),
        features.features_kn.ncols(),
        args.n_landmarks.min(n)
    );
    let pbs = coarsened_on_graph(&joint_kn, &edges, args.n_landmarks.min(n).max(1), args.seed);
    info!("PB graph: {} PBs, {} edges", pbs.n_pb(), pbs.pb_edges.len());
    Ok((pbs, joint_kn))
}

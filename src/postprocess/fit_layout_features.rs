//! Feature (gene) layouts for `senna layout`.
//!
//! Two views, both keyed by layout method in `manifest.layout.methods`:
//!
//! - **features on the cell map**: after a cell layout, each feature in
//!   `feature_coembedding` (genes averaged onto the cell manifold, same H-space
//!   as the cell embedding) is placed by the same Nyström kernel that places
//!   cells, against a subsample of the just-laid-out cells. Runs automatically
//!   for embedding runs that wrote a co-embed; no flag.
//! - **features on their own** (`--target features`): the feature embedding ρ
//!   laid out by the cells' own route — its kNN graph coarsened to
//!   `--n-landmarks` PBs, the method run on the graph between them, every
//!   feature placed by Nyström ([`feature_pb_layout`]). Gene-gene structure
//!   only; needs no count data.

use super::fit_layout_common::{coarsen_columns, LayoutCommonArgs};
use legume_numeric::matrix::layout::{project_cells_nystrom, Coarsened};
use rand::rngs::SmallRng;
use rand::SeedableRng;
use senna::embed_common::*;
use senna::run_manifest::{
    self, manifest_dir, rel_to_manifest, CellSpace, LayoutEntry, RunManifest,
};
use std::path::{Path, PathBuf};

/// Which table of a run's features a feature map or feature clustering reads.
#[derive(ValueEnum, Clone, Copy, Debug, Default, PartialEq, Eq)]
#[clap(rename_all = "kebab-case")]
pub enum FeatureSpace {
    /// The co-embedding when the run wrote one, else ρ.
    #[default]
    Auto,
    /// The co-embedding: each feature where the cells it is active in are,
    /// so neighbouring features are active in the same cells.
    Coembedding,
    /// The feature embedding ρ as trained.
    Rho,
}

/// Which axis `senna layout` lays out.
#[derive(ValueEnum, Clone, Copy, Debug, PartialEq, Eq, Default)]
#[clap(rename_all = "kebab-case")]
pub enum LayoutTarget {
    /// Cells (the default). Embedding runs with a co-embed also get their
    /// features placed on the resulting cell map.
    #[default]
    Cells,
    /// The feature embedding ρ on its own; reads only the manifest.
    Features,
}

/// Cells used as Nyström landmarks when placing features on a cell map.
/// Each feature is compared against every landmark, so this bounds the cost
/// at D × this × H.
const FEATURE_ON_CELL_LANDMARKS: usize = 5000;

fn write_xy(path: &str, names: &[Box<str>], coords: &Mat, row_label: &str) -> anyhow::Result<()> {
    let cols: Vec<Box<str>> = vec!["x".into(), "y".into()];
    coords.to_parquet_with_names(path, (Some(names), Some(row_label)), Some(&cols))?;
    Ok(())
}

/// The run's feature co-embedding (`features × dims`) and its feature names,
/// when it has one in the cells' space: an embedding run whose co-embed has
/// the `dims` of the cell table. Each row is unit length, as the cells are.
/// `None` otherwise (topic/SVD runs, interrupted embedding runs, a layout
/// that ran on a projection instead of Z).
pub(crate) fn read_coembedding(
    m: &RunManifest,
    mp: &Path,
    dims: usize,
) -> anyhow::Result<Option<(Vec<Box<str>>, Mat)>> {
    if m.kind.cell_space() != CellSpace::Embedding {
        return Ok(None);
    }
    let Some(rel) = m.outputs.feature_coembedding.as_deref() else {
        return Ok(None);
    };
    let dir = manifest_dir(mp);
    let path = run_manifest::resolve(dir, rel);
    anyhow::ensure!(
        path.exists(),
        "the run's feature co-embedding is recorded at {}, which is not here",
        path.display()
    );
    let (feature_names, coembed_dh) = read_feature_rows(m, dir, FeatureSpace::Coembedding)?;
    if coembed_dh.ncols() != dims {
        log::warn!(
            "feature co-embed has {} dims but the cell layout ran on {dims}; \
             skipping features",
            coembed_dh.ncols(),
        );
        return Ok(None);
    }
    Ok(Some((feature_names, coembed_dh)))
}

/// Write features' coordinates on the `method` cell map. Returns the path.
pub(crate) fn write_features_on_cells(
    out: &str,
    method: &str,
    names: &[Box<str>],
    coords: &Mat,
) -> anyhow::Result<String> {
    let out_path = format!("{out}.{method}.feature_on_cell_coords.parquet");
    write_xy(&out_path, names, coords, "feature")?;
    info!("Saved {out_path}");
    Ok(out_path)
}

/// Place `feature_coembedding` on a finished cell layout.
///
/// `cell_feat_kn` is the (H × N) cell table the layout was computed from and
/// `cell_coords` its (N × 2) result. Returns the written path, or `None` when
/// the run has no co-embed in the same space (topic/SVD runs, interrupted
/// embedding runs, or a layout that ran on a projection instead of Z).
pub(crate) fn place_features_on_cells(
    args: &LayoutCommonArgs,
    manifest: &RunManifest,
    manifest_path: &Path,
    out: &str,
    method: &str,
    cell_feat_kn: &Mat,
    cell_coords: &Mat,
) -> anyhow::Result<Option<String>> {
    // Features are extra here: without the co-embedding the cell layout
    // still stands.
    let Some((feature_names, coembed_dh)) =
        read_coembedding(manifest, manifest_path, cell_feat_kn.nrows()).unwrap_or_else(|e| {
            log::warn!("{e}; features not placed");
            None
        })
    else {
        return Ok(None);
    };

    // Landmarks: a seeded subsample of cells with finite coordinates.
    let finite: Vec<usize> = (0..cell_coords.nrows())
        .filter(|&i| cell_coords[(i, 0)].is_finite() && cell_coords[(i, 1)].is_finite())
        .collect();
    if finite.is_empty() {
        return Ok(None);
    }
    let mut rng = SmallRng::seed_from_u64(args.seed);
    let cells: Vec<usize> = rand::seq::index::sample(
        &mut rng,
        finite.len(),
        FEATURE_ON_CELL_LANDMARKS.min(finite.len()),
    )
    .into_iter()
    .map(|i| finite[i])
    .collect();
    let landmark_kp = cell_feat_kn.select_columns(&cells);
    let landmark_xy = cell_coords.select_rows(&cells);

    info!(
        "Placing {} features on the {method} cell map ({} landmark cells)",
        feature_names.len(),
        cells.len()
    );
    let coords = project_cells_nystrom(
        &coembed_dh.transpose(),
        &landmark_kp,
        &landmark_xy,
        args.knn,
        args.kernel_alpha,
    );

    write_features_on_cells(out, method, &feature_names, &coords).map(Some)
}

/// Input for `--target features`: the feature embedding, one column per
/// feature, L2-normalized so the kNN graph is cosine.
pub(crate) struct FeatureLayoutInput {
    pub manifest: RunManifest,
    pub manifest_path: PathBuf,
    pub manifest_dir: PathBuf,
    pub out: String,
    pub names: Vec<Box<str>>,
    pub feat_kn: Mat,
}

/// A run's feature embedding ρ, one L2-normalized row per feature, so dot
/// products are cosines: what feature layouts, feature clusters and the
/// viewer's nearest features all compare.
pub(crate) fn read_feature_rows(
    manifest: &RunManifest,
    dir: &Path,
    space: FeatureSpace,
) -> anyhow::Result<(Vec<Box<str>>, Mat)> {
    let coembedding = manifest.outputs.feature_coembedding.as_deref();
    let (path, from) = match (space, coembedding) {
        (FeatureSpace::Rho, _) | (FeatureSpace::Auto, None) => {
            let (rho, _bias) = run_manifest::resolve_feature_embedding_for(manifest, dir)?;
            (rho, "ρ")
        }
        (_, Some(rel)) => (
            run_manifest::resolve(dir, rel)
                .to_string_lossy()
                .into_owned(),
            "co-embedding",
        ),
        (FeatureSpace::Coembedding, None) => {
            anyhow::bail!("this run has no feature co-embedding; --feature-space rho uses its ρ")
        }
    };
    let MatWithNames { rows, mut mat, .. } = Mat::from_parquet_with_row_names(&path, Some(0))?;
    let non_finite = mat.iter().filter(|v| !v.is_finite()).count();
    anyhow::ensure!(
        non_finite == 0,
        "{path}: {non_finite} of {} entries of the {from} are not finite; refit the run",
        mat.len()
    );
    l2_normalize_rows_inplace(&mut mat);
    info!(
        "Features: {} × {} dims, the {from} in {path} (cosine)",
        mat.nrows(),
        mat.ncols()
    );
    Ok((rows, mat))
}

pub(crate) fn load_feature_layout_input(
    args: &LayoutCommonArgs,
) -> anyhow::Result<FeatureLayoutInput> {
    let manifest_path = PathBuf::from(args.from.as_ref());
    let (manifest, dir) = RunManifest::load(&manifest_path)?;
    let (names, rows) = read_feature_rows(&manifest, &dir, args.feature_space)?;

    let out = run_manifest::out_prefix(args.out.as_deref(), &args.from);
    mkdir_parent(&out)?;

    let feat_kn = rows.transpose();

    Ok(FeatureLayoutInput {
        manifest,
        manifest_path,
        manifest_dir: dir,
        out,
        names,
        feat_kn,
    })
}

/// `senna layout {method} --target features`, the way cells are laid out:
/// the features' cosine kNN graph coarsened to `--n-landmarks` PBs,
/// `layout_pbs` placing the PBs from the graph between them, every feature
/// then placed by Nyström against the PBs' mean rows, and the result written
/// and recorded. The method's cost follows the PB count, not the tens of
/// thousands of features.
pub(crate) fn feature_pb_layout(
    args: &LayoutCommonArgs,
    method: &str,
    layout_pbs: impl FnOnce(&Coarsened, &[(usize, usize, f32)]) -> anyhow::Result<Mat>,
) -> anyhow::Result<()> {
    anyhow::ensure!(
        !args.joint,
        "--joint lays out cells and features together; drop --target features for it"
    );
    let ignored = cell_only_flags_given(args);
    anyhow::ensure!(
        ignored.is_empty(),
        "--target features lays out the run's feature rows, so {} cannot apply; drop {}",
        ignored.join(", "),
        if ignored.len() == 1 { "it" } else { "them" }
    );
    let mut input = load_feature_layout_input(args)?;
    let n = input.feat_kn.ncols();
    anyhow::ensure!(n > 0, "the run's feature table has no rows to lay out");
    let pbs = coarsen_columns(&input.feat_kn, args)?;
    info!(
        "Feature PBs: {n} features coarsened to {} ({} edges)",
        pbs.n_pb(),
        pbs.pb_edges.len()
    );
    let edges = super::backbone::backbone_edges(args, &pbs, method)?;
    let pb_coords = layout_pbs(&pbs, &edges)?;
    let coords = pbs.place_cells(
        &input.feat_kn,
        &pb_coords,
        args.place_knn,
        args.kernel_alpha,
    );
    info!("Placed {n} features by Nyström");
    write_feature_layout(&mut input, method, &coords)
}

/// The cell-side flags a `--target features` layout would ignore, by name,
/// when set off their defaults: they trim, cut, sort, colour or temper cells,
/// and a feature layout has none.
pub(crate) fn cell_only_flags_given(args: &LayoutCommonArgs) -> Vec<&'static str> {
    use super::fit_layout_common::{
        OutlierCut, DEFAULT_PB_COVERAGE, DEFAULT_SORT_DIM, DEFAULT_THETA_TEMPERATURE,
        DEFAULT_TRIM_MADS,
    };
    let given = [
        (args.sort_dim != DEFAULT_SORT_DIM, "--sort-dim"),
        (args.trim_cell_mads != DEFAULT_TRIM_MADS, "--trim-cell-mads"),
        (args.pb_coverage != DEFAULT_PB_COVERAGE, "--pb-coverage"),
        (args.clusters.is_some(), "--clusters"),
        (args.drop_outliers != OutlierCut::Auto, "--drop-outliers"),
        (args.drop_cells.is_some(), "--drop-cells"),
        (
            args.theta_temperature != DEFAULT_THETA_TEMPERATURE,
            "--theta-temperature",
        ),
    ];
    given
        .into_iter()
        .filter_map(|(set, name)| set.then_some(name))
        .collect()
}

/// Write a `--target features` result and record it under
/// `manifest.layout.methods[method].feature_coords`. Cell slots are untouched.
pub(crate) fn write_feature_layout(
    input: &mut FeatureLayoutInput,
    method: &str,
    coords: &Mat,
) -> anyhow::Result<()> {
    let out_path = format!("{}.{method}.feature_coords.parquet", input.out);
    write_xy(&out_path, &input.names, coords, "feature")?;
    info!("Saved {out_path}");

    if !run_manifest::outputs_beside(&input.manifest_path, &input.out) {
        info!(
            "--out {} is outside the run's directory: {} is left as it was",
            input.out,
            input.manifest_path.display()
        );
        return Ok(());
    }
    let rel = rel_to_manifest(&input.manifest_dir, &out_path);
    input
        .manifest
        .layout
        .methods
        .entry(method.to_string())
        .or_default()
        .feature_coords = Some(rel);
    input.manifest.save(&input.manifest_path)
}

/// Record a cell layout under `manifest.layout.methods[method]` and point the
/// top-level slots at it. `written` holds the paths just written (as written;
/// they are made manifest-relative here). A feature layout already recorded
/// for the method is kept. A `pb_gene_mean` recorded by an older senna is
/// dropped: its PBs are not the new layout's.
pub(crate) fn record_cell_layout(
    manifest: &mut RunManifest,
    manifest_path: &Path,
    method: &str,
    written: &LayoutEntry,
) -> anyhow::Result<()> {
    let dir = manifest_dir(manifest_path);
    let rel = |p: &Option<String>| p.as_deref().map(|p| rel_to_manifest(dir, p));

    let layout = &mut manifest.layout;
    layout.cell_coords = rel(&written.cell_coords);
    // A cell-level layout has no pb_coords, so the slot is cleared; callers that
    // need PB-level coords must branch on `kind`.
    layout.pb_coords = rel(&written.pb_coords);
    layout.pb_gene_mean = None;
    layout.current = Some(method.to_string());

    let prev = layout.methods.remove(method).unwrap_or_default();
    layout.methods.insert(
        method.to_string(),
        LayoutEntry {
            cell_coords: rel(&written.cell_coords),
            pb_coords: rel(&written.pb_coords),
            feature_on_cell_coords: rel(&written.feature_on_cell_coords),
            feature_coords: prev.feature_coords,
        },
    );
    manifest.save(manifest_path)
}

#[cfg(test)]
mod tests {
    use super::*;
    use senna::run_manifest::RunKind;

    fn common(extra: &[&str]) -> LayoutCommonArgs {
        #[derive(clap::Parser)]
        struct Cli {
            #[command(flatten)]
            common: LayoutCommonArgs,
        }
        let argv = ["layout", "--from", "r.senna.json"].iter().chain(extra);
        <Cli as clap::Parser>::try_parse_from(argv).unwrap().common
    }

    /// A feature layout has no cells to trim, cut or colour, so the flags that
    /// do that are named back to the user instead of being dropped.
    #[test]
    fn a_feature_layout_names_the_cell_flags_it_would_ignore() {
        assert!(cell_only_flags_given(&common(&[])).is_empty());
        let given = cell_only_flags_given(&common(&["--sort-dim", "4", "--clusters", "c.tsv"]));
        assert_eq!(given, ["--sort-dim", "--clusters"]);
    }

    #[test]
    fn the_coembedding_is_read_onto_the_cells_unit_sphere() {
        let dir = tempfile::tempdir().unwrap();
        let m = run_with_tables(dir.path(), true);
        let (names, c) = read_coembedding(&m, &dir.path().join("r.senna.json"), 2)
            .unwrap()
            .unwrap();
        assert_eq!(names.len(), 3);
        for row in c.row_iter() {
            assert!((row.norm() - 1.0).abs() < 1e-6, "{row}");
        }
        // g2 was (5, 0): its direction is kept.
        assert!((c[(1, 0)] - 1.0).abs() < 1e-6 && c[(1, 1)].abs() < 1e-6);
    }

    /// A bge run in `dir` with a ρ table and, if asked, a co-embedding whose
    /// row g2 points another way, so a read tells which table it came from.
    fn run_with_tables(dir: &Path, coembedding: bool) -> RunManifest {
        let names: Vec<Box<str>> = ["g1", "g2", "g3"].map(Into::into).to_vec();
        let cols: Vec<Box<str>> = ["h1", "h2"].map(Into::into).to_vec();
        let write = |file: &str, v: f32| {
            let mut m = Mat::from_element(3, 2, v);
            m[(1, 0)] = 0.0; // not every row the same direction
            m.to_parquet_with_names(
                &dir.join(file).to_string_lossy(),
                (Some(&names), Some("feature")),
                Some(&cols),
            )
            .unwrap();
        };
        let mut m = RunManifest::new(RunKind::Bge, "r");
        write("r.feature_embedding.parquet", 1.0);
        m.outputs.feature_embedding = Some("r.feature_embedding.parquet".into());
        if coembedding {
            // Row g2 points another way than in ρ: (5, 0) here, (0, 1) there.
            let mut c = Mat::from_element(3, 2, 2.0);
            c[(1, 0)] = 5.0;
            c[(1, 1)] = 0.0;
            c.to_parquet_with_names(
                &dir.join("r.feature_coembedding.parquet").to_string_lossy(),
                (Some(&names), Some("feature")),
                Some(&cols),
            )
            .unwrap();
            m.outputs.feature_coembedding = Some("r.feature_coembedding.parquet".into());
        }
        m
    }

    #[test]
    fn a_run_with_a_coembedding_lays_out_and_clusters_genes_on_it() {
        let dir = tempfile::tempdir().unwrap();
        let m = run_with_tables(dir.path(), true);
        let read = |space| read_feature_rows(&m, dir.path(), space).unwrap();
        let (names, rows) = read(FeatureSpace::Auto);
        assert_eq!(names.len(), 3);
        // Auto is the co-embedding, which g2 tells apart from ρ.
        assert_eq!(rows, read(FeatureSpace::Coembedding).1);
        assert_ne!(rows, read(FeatureSpace::Rho).1);
    }

    #[test]
    fn a_run_without_one_uses_rho_unless_the_coembedding_is_asked_for() {
        let dir = tempfile::tempdir().unwrap();
        let m = run_with_tables(dir.path(), false);
        let read = |space| read_feature_rows(&m, dir.path(), space).unwrap().1;
        assert_eq!(read(FeatureSpace::Auto), read(FeatureSpace::Rho));
        let err = read_feature_rows(&m, dir.path(), FeatureSpace::Coembedding).unwrap_err();
        assert!(err.to_string().contains("no feature co-embedding"), "{err}");
    }

    #[test]
    fn rerunning_a_cell_layout_keeps_that_methods_feature_layout() {
        let dir = tempfile::tempdir().unwrap();
        let mp = dir.path().join("r.senna.json");
        // The files must exist: paths are made manifest-relative through
        // `canonicalize`, as they are after a real layout writes them.
        let p = |s: &str| {
            let path = dir.path().join(s);
            std::fs::write(&path, b"").unwrap();
            path.to_string_lossy().into_owned()
        };
        let mut m = RunManifest::new(RunKind::Bge, "r");
        m.layout.methods.insert(
            "umap".into(),
            LayoutEntry {
                feature_coords: Some("r.umap.feature_coords.parquet".into()),
                ..Default::default()
            },
        );

        let written = LayoutEntry {
            cell_coords: Some(p("r.phate.cell_coords.parquet")),
            ..Default::default()
        };
        record_cell_layout(&mut m, &mp, "phate", &written).unwrap();
        let written = LayoutEntry {
            cell_coords: Some(p("r.umap.cell_coords.parquet")),
            ..Default::default()
        };
        record_cell_layout(&mut m, &mp, "umap", &written).unwrap();

        let umap = &m.layout.methods["umap"];
        assert_eq!(
            umap.cell_coords.as_deref(),
            Some("r.umap.cell_coords.parquet")
        );
        assert_eq!(
            umap.feature_coords.as_deref(),
            Some("r.umap.feature_coords.parquet")
        );
        assert!(m.layout.methods.contains_key("phate"));
        assert_eq!(m.layout.current.as_deref(), Some("umap"));
        assert_eq!(
            m.layout.cell_coords.as_deref(),
            Some("r.umap.cell_coords.parquet")
        );
    }
}

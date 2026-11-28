use super::*;
use senna::run_manifest;
use std::path::PathBuf;

/// A run at `from` with cells and a feature embedding.
fn target(from: &str) -> Target {
    Target {
        from: from.into(),
        out: run_manifest::derive_out_prefix(from),
        latent: None,
        has_cells: true,
        has_features: true,
        has_coembedding: false,
    }
}

fn layout(v: Value) -> Result<Task> {
    let a: LayoutArgs = parse(v)?;
    layout_task(&a, &target(&a.run)).map(|(task, _)| task)
}

#[test]
fn layout_lays_out_the_run_in_its_own_prefix_with_the_flags_given() {
    let t =
        layout(json!({"run": "d/r.senna.json", "method": "umap", "flags": {"knn": 30}})).unwrap();
    assert_eq!(
        t.argv,
        [
            "layout",
            "umap",
            "--from",
            "d/r.senna.json",
            "--out",
            "d/r",
            "--knn=30"
        ]
    );
    assert_eq!(
        t.made,
        [("coords", PathBuf::from("d/r.umap.cell_coords.parquet"))]
    );
    let f =
        layout(json!({"run": "r.senna.json", "method": "phate", "target": "features"})).unwrap();
    assert_eq!(
        f.argv,
        [
            "layout",
            "phate",
            "--target",
            "features",
            "--from",
            "r.senna.json",
            "--out",
            "r"
        ]
    );
    assert_eq!(
        f.made,
        [("coords", PathBuf::from("r.phate.feature_coords.parquet"))]
    );
}

#[test]
fn a_layout_senna_would_refuse_is_refused_before_it_runs() {
    let umap = |extra: Value| {
        let mut v = json!({"run": "r.senna.json", "method": "umap"});
        v.as_object_mut()
            .unwrap()
            .extend(extra.as_object().unwrap().clone());
        v
    };
    for (bad, said) in [
        // Not one of phate's flags.
        (
            json!({"run": "r.senna.json", "method": "phate", "flags": {"umap-min-dist": 0.5}}),
            "--umap-min-dist",
        ),
        // The kernel's range, checked on the parsed command line.
        (
            umap(json!({"flags": {"umap-min-dist": 0.5, "umap-spread": 0.3}})),
            "min_dist",
        ),
        // The run and its out are the tool's own.
        (umap(json!({"flags": {"out": "x"}})), "as `run`"),
        (umap(json!({"flags": {"no-such-flag": true}})), "run_help"),
        // A method senna lacks for its points.
        (json!({"run": "r.senna.json", "method": "pca"}), ""),
        (
            json!({"run": "r.senna.json", "method": "lle", "target": "features"}),
            "tsne, umap, phate",
        ),
    ] {
        let e = format!("{:#}", layout(bad.clone()).unwrap_err());
        assert!(e.contains(said), "{bad}: {e}");
    }
    let t = layout(umap(
        json!({"flags": {"umap-spread": 2.0, "umap-min-dist": 1.5}}),
    ))
    .unwrap();
    assert_eq!(t.argv[6..], ["--umap-spread=2.0", "--umap-min-dist=1.5"]);
}

#[test]
fn a_joint_flag_lays_out_cells_and_features_together_as_method_joint() {
    let t = layout(json!({"run": "d/r.senna.json", "method": "phate", "joint": true})).unwrap();
    assert_eq!(t.argv.iter().filter(|a| *a == "--joint").count(), 1);
    assert!(t.made[0].1.ends_with("r.phate_joint.cell_coords.parquet"));
    assert_eq!(t.summary, "senna layout phate_joint of d/r.senna.json");
    // A joint flag that is not a bool, or joint with the feature embedding:
    // refused.
    assert!(layout(json!({"run": "d/r.senna.json", "method": "phate", "joint": "yes"})).is_err());
    assert!(layout(json!({
        "run": "d/r.senna.json",
        "method": "phate",
        "target": "features",
        "joint": true
    }))
    .is_err());
}

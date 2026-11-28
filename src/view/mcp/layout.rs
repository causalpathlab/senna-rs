//! `run_layout`: a run laid out again with the settings given.

use super::flags;
use super::jobs::{one_of, senna_parses, Task};
use super::parse;
use crate::view::recompute::{Step, Target};
use anyhow::{ensure, Context, Result};
use legume_mcp::{Call, Content, ToolSpec, Why};
use legume_numeric::matrix::umap::{MIN_DIST, SPREAD};
use serde::Deserialize;
use serde_json::{json, Map, Value};

/// A layout tool's call; `None` for another family's.
pub(super) fn call(
    name: &str,
    args: &Value,
    cx: &Call,
    why: Option<&Why>,
) -> Result<Option<Vec<Content>>> {
    Ok(Some(match name {
        "run_layout" => run_layout(parse(args.clone())?, cx, why)?,
        _ => return Ok(None),
    }))
}

#[derive(Deserialize, Clone, Copy, Default)]
#[serde(rename_all = "lowercase")]
enum LayoutTarget {
    #[default]
    Cells,
    Features,
}

impl LayoutTarget {
    fn step(self) -> Step {
        match self {
            Self::Cells => Step::CellLayout,
            Self::Features => Step::FeatureLayout,
        }
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct LayoutArgs {
    run: String,
    method: String,
    #[serde(default)]
    target: LayoutTarget,
    /// Cells and the run's co-embedded features together.
    #[serde(default)]
    joint: bool,
    #[serde(default)]
    flags: Map<String, Value>,
}

/// `senna layout {method} …` as `view_open` lays out the run `t`, with
/// the flags given.
/// Also the map it makes: the method, or `{method}_joint`.
fn layout_task(a: &LayoutArgs, t: &Target) -> Result<(Task, String)> {
    // Cells and features together is its own step: it passes --joint and
    // names what it makes `{method}_joint`.
    ensure!(
        !(a.joint && matches!(a.target, LayoutTarget::Features)),
        "joint lays out cells and features together; leave target at cells"
    );
    let step = if a.joint {
        Step::JointLayout
    } else {
        a.target.step()
    };
    one_of(&a.method, step.settings())
        .with_context(|| format!("senna's {} methods", step.label()))?;
    let flags = flags::words(&format!("layout {}", a.method), &a.flags)?;
    let mut argv = step.argv(t, &a.method);
    argv.extend(flags);
    // The kernel's range too, which clap leaves to the layout.
    if let crate::Commands::Layout {
        cmd: crate::LayoutCmd::Umap(umap),
    } = senna_parses(&argv)?.commands
    {
        umap.umap_layout_args()?;
    }
    let made = step.outputs(t, &a.method).remove(0);
    let map = step
        .shows(&a.method)
        .map_or_else(|| a.method.clone(), |(m, _)| m);
    let task = Task {
        argv,
        made: vec![("coords", made.into())],
        summary: format!("senna layout {map} of {}", a.run),
    };
    Ok((task, map))
}

/// The run laid out again with the flags given, replacing that method's
/// layout. Always run, as the flags are the point, and recorded with no
/// outputs, so without a guard: a replay redoes it after any earlier
/// layout of the method. Its file is held and checked here instead, and
/// gets no row in results/INDEX.tsv (legume-mcp records no step that
/// replaces its outputs).
fn run_layout(a: LayoutArgs, cx: &Call, why: Option<&Why>) -> Result<Vec<Content>> {
    let (task, map) = layout_task(&a, &Target::load(&a.run)?)?;
    let outputs = task.outputs();
    cx.ensure_free(&outputs)?;
    task.run(false, cx, why)?;
    ensure!(
        outputs[0].exists(),
        "senna layout ended without {}",
        outputs[0].display()
    );
    let mut done = task.named();
    done["ran"] = json!(true);
    done["note"] = json!(format!("view_open the run with map {map} to see it"));
    Ok(vec![Content::Json(done)])
}

pub(super) fn specs() -> Vec<ToolSpec> {
    let spec = ToolSpec::new;
    let (cells, features) = (
        Step::CellLayout.settings().join(", "),
        Step::FeatureLayout.settings().join(", "),
    );
    vec![spec(
        "run_layout",
        &format!(
            "Lay out a run again with the settings given, as `senna layout {{method}} --from \
             {{run}} {{flags}}`, replacing that method's layout in the run: cells by {cells}, \
             the feature embedding by {features} (e.g. umap with flags {{\"umap-min-dist\": \
             0.5, \"knn\": 30}}; umap-min-dist and umap-spread are umap-learn's min_dist and \
             spread, the first in [0, spread] [defaults {MIN_DIST} and {SPREAD} when the other \
             is given], and with neither the layout is t-UMAP). Writes \
             {{run}}.{{method}}.cell_coords.parquet (or feature_coords). joint lays out \
             cells and the run's co-embedded features together (bge, simba), written as \
             {{method}}_joint; flags {{\"backbone\": 0.25}} lay the PBs \
             out on a DSE backbone keeping that share of the PB graph's edges, which \
             diffusion and phate use by default ({{\"no-backbone\": true}} turns it off). \
             Always runs. Then view_open the run with that map to see it."
        ),
        json!({
            "type": "object",
            "properties": {
                "run": {"type": "string", "description": "Run manifest ({out}.senna.json)"},
                "method": {"enum": Step::CellLayout.settings(), "description": format!("Layout method; the feature embedding takes {features}")},
                "target": {"enum": ["cells", "features"], "description": "Lay out the cells, or the feature embedding on its own [default: cells]"},
                "joint": {"type": "boolean", "description": "Lay out cells and the run's co-embedded features together, as {method}_joint (cells only) [default: false]"},
                "flags": flags::property("senna layout {method}", r#"{"umap-min-dist": 0.5, "knn": 30}"#),
            },
            "required": ["run", "method"],
            "additionalProperties": false,
        }),
    )]
}

#[cfg(test)]
#[path = "../tests/mcp_layout.rs"]
mod tests;

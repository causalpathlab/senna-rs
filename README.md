# senna

Stochastic embedding with nearest-neighbourhood adjustment.

**Install:** `cargo install senna-rs` (binary: `senna`).

Annotation, lineage, pseudotime, and plots live in [`lupin`](https://github.com/causalpathlab/lupin-rs); layout/clustering stay here.

**Set up fits in the terminal:** `senna run [DIR]` lets you pick data files and the batch labels of each, queue several methods (topic, masked-topic, masked-vae, masked-sbp, vae, svd, bge, simba, rbm, ode), and change any of their flags. `O` sets an output header that every `--out` starts with (`exp1` gives `exp1_svd`; `results/` puts them all in that folder; any folder the header names, `~/` included, is made as soon as it is entered); `o` names one by hand. Every flag comes with its help, including the hidden ones (marked `·`; `a` hides them) and `--threads`. Ctrl+R shows the exact commands, checked as senna parses them, and Ctrl+R (or Enter) runs them. They run in turn with each one's progress and a scrollable log on screen, and `v` opens the results in `senna view`. Each command is saved first as `{out}.cmd.sh`, so `bash {out}.cmd.sh` runs it again. The script refuses to run over an existing `{out}.senna.json`, and `senna run` never writes over a script.

**Steps after a fit:** under each queued fit, the Methods screen lists the commands one usually runs next on its result: `layout tsne`, `layout umap`, `layout phate`, `clustering`, and `donor-deviation` (for the fits it runs on: topic, masked-topic, masked-vae, masked-sbp, vae, svd, bge, rbm; it needs batch labels). None is queued until you pick it: space queues one as it does a fit, Enter queues it and opens its flags, each read from its own clap definition, as a page after its fit's on the Parameters screen (`[` `]`). A step runs in its fit's lane once the fit is done, with `--from {out}.senna.json` (and, for `clustering`, `--latent` the fit's cell table and `--out {out}`); a fit that does not finish skips its steps. The steps' commands follow the fit's in `{out}.cmd.sh`, so the script runs the whole chain again.

**Clones first, when donors differ:** with several donors, a donor-private CNV clone can be mixed into other donors by batch correction. `senna run` can queue `mung clones` ([mung-cnv](https://github.com/causalpathlab/mung-cnv), 0.2.7 or later, installed separately) before the fits. When it is done, you see its clones (cells per donor in clones; each clone's size, donor share, purity and malignancy) and choose whether the fits get `--cnv-clones`, run without it, or stop. mung is a separate program, as lupin is: senna reads its form from `mung describe clones`, starts `mung` (or `$SENNA_MUNG`), and reads only the `{out}.clones.parquet` it writes.

## Agents (MCP)

`senna mcp` serves senna's fits and its viewer over the
[Model Context Protocol](https://modelcontextprotocol.io) on stdin/stdout, so
any MCP client can drive them, with any model behind it (Claude, GPT, Gemini,
or a local one). senna fits and draws; annotating clusters with cell types is
[lupin](https://github.com/causalpathlab/lupin-rs)'s own server, whose rounds
senna shows as they are on disk.

### Connect a client

The server is one command, `senna mcp`. A client needs that, and where the
project is: the server keeps its records (below) in its working directory, or
in `LEGUME_MCP_PROJECT` when set. Set it whenever the client may start servers
somewhere else (desktop apps usually do). If the client cannot find `senna`,
give its full path (`which senna`).

Most clients (Claude Desktop, Cursor's `.cursor/mcp.json`, Gemini CLI's
`settings.json`, and others) take this shape:

```json
{
  "mcpServers": {
    "senna": {
      "command": "senna",
      "args": ["mcp"],
      "env": { "LEGUME_MCP_PROJECT": "/path/to/project" }
    }
  }
}
```

Claude Code:

```sh
claude mcp add senna -e LEGUME_MCP_PROJECT="$PWD" -- senna mcp
```

VS Code (`.vscode/mcp.json`):

```json
{ "servers": { "senna": { "type": "stdio", "command": "senna", "args": ["mcp"],
                          "env": { "LEGUME_MCP_PROJECT": "${workspaceFolder}" } } } }
```

Codex CLI (`~/.codex/config.toml`):

```toml
[mcp_servers.senna]
command = "senna"
args = ["mcp"]
env = { LEGUME_MCP_PROJECT = "/path/to/project" }
```

Key names differ between clients; the server needs only the command, its
argument and, optionally, the environment. Nothing is sent anywhere by senna:
the model sees what the tools return (text, and the maps as PNG images), and
where that goes is up to the client and model you choose (a local model keeps
it on the machine).

### What the agent does

The server tells the agent how to work when it connects (the MCP
`instructions`). Some clients do not pass those to the model; with one of them,
put this in the agent's own instructions (an `AGENTS.md`, a system prompt):

> Use senna's MCP tools to embed single-cell data and look at the result;
> annotation is lupin's own server. Open the day with `notebook` (kind `plan`):
> the question, the data, and how the result will be checked. `run_fit` runs a
> fit to its end and returns its run manifest; an existing run is not fitted
> again. Every run tool takes its inputs and out by name and any other flag of
> its senna command in `flags` (flag name to value); `run_help` lists a
> command's flags. A long fit runs with
> `background`, as a job to follow with `job_wait`, in a session of `senna run`
> the user can watch with `senna attach`. `run_predict` places new cells in a
> trained model's latent, `run_update` continues a trained model over new data,
> and `run_layout` lays a run out again with chosen settings, umap's min_dist
> and spread (flags umap-min-dist, umap-spread) among them; `joint: true` lays
> out cells and a bge or simba run's co-embedded features together (any
> method, as `{method}_joint`), and the flag `backbone` lays the pseudobulks
> out on a DSE backbone of their graph (diffusion and phate use one at 0.25
> by default; `no-backbone` turns it off). `view_open` opens a run (or a lupin round) and computes a missing layout or clustering first; in a terminal the same run opens with `senna view {run}.senna.json`. `view_map`
> draws the map with its legend; its arguments stay set until changed, so pass
> only what changes. `view_markers` lists what sets a group apart, `view_cell`
> names a point and its groups, and `view_export` writes figures. World
> coordinates are the layout's, y up. When `run_fit` or `view_open` returns
> `needs_input`, the fit could not settle something from its data (an ODE's root,
> say): put each question to the user before reading the result as settled, and
> rerun with the option they choose. Close with `notebook` (kind
> `conclusion`) and tell the user where the records are.
>
> With lupin: cell types come in order, a fit, then `run_step` clustering from
> its manifest, then lupin's `annotate_run` on that manifest; results carry the
> `next` calls toward them, and the prompts `annotate` and `trajectory` give
> the whole recipes. Open the round here (`view_open` the round, or `view_map`
> `round`) so its cell types are a grouping. To root an ODE, look at the types
> (`view_markers`; lupin's `annotate_why` on which type is least
> differentiated), write the root type's cells with `view_cells`, and `run_fit`
> ode with flag root-cells set to that list and a new out. An ODE grown from a
> root says so in its result's `root`: the cells and what they are, by the
> groups `view_cells` wrote them from or by a lupin round of the run; a named
> root is grown from unless no tree can be, then said to be unused, with why. A
> `needs_input` from an ODE labels its options by lupin's types only when the
> run has a round. A run tool's call that carries a choice (a root, a setting
> the user picked) says why with `why`, `by` (user, agent or agent_accepted)
> and `cites`, kept with the step; an answer to a `needs_input` is refused
> without them.

| Tool | Does |
|---|---|
| `run_fit` | a fit (`senna <method> <data> -o <out> <flags>`, the flags given as a `flags` map) as a child, its log as progress; returns the run manifest and its kind, or with `background` a job to follow, running on `senna run`'s screen in a session of its own (`senna attach`) that outlives the server |
| `run_help` | the flags a run tool takes in `flags` for one method, or for a command another run tool starts (`predict`, `probe`, `update`, `critique`, `impute`, `deconvolve`, `donor-deviation`, a `run_step` command, `layout <method>`), read from senna's command line: name, help, default, choices, and the tool's own arguments |
| `run_predict` | new cells placed in a trained model's latent (`senna predict`), data or bulk tables and the latent mode by name, every other flag (the null, eval features, batches, scoring delta) in `flags`; returns the latent, the predictive table and the mean held-out and null log-likelihood per count |
| `run_probe` | whether a frozen model explains new cells (`senna probe`): the covered or novel verdict, read from `{out}.probe.json` |
| `run_update` | a trained model continued into a new run (`senna update`): new samples absorbed, or a round on its own cells taking `run_critique`'s peer labels; returns the new run's manifest |
| `run_critique` | where fits disagree on which pseudobulks are alike (`senna critique`); with `questions`, the peer labels for an update round |
| `run_impute` | full-feature counts on new cells from their nearest reference cells (`senna impute`); returns `{out}.imputed.parquet` |
| `run_deconvolve` | bulk samples split into cell-type fractions against a run's annotated cells (`senna deconvolve`); returns the fractions file |
| `run_donor_deviation` | stage 2 on an embedding run (`senna donor-deviation`): per gene and donor, the deviation from other donors' matched samples in the same state, with its batch jackknife and each sample's matched distances |
| `run_layout` | a run laid out again with the settings given (`senna layout <method> --from <run> <flags>`, the flags as a `flags` map), replacing that method's layout; umap takes `umap-min-dist` and `umap-spread` as umap-learn's min_dist and spread, checked before it runs; `joint: true` lays out cells and co-embedded features together as `{method}_joint`; `backbone` (a fraction) lays the pseudobulks out on a DSE backbone, which diffusion and phate use at 0.25 by default; `view_open` then shows it |
| `run_step` | one of the other analysis commands: `clustering` and `resolve-embedding-space` on a run, `joint-topic`, `joint-svd` and `fne` on data files; returns what it made |
| `view_open` | opens a run or a lupin round: its maps, groupings and the groups shown, a missing layout or clustering computed first |
| `view_map` | the map as a PNG with its state and legend: layout, points, grouping, focus, a feature's level, the run's time or velocity field, window and zoom; the cells coloured by a number each: `cell_stat` (`{"stat": "detected", "rows": "/methylated$", "per_run_umi": 1000}`: features matching a case-insensitive pattern detected per 1k of the cell's UMIs in the run's own counts) of the counts or of `extra` data files matched by barcode, or `values` (`{"file", "column"}`) from a table, unmatched cells grey; `groups` (`{"file", "column", "colours": {"B_cell": "#c34e54"}}`) shows a table's categorical column as the `groups` grouping (legend, counts, focus and `view_export` as any grouping; unmatched cells grey; kept across the run's rounds); `cell_stat` also takes `mean` and `per_rows` (`{"stat": "total", "rows": "/methylated$", "per_rows": "/(un)?methylated$"}`: each cell's methylated fraction); `colour_scale` sets how every number per cell is coloured: `scale` (linear, log10, log1p, sqrt), `clip` percentiles or a fixed `min`/`max` (the reply's `cell_colour.range`, passed on, gives panels one range), `palette` (activity, viridis, magma, inferno, greys, reds, blues, or diverging blue_red, purple_green about a `midpoint`), `reverse`, `missing` (grey, hidden), `order` (high, low, random on top) and the `key` (place, length, title, hidden), the key ticked in the values' own units; `outliers` (`{"mode": "fit"}`, `hide`, `off`; `O` in the viewer) fits the map to the rest of a layout: isolated points (the 10th neighbour far past median + 5 MADs) on t-SNE and UMAP, outside 0.5-99.5% of x or y on diffusion, LLE and PCA maps; `senna view` takes the same as `--extra`, `--cell-stat`, `--rows`, `--per-run-umi`, `--per-rows`, `--values FILE[:COLUMN]`, `--groups FILE[:COLUMN]` with `--group-colours FILE|NAME=#RRGGBB,...` and `--outliers` |
| `view_markers` | the features that set one group apart, by the model's expected fold change, and its markers from the run's table |
| `view_cell` | the point under a pixel of the last map, at a world point, or by name: its position, groups and time |
| `view_export` | the view as `.png`/`.pdf`/`.svg` figures (in a PDF or SVG the points one image, every label and key as text), or as a figure panel (inches, points, white or no background, labels on the map or in a legend, a number's ticked key in a corner, `right` or `below` the map as `colour_scale.key.place` says, the legend or key alone, groups hidden, `labels: none` the panel alone); never replaces a file unless asked |
| `view_cells` | the cells of some groups of the grouping shown (a lupin round's cell types, say) written one a line, for `root-cells`, `drop-cells` or `archetype-cells` |
| `notebook` | (from legume-mcp) an entry in the day's lab notebook |
| `job_status`, `job_wait`, `job_cancel` | (from legume-mcp) a background fit's state, waiting for it, stopping it |

Fits and the layouts and clusterings a view needs run as child `senna`
processes. A fit with `background` runs as a job the agent follows with
`job_status` or `job_wait` (or a person stops from a watch view); jobs end with
the server, so a client that closes its session stops a background fit. An output the agent does not name goes to the day's results folder.

### Records

The server keeps the project's records, laid out after Noble's guide to
organizing computational biology projects [1] (see
[legume-mcp](https://github.com/causalpathlab/legume-mcp)):

- `results/<YYYY-MM-DD>/runall.sh`: every step that wrote something, in order,
  with paths relative to the project and steps skipped when their outputs
  exist, so `bash results/<day>/runall.sh` in a copy of the project redoes the
  work without the agent.
- `results/<YYYY-MM-DD>/notebook.md`: the agent's plan, observations and
  conclusions; the plan names the question, the data and the check, after [2].
- `results/INDEX.tsv`: one row per output with a one-line summary, for `grep`.

`LEGUME_MCP_RECORDS=off` keeps none.

### Watching

While an agent works, the server writes a live feed to
`$XDG_RUNTIME_DIR/legume-mcp/senna-<pid>/` and publishes the view it shows
after `view_open` and `view_map`. `senna view --watch` (or `--watch <pid>`)
follows it in senna's own viewer: the same run, round, map, grouping, focus and
window, with a pane of the agent's latest calls, what the latest is doing and
the last command it ran. Changing the view by hand stops following; `W` follows again.
legume-mcp's own watch view can also stop a call or leave the agent a note.
`LEGUME_MCP_WATCH=off` writes no feed.

[1] W. S. Noble, "A quick guide to organizing computational biology projects",
PLoS Comput Biol 5(7): e1000424 (2009). doi:10.1371/journal.pcbi.1000424

[2] W. S. Noble, "Ten simple rules for defining a computational biology
project", PLoS Comput Biol 19(1): e1010786 (2023). doi:10.1371/journal.pcbi.1010786

---

# Stochastic data Embedding with Nearest Neighbourhood Adjustment

## `senna masked-topic` — Embedded Topic Model

`masked-topic` factorizes the topic-feature distribution β through a shared per-gene embedding ρ — Dieng et al. (2020)'s ETM.

**Parameters**
- ρ ∈ ℝ^{D×H}: per-gene embedding. **Shared between encoder and decoder.**
- α ∈ ℝ^{K×H}: per-topic embedding (decoder).

**Model**

```text
encoder (masked, visible-pooled):
    h       = Σ_{k∈visible} v_norm[k] · ρ[idx[k]]            # bag-of-visible-genes
    log θ   = log_softmax(W_θ · h)                           # topic proportions

decoder (NB ETM head):
    β_kg    = softmax_d(α_k · ρ_dᵀ)                          # per-topic gene dist (full-vocab Zₖ)
    μ_g     = ℓ · Σ_t θ_t · β_{t,g}
    x_g     ∼ NB(μ_g, φ_g)        for masked g
```

Training is deterministic and KL-free: a random subset of each cell's genes is hidden from the encoder, and the loss scores only the hidden genes. The masking is the regularizer. Inference is encoder-only, on every gene the cell has.

**Why share ρ.** Each gradient step lands on the same `Var` from two paths — the encoder's bag-of-features pool *and* the decoder's α·ρᵀ logits — so feature embeddings are supervised from both sides. Parameter count drops from K·D to K·H + D·H (H ≪ D in typical configurations).

**Outputs.** In addition to the standard topic-model artifacts (`.dictionary.parquet`, `.latent.parquet`, `.safetensors`, etc.), `masked-topic` writes:

- `{out}.feature_embedding.parquet` — D × H learned ρ. Directly usable for gene-gene similarity, clustering into programs, or initializing downstream models.

## `senna masked-vae` — masked imputation with an unconstrained latent (BERT-style)

The continuous-latent sibling of `masked-topic` (alias `bert`). Same masked-imputation
pipeline — PB-collapse training, shared per-gene embedding ρ, NB ETM head, encoder-only
cell inference — but the encoder emits a raw `z` with no simplex softmax. It is
deterministic and KL-free, like `masked-topic` and `masked-sbp`: the masking is the
regularizer.

**Model**

```text
encoder (masked, visible-pooled):
    h       = Σ_{k∈visible} v_norm[k] · ρ[idx[k]]            # bag-of-visible-genes
    z       = clamp(W_z · h)                                 # raw latent, NO softmax

decoder (NB ETM head, reused unchanged):
    θ       = softmax(z)                                     # gene-axis mixture weights
    β_kg    = softmax_d(α_k · ρ_dᵀ)                          # per-topic gene dist (full-vocab Zₖ)
    μ_g     = ℓ · Σ_t θ_t · β_{t,g}
    x_g     ∼ NB(μ_g, φ_g)        for masked g

loss = − Σ_{masked g} log NB(x_g | μ_g, φ_g)
```

**Latent vs masked-topic.** Both are deterministic and KL-free, and both hand the
decoder `log_softmax` of the encoder's logits, so they train the same model with the
same gradients. The difference is what is written out: `masked-topic` stores `log θ`,
`masked-vae` stores the raw pre-softmax `z`, which is the more natural input for a
downstream kNN or linear model. NB objective only. Outputs otherwise match
`masked-topic` (`.dictionary`, `.feature_embedding`, `.dispersion`, `.latent`, …).

> A KL bottleneck (`--kl-weight`) used to sit on top of the masked objective here. At
> its default weight it drove `z` to zero and every cell's θ to uniform, so it was
> removed along with the flag; a model recorded with `kl_weight` still replays, the
> value is ignored.

## `senna rbm` — feature-embedded restricted Boltzmann machine

Cells as the hidden units of a restricted Boltzmann machine over their reads,
with weights factored through a feature embedding, `W = ρ αᵀ`: a cell reaches
the hidden units only through where its reads sit in `ρ`. Visible units are a
multinomial per modality block at the cell's own depth; multiome inputs are
detected as `senna bge` detects them, and a cell missing a modality is read
exactly from the blocks it has. Hidden units are Bernoulli, binomial
or truncated Poisson (`--hidden`). Fitted on pseudobulks by
persistent contrastive divergence (Adam on candle's backward of the
free-energy gap), read out on every cell with no encoder. `senna docs rbm`
has the model, the two phases of the gradient and the role of `--depth`.

```bash
senna rbm counts.zarr -o out -t 10 --hidden bernoulli
```

## `senna ode` — lineage, time and velocity from a mixture of splicing ODEs

Every pseudobulk on one lineage's trajectory at one time, the trajectory the
splicing ODE solved exactly, driven by the lineage's transcription; splicing
and decay rates shared by every lineage (the kinetic unit of time).
Every lineage has its own path and its own time (`--trunk` puts them on
lineage 0's trunk until a fitted branch time, one clock for all).
Fitted on the finest pseudobulks by a climb to a mode; every cell is read
out at the mode for its lineage, time (with its interval) and velocity. No
root is inferred: a lineage's `t = 0` is a convention. Every gene's rates
come with the sds of their Laplace approximation.
`senna docs ode` has the model, the inference and the outputs.

```bash
senna ode tracks.zarr -o out --lineages 2
```

## `senna vae` — scVI-style Gaussian VAE

The continuous-latent sibling of `senna topic`. Same data pipeline (batch-aware
pseudobulk collapse → multilevel hierarchy → dense VAE), but the latent is an
**unconstrained Gaussian** `z` instead of a simplex `θ`, paired with a gene-axis
softmax NB decoder (the scVI parameterization). Outputs are continuous **factors**
(cell × factor) and **loadings** (gene × factor) — not topic proportions and a
topic-gene dictionary.

**Model**

```text
encoder:
    z ∼ Gaussian(μ_z(x), σ_z(x))                       # [N, K] raw latent (no softmax)

decoder (scVI):
    π_nd = softmax_d(z_n · W + b)                       # gene distribution, sums to 1 over D
    μ_nd = library_n · π_nd
    x_nd ∼ NB(μ_nd, φ_d)                                # per-gene dispersion φ
```

**Why a separate decoder front.** A Gaussian `z` is not on the simplex, so it
cannot drive the topic decoders' mixture `logsumexp_k(log θ_k + log β_kd)` (that
assumes `θ` sums to 1). The gene-axis softmax `softmax_d(z·W)` is the matched
likelihood: it turns an arbitrary real vector into a valid gene distribution.

**Shared training loop.** The dense topic trainer is reused verbatim — with
`topic_smoothing = 0` the simplex smoothing step becomes a no-op, so the raw `z`
flows straight into the decoder's own NB likelihood. The topic-specific machinery
(anchor prior, NB-Fisher weighting, ambient mixture, empirical dictionary, feature
coarsening) does not apply to a continuous-factor model and is skipped. Inference
is encoder-only (no decoder refinement); `senna predict` recognizes the `vae`
model type and runs the encoder over held-out cells.

**Outputs.** `{out}.latent.parquet` (cell × factor `z`), `{out}.dictionary.parquet`
(gene × factor loadings `W`), `{out}.feature_mean.parquet` (per-gene mean rate
`μ_d`), plus the standard `.safetensors` / `.model.json` / `.senna.json`.

## `senna cell-cycle` — S and G2/M scores, phase and cycle angle

```sh
senna cell-cycle --from run.senna.json -o out --learn
```

Scores each cell's S and G2/M programmes with the module score of Tirosh et
al. 2016 (*Science* 352:189): a set's mean log expression minus that of
expression-matched control genes, as Seurat's `AddModuleScore` computes it.
The phase is G1 when both scores are below zero, else the higher (Undecided
on a tie, as Seurat calls it); the angle
is the cell's direction on the cycle genes' top two components (G1 near 0,
S before G2/M), a cycle position in the spirit of Revelio and tricycle.

- **Genes**: Tirosh et al.'s 43 S and 54 G2/M genes, bundled in
  legume-genomic-types (`data/cell_cycle_tirosh2016.tsv`, with Seurat's
  2019 HGNC renames); `--cycle-genes FILE` reads your own (tab-separated
  `phase`, `symbol`, optional `current`). Names match as senna matches genes
  everywhere: case, `ENSG…_SYMBOL`, `/count/spliced`, HGNC aliases. With
  fewer than 10 of either set among the features, nothing is scored and the
  command says why.
- **Writes** `{out}.cell_cycle.parquet` (`s_score`, `g2m_score`, `phase`,
  `angle` per cell; `view_map`'s `values` colours by any of them) and with
  `--learn` `{out}.cell_cycle.genes.parquet`: every gene's correlation with
  the two scores, `programme` marking those past `--learn-min-r`.
- **With `--from`**, what the scores say about the run:
  `{out}.cell_cycle.latent.parquet` (each latent dimension's R² on S, on
  G2/M and on both) and `{out}.cell_cycle.clusters.parquet` (each cluster's
  phase shares, `one_phase` at 95% or more).

### `--covariate`: per-cell programmes as a second axis of batch

```sh
senna bge data/*.zarr.zip --batch-files b/*.txt -o run              # --covariate all
senna svd data/*.zarr.zip --covariate cycle,sex -o run2
senna topic data/*.zarr.zip --covariate none -o run3
```

Every fit that reads batch (`topic`, `masked-topic`, `vae`, `rbm`, `svd`,
`ode`, `bge`) scores per-cell covariates, bins them together and makes each
cell's batch label `batch|cvK`, so the collapse's per-gene batch δ (and bge's
gene fold), and every model that divides by it, is fitted per batch and bin.
The scoring and binning are legume-numeric's (`matrix::covariate`), shared
with pinto and chickpea.

- **Covariates** (gene sets in legume-genomic-types, each source cited in
  `data/covariate_gene_sets.tsv`): `cycle` (S, G2/M; Tirosh 2016), `mito`
  and `ribo` (count shares; HGNC groups), `sex` (XIST against RPS4Y1, EIF1AY,
  DDX3Y, KDM5D; Staedtler 2013), `stress` (dissociation genes; van den Brink
  2017), `hypoxia`, `interferon` (alpha, gamma; MSigDB Hallmark).
  `--covariate-genes FILE` (covariate, set, kind `share|module`, symbol) adds
  covariates or replaces built-in ones. A covariate whose genes do not match
  the features is skipped.
- **`all`** (the default) bins the covariates with groups of their own, each
  judged on its scores together; the rest are set aside and named. A list
  bins exactly those; `none` models nothing. A run recorded before this flag
  replays as `none`.
- **Binning**: each score is centred by its batch's median (a shift between
  batches is the batch δ's), standardised robustly (median, MAD and IQR; a
  soft clip at 5), and binned by one Gaussian mixture with diagonal
  covariances, fitted by EM from several seeded starts. The number of bins
  (at most `--covariate-bins-max`, 10) is chosen by ICL, which charges
  overlapping bins so a skewed single hump stays whole
  (`--covariate-criterion bic` for the BIC), or fixed by `--covariate-bins`.
- **Guards**: groups of like cells (the fit's random projection with the
  scores regressed out) at least 95% in one bin keep plain labels; a batch's
  bin under 10 cells merges into its nearest.
- **Writes** `{out}.covariate_model.json` (the scores' weights by gene, each
  covariate's own bins, the scales, the mixture, each batch's bins and cells
  per level), `{out}.covariates.parquet` (every score and `batch_label` per
  cell), one `{out}.covariate.batch.{i}.txt` per data file (every column a
  line; a column QC set aside keeps its plain label), which the run's
  manifest records as its batch files, and `{out}.covariate_effect.parquet`:
  per gene and bin, log δ averaged over batches and centred per gene.
- **`senna predict`** bins held-out cells with the recorded model, so a
  trained batch's cells find its `batch|cvK` δ (cells of a group the fit kept
  plain are binned: new cells form no groups).
- **Not modelled** (`all` says so in the log; a list is refused): joint fits,
  multiome loads and a carried pseudobulk reference (`--pb-reference`).

## Tests

`cargo test` runs the suite optimized, with debug assertions on.
`cargo test --features slow-tests` adds the slow tests: `senna ode`
fits recovered from scratch, minutes each. CI only compiles them; run
them locally before a release or after changing the ODE fit. `cargo test -- --ignored`
runs every ignored test, the slow ones among them.

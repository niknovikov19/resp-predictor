# Coding preferences from the sigmoid-fit session

Source: `rollout-2026-11-27T01-45-16-01a21bc0-4611-74c3-b26d-bac84188b20a.jsonl`. References use one-based JSONL line numbers (`L`) and original user-message ordinals (`U`). User quotations preserve the original wording. The rules below are candidates for a future AGENTS.md.

## Review coverage

| JSONL lines | User messages | Material reviewed |
| --- | --- | --- |
| 1–751 | U1–U23 | Existing AGENTS.md, sweep design interview, approvals, and first implementation |
| 752–1272 | U24–U47 | Sample terminology, shape comments, typed options, and evaluation |
| 1273–1659 | U48–U62 | Sampling documentation, field names, and parameter groups |
| 1660–1941 | U63–U71 | Notebook, grid helper, parameter passing, and default ownership |
| 1942–2304 | U72–U81 | Final naming audit, export changes, and session close |

All 2,304 lines were traversed in order. The evidence uses original messages and relevant implementation records on both sides of the compaction marker at L2055. User-message ordinals include environment messages and repeated submissions. L41, L68, and L94 repeat the same design request and count as one instance of feedback.

## Naming

### Make names say what a value represents

**Explicit preference, general default.** Prefer names that identify the entity and, where ambiguous, the kind of value. Use the same domain term across the relevant code, config, comments, and downstream consumers.

- U12, L259: “avoid empty varnames like "choice".” The revised sweep sketch used `swept_values` for a grid combination and `fit_params` for the complete configuration (L237, L264).
- U41, L1088: “fit_predictor(train, ...) - bad var naming. train is a verb”. The replacement `train_samples` pairs with `test_samples` (L1114). U25, L755 establishes the local noun: “sampling.py and downstream - use "samples" instead of "cases", everywhere”.
- U72, L1942: “sample_params['train_sampling'] - bad naming. train_sampling is grammatically ambiguous and inconistent with actual variable type”. U73, L1968: “you don't sample trains”. After discussing names such as `training_sample_method`, U75, L1996: “ok, let's return to train_sampling_method”. The suffix tells readers the value selects `'by_w'` or `'by_y'`. The final choice permits `train_` when the compound is clear.
- U53, L1406: “target->sampled_y, solved_channel->derived_chan”. The names distinguish the output drawn for the sample and the channel index where the weight is solved.
- U78, L2119: “y_band_...->yband_..., max_sampling_attempts (batch can be confused with thraining batches).” The selected term avoids confusion with optimizer batches. The same message specifies “x_dim->x_dim_name.” and approves the other suggested changes. Examples include `size` → `n_train`, `pool` → `train_pool`, and `prediction` → `test_prediction` to match `train_prediction` (L2109, L2155, L2165).

### Name functions for the action and use established abbreviations

**Explicit preference, general default.** Choose an action that conveys the operation and a short domain term for its input or result. Follow the project's established notation. U1, L8: “Try keeping same naming conventions as I do.” and “Avoid too long names. Use acronyms if useful.”

- U64, L1720: “grid_coords.py - bad naming. func name should convey the action. argument ant return value should have types. docstring should be clear and unambiguous”. The code change was to the function `grid_coords()` in `sweep.py`. It became `build_grid_coords()` (L1735).
- U27, L822: “make_features() - suggest meaningful name (unnroll or similar)”. The user proposed “pack_xw_features?” (U29, L848) and approved the rename (L860). `x` and `w` match the dataset fields. U51, L1351 similarly chose `generate_wx_samples()`.
- U45, L1188: “evaluate() - i don't understand from names and comments what is it doing”. After the assistant proposed `score_predictions_by_band` (L1207), U46, L1214 chose “eval_pred_by_yband(y_true, y_pred), proper arg formatting with type hints. add eval_pred() that does the same without band splitting”. The pair distinguishes overall scores from scores grouped by reference output.
- Other approved local examples are `collect_results` → `build_sweep_dataset`, `_sample_group` → `_sample_band_for_channel`, `fit_name` → `build_fit_dir_name`, and `SWEEP_FULL_ARTIFACTS` → `SAVE_PER_FIT_ARTIFACTS` (U78, L2119, and the approved plan at L2155–2165). The selected filename `epoch_metrics.csv` describes a file containing training RMSE, test RMSE, and update counts.

## Interfaces, comments, and formatting

### Make data shapes and types visible in signatures

**Explicit for the interfaces reviewed, with broader applicability.** Type the arguments and return value. Use one argument per line for longer or annotated signatures. For the array interfaces in this project, put dimension comments beside the relevant argument and return type. Keep the layout proportional to the signature. U1, L8: “Keep balance between nice 1-line-1-entry style (func args, dict entries etc..) and unstructured mess.”

- U26, L799: “gen_samples_by_w() - add comment on the output dimensions”. U30, L860: “ok, rename. add comments on arg and out dims, see gen_samples_by_w() for example”. U31, L883 corrected the placement: “it's not comment format used in see gen_samples_by_w()”. The corrected `pack_xw_features()` has `# x,w: (sample, channel)` beside the `xr.Dataset` parameter and `# (sample, feature), 2 features per channel` beside the return type (L900). U32's “# x1,...xn,w1,...,wn - ok?” (L918) shows interest in making the packing order explicit. The assistant suggested a zero-based spelling (L925). The exact spelling remains open.
- U44, L1156: “fit_predictor() - format args properly (like in pack_xw_features), add type hints to train_ and test_ samples”. The resulting signature uses a typed parameter per line (L1167). The evaluation pair carries both type and shape annotations, such as `y_true: xr.DataArray,   # (sample,)` (U46, L1214, and L1247).
- U51, L1351: “generate_samples() -> generate_wx_samples. revise the docstring and add comment on the output - what it is and what it contains, incl. shape”. The output contract covers two datasets and their fields, including the extra fields produced by `by_y` (L1375, L1514–1557). The log supports documenting complex returned contents in adjacent comment lines as well as using inline comments for compact shapes.

### Explain the operation and the meaningful blocks

**Explicit project style.** Keep function docstrings to one line, precise enough to say what the function computes and what the data means. Use short block comments to identify meaningful stages or explain the role and order of variables. Preserve the established comment format.

- U1, L8: “Functions should have 1-line docstrings. One space after the trailing dot. No need for full documentation - it's not industry-grade code, simplicity is priority.” “Before important code blocks, add 1-line comments (style: "# Comment", 1 space, capital letter, no dot).” “Ideally, a 1-line comment should refer to the following block thet ends at the first empty line. After empty line - it's another block.” “Produce enough comments so that the main code blocks are explained. Better comment than not.” “If it's a short function fully explained by docstring, 1-line comment is not needed.”
- U43, L1133: ‘"""Train one MLP on the experiment's input and weight features. """ - what about outputs? used in training?’ The corrected docstring says `"""Train an MLP to predict reference outputs y from inputs x and weights w. """` (L1143).
- U52, L1382: ‘Use the same two training modes as the notebook - stupid comment. better add comments declaring training/test set eneration blovks, and brief comments about by_y/by_w branching. "target, solved_channel" - what is it?’ U57, L1514: “Both sampled_y and derived_chan have dimensions (sample,) - say it more concise”. U58, L1538: “think about this comment a bit more”. U59, L1557 said “apply” to the revision at L1550:
  ```python
  # For by_y training, sampled_y and derived_chan both have dimensions (sample,)
  # Draw sampled_y first, then solve the weight at channel index derived_chan to match it
  ```
  The first two-line rewrite used parentheticals (L1531). The approved version kept the same shape information and explained the order of operations. This is an example of more than one concise comment line serving one explanation.

### Preserve the baseline code style

**Existing explicit project instructions.** U1, L8 supplies the following conventions:

- “Be concise.”
- “When initializing number constants by integer numbers, don't add .0 (i.e. 10 instead of 10.0).”
- “Use double quotes in docstrings and long f-strings with dict items referenced by keys. In most other cases (strings, prints, ...) use single quotes.”
- “Exploratory project, not production-level. Moderate guardrailing. Most of code should do actual work, not checking edge cases.”
- “Nested calls - only when it reduces code duplication. Code should be easy to read.”

L8 also gives the explicit startup convention, “When you start working on a request, print exactly this line:” followed by `AGENTS.md loaded`. This is a workflow instruction from the existing AGENTS.md.

## Configuration and implementation

### Make parameter groups discoverable with the lightest appropriate representation

**Explicit choice for this experiment, inferred default for similar dict-based code.** Use named parameter groups and `TypedDict` when callers already need dictionaries and benefit from discoverable keys and value types.

- U33, L932: “predictor_options don't carry any hint about its items. how you'd suggest formalizing it?” U38, L1005: “dataclass is good for having initialization in 1 place, but it needs more cognitive lod to work with compared to dict”. U39, L1019 chose “ok, implement typeddict”, and U40, L1058 specified “MLPOptions -> MLPPredParams”. The user recognized a benefit of dataclasses, so this is a preference for the simpler representation in this design.
- U49, L1276: “generate_samples() needs similar treatment. settings->sample_params, defined as TypedDict WXSampleParams. i see that mlp.py dosen't use MLPPredParams, and sampling.py similarly won't use WXSampleParams. maybe move both to param_defs.py”. The user approved that placement (L1314). U60, L1577 asked to “isolate model params similarly to sample and fit params. update prepare_samples() and run_fit() notations accordingly”. `WXModelParams`, `WXSampleParams`, and `MLPPredParams` became separate experiment-level groups. That module name and location are choices for this experiment.

### Pass parallel groups consistently and give defaults one owner

**Explicit implementation requirement here.** Reuse a suitable parameter type. Pass grouped settings through sibling interfaces consistently. Put default initialization at a single level across parallel components.

- U61, L1600: “no need to invent MLPFitParams just for a single field. use MLPPredParams. decide whether add seed there or pass separately. keep consistent with similar structures”. The rejected proposal extended `MLPPredParams` with a one-field `MLPFitParams` type (L1593).
- U65, L1760: “in WXSampleParams, seeds are inside. why you chose not to do the same with MLPPredParams?” U66, L1774: “what's the point of unpacking arg dicts in some cases but keep them unpacked in others?” U67, L1791: “make their usage consistent”.
- U69, L1826: “don't duplicate param init responsibility between levels. choose one, consistently over parallel code items”. U70, L1848: “is it consistent with param init scheme of model and sampler?”
- The first approved design used `**pred_params: Unpack[MLPPredParams]` and an explicit `seed` at the fit layers (L1616–1626). A subsequent draft merged wrapper defaults into predictor settings (L1819). The final approved implementation superseded both. `seed` lives in `MLPPredParams`, the wrappers pass the dict through, and `MLPPredictor(**pred_params)` applies constructor defaults (L1856, L1866, L1884, L1932). In this project `{}` uses `seed=0` and `verbose=False`; explicit settings still work. The model and sampling schemas may require complete settings while the predictor schema permits omitted keys. Consistent ownership and pass-through can coexist with different required fields.

## Architecture and workflow

### Separate computation, presentation, and persistence where they have distinct roles

**Explicit for sigmoid-fit, portable as a design default.** Keep reusable source logic importable and have entry points compose it. Remove a wrapper when it contributes no state or behavior.

- U2, L12: “SigmoidFitExperiment doesn't add anything but code complexity, right?” The class held no instance state and only served the script entry point (L34). The chosen design replaced it with a module-level `main()` and kept the functional model and predictor classes (L408, L745).
- U5, L94: “I want to standardize and clean-up sweep code, and unmix it from plotting. let's have sweep results collelcter as xarray with sweep-grid coords + epoch coord. then using it for plotting will be much more flexible. plotting helper can be universal. it should be enough to import to ipynb and ply with params. artifact-manangement logic could exist separately.” U21, L589: “Use the full split shown above, including a separate fit.py (Recommended)”. This approved separate single-fit, sweep, plotting, artifacts, and entry-point responsibilities. General-purpose plotting was requested. A standalone generic collector remained a design option.
- U63, L1663: “create a new ipynb that imports fit.py and does the whole sampling-training-plotting process”. The notebook imports the source workflow functions and exposes their parameters (L1713).

### Explain the design with consistent terms and concrete entities

**Explicit collaboration preference in this design discussion.** Start with objects, classes, data formats, and the operation sequence. Identify the source functions and data before discussing their notebook use or implementation details.

- U7, L140: “what is sigmoid wrapper? why are we tlaking about notebook and not about the origin of the code that will be imported by notebook?” U20, L403: “these are details. scheme first. objects, classes, data formats, operation chains et”.
- U12, L259: “and in explaantions don't use your internal jargod. it should be precise and clear for me. i don't know your internals”. U17, L350: “please say it with consistent terminology, without metonymies, clearly stating the entities”. The user questioned “the epochs the fits recorded” (U16, L334) and examples that appeared to change the data structure between one and two grid dimensions (U15, L315). The later design named the source modules and described how one training run produces measurements that the sweep places in a consistent dataset layout (L408).
- The implementation interview and request to wait were task-specific (L94).

## Project-specific decisions and limits

| Decision | Evidence and boundary |
| --- | --- |
| Sweep identity and epoch | U19, L387: “epochs come for free during training. they should not be a sweepable parameter. but epoch hould be an xr ccoordinate”. This overrides the earlier proposal to vary `epochs` (L376). Final metrics use the sweep grid. Recorded metrics add `epoch`. |
| Redundant identifiers | U78, L2119: “fit_number->exp_number? do we even need it? why 1-based?” The approved version 3 schema uses sweep coordinates to identify each fit. One-based `exp_number` remains for progress, the save callback, and ordered per-fit folder prefixes (L2155–2165, L2272). The transferable preference is to question an identifier that duplicates an existing key. The indexing decision is local. |
| Plots and exports | U22, L605: “Keep the existing plot options, including the smoothed width-by-epoch heatmap when applicable (Recommended)”. U23, L609: “One NetCDF file with final scores and epoch records, plus two CSVs for those same views (Recommended)”. These are output requirements of this refactor. |
| Compatibility during renames | The user approved the legacy `train_sampling` fallback with `train_sampling_method` taking precedence (L2003–2013). The later approved migration requires the new keys `yband_edges`, `yband_fractions`, and `max_sampling_attempts` and versions the changed export schema (L2155–2165). Legacy support was decided case by case. |
| Editing scope | U56, L1495: “don't touch _tmp”. U55, L1468 reported the desired rename absent from the active file. The assistant reported correcting active `fit.py` and verifying the new return fields (L1507). U77, L2065 requested a naming audit with “propose replacements, but don't change code yet”. U78 later authorized the agreed changes (L2119). |

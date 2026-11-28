# Independent WBPP frame selection

`glass.engine.wbpp_frame_selection` implements the frame metadata operations in
the installed WBPP 3.1.2 scripts for PixInsight 1.9.5. It consumes measurements
made by the caller and does not read native caches, images, or launch PixInsight.
All calculations in this module are frame-level float64 arithmetic and ordering;
pixel detection, photometry, noise estimation, and image statistics remain the
responsibility of the GPU measurement stages.

## Data contract

```python
document = {"rows": [
    {"source_id": "F1", "post_group_id": "H-bin1", "metrics": measured["F1"]["ss"]},
    {"source_id": "F2", "post_group_id": "H-bin1", "metrics": measured["F2"]["ss"]},
]}
result = select_frames(document, parameters={"minWeight": 0.05})
accepted = result["accepted_source_ids"]
```

The module preserves row order and does not modify the input document. Source
identities must be unique. `post_group_id` identifies the WBPP POST group;
`group_id` is an alias and omission means one group. `eligible_ids`, when supplied,
provides an explicit subset and its order. Boolean `failed` and `disabled` row
flags remove frames before group statistics. Callers must supply the actual
measurement and registration outcomes instead of inferring eligibility from a
high weight or counting a fixed number of rejections.

Result keys are `accepted_source_ids`, `rejected_source_ids`, `rows`,
`measurements`, and `audit`. Each result row gives `accepted`, `reason`, and
`normalized_weight`. A null normalized weight means bad-frame weight comparison
was not performed for that frame. `measurements` contains a copied document with
computed custom-formula weights if requested.

`parameters` accepts only the controls declared in `PARAMETER_NAMES`, including
all `frameSelection.<metric>.<field>` automation controls. The
runner must pass this relevant subset, not its entire WBPP parameter object.
Unknown controls and nonfinite numbers fail. This is deliberate validation of
the independent API; it does not emulate JavaScript's propagation of NaN.
`validate_parameters(parameters)` provides public domain and formula validation
without requiring frame identities or starting an execution.

## Pipeline semantics

The order is custom formula weights, optional explicit frame filters, then bad
frames rejection. Bad-frame rejection remeasures the group maximum over frames
remaining after the explicit filters.

| Control | Native default | Implemented meaning |
| --- | --- | --- |
| `subframesWeightsMethod` | `0` | `0` PSFSignalWeight, `1` PSFSNR, `2` PSFScaleSNR, `3` SNR, `4` formula |
| `minWeight` | `0.05` | Reject when descriptor weight / group maximum is strictly smaller |
| `integrate` | `true` | False omits bad-frame rejection |
| `subframeWeightingEnabled` | `true` | Controls formula generation; false does not by itself disable bad-frame rejection |
| `frameSelectionEnabled` | `false` | Enables explicit scalar filters |
| `frameSelectionInteractive` | `true` | Requires an explicit AI decision when frame selection is enabled |
| `frameSelectionDefaultConfig` | disabled filters | List of enabled/key/value/compareMode configurations |

PSFScaleSNR omits the BadFramesRejection operation, matching the script. A zero
group maximum also skips rejection. A missing selected descriptor weight is zero
when another frame provides a positive maximum. Equality to `minWeight` accepts;
with `minWeight=0`, this operation can keep zero-weight frames. The subsequent
ImageIntegration operation has its own positive-weight and minimum-weight
requirements and must still apply them.

Supported explicit filter keys are `FWHM`, `eccentricity`, `PSFSignalWeight`,
`median`, and `numberOfStars`. Compare mode 0 accepts values strictly less than
the threshold; mode 1 accepts strictly greater values. Equality rejects in both
cases. PSFSignalWeight filters use group-maximum normalized values. A missing
non-PSF descriptor is left unfiltered, matching FrameGroup.

`select_frames(..., decisions={"accepted_source_ids": [...]})` provides the final
interactive dialog decision when `frameSelectionInteractive=true`. Missing
decisions fail; this mode never silently falls back to automatic filtering.
Accepted identities must be available and cannot revive failed/disabled frames.
The explicit decision runs before BadFramesRejection, so the latter can reject
additional low-weight frames, as in the native operation queue. FastIntegration
groups bypass formula generation and BadFramesRejection, while still permitting
the frame selection operation.

The preset formula is distinct from an arbitrary expression. It combines the
inverse group min/max ranges for FWHM and eccentricity, forward ranges for SNR
and star count, maximum-normalized PSFSignalWeight and PSFSNR, plus a pedestal.
Zero-width ranges contribute zero. Defaults are FWHM=5, eccentricity=10, SNR=20,
stars=0, PSFSignalWeight=0, PSFSNR=0, pedestal=65. The group maximum score
normalizes `imageWeight`; a zero maximum uses a divisor of one, as in WBPP.
`weighting_preset_parameters(preset)` returns the exact GUI event coefficients
for 1 Nebula, 2 Galaxy, 3 Cluster, 4 Stars, 5 Photometric, and 6 Photometric SNR;
0 is custom. Loading `subframeWeightingPreset` alone is only a stored UI label in
the native parameter importer. The independent importer likewise preserves the
explicit coefficients rather than replacing them based on the label.

## Safe custom expressions

`evaluate_custom_formula(expression, metrics)` implements WBPP's numeric formula
variables, matched without case sensitivity: FWHM, Eccentricity, SNR,
PsfSignalWeight, Median, and Stars. Missing, null, or NaN variables become zero.
The formula PSF value is the raw descriptor, unlike the dedicated PSF filter's
maximum-normalized value. A final boolean, null, undefined, NaN, or infinity is
reported as `None` and therefore does not reject a frame, matching the native
per-frame formula evaluator.

The parser supports arithmetic, exponentiation, remainder, shifts, bitwise
operations, equality/comparison, logical short-circuiting, nullish coalescing,
ternaries, comma expressions, parentheses, comments, boolean/null/undefined and
numeric literals, the numeric Math constants and deterministic Math functions,
plus isFinite/isNaN. JavaScript number conversions, signed zeros, 32-bit bitwise
conversion, exponent precedence, and strict/loose numeric equality are explicit.
Expressions are limited to 16,384 characters and 2,048 tokens. No `eval`, Python
eval, arbitrary object access, global access, user functions, assignments, strings,
arrays, or I/O are executed. `Math.random` and general JavaScript programs are
rejected rather than run as native arbitrary code. Those expression constructs
are an explicit independent API boundary, not a claim to implement all of JS.

The native GUI validates expressions using random dummy variable values. This
implementation validates syntax deterministically and handles numeric failures
per actual frame. It does not reproduce that nondeterministic GUI preview or
claim the same outcome for expressions that are valid only at certain dummy
values. Explicit interactive `accepted_source_ids` can transmit the user's actual
GUI decision without reinterpreting it.

## Reference and integration policies

`select_registration_reference(document, eligible_ids, binning_by_id)` selects
the highest star count at the lowest binning, preserving caller order for ties.
The optional `manual_source_id` passes through an eligible frame identity.
For the full per-group operation, use
`resolve_registration_references(document, groups, parameters=..., decision=...,
reference_bindings=..., cached_references=...)`. Each group has `group_id`, ordered
`source_ids`, `binning`, and `keywords`. Mode 0 accepts a manual source ID or path;
mode 1 selects across groups; mode 2 selects per `bestFrameReferenceKeyword`
value, with missing/empty values sharing `__undefined__`. Reuse preserves each
valid previous group reference and propagates the first valid sibling reference
to groups missing one, within the same keyword scope. Invalid cached references
cause fresh selection. Manual in-session references resolve to their current
green channel first, then default channel, as in WBPP. Empty automatic scopes
return `failed_group_ids`; external manual references can work without a star
catalog. The return contains ordered rows plus a `by_group` reference map.

The runner must validate file existence and image identity, then supply reference
bindings. This pure metadata layer never reads a PI cache or infers validity
from a filename. Cached bindings use `{source_id|path, valid}`; absent `valid`
means the caller already validated the binding. Explicit `valid=false` requests
reselection. A `reference_bindings` entry may contain `source_id`, `path`, and
`current_paths` including `_G`/`default`.

`select_ln_reference(document, eligible_ids, parameters=...)` accepts only frames
that actually registered successfully. Native reference metric enums 0–4 map to
highest PSFSignalWeight, highest PSFSNR, lowest Mstar, lowest median, and highest
star count. Stable ties preserve eligible order. The default integrated reference
contains `max(3, min(20, floor(N/3)))` frames when N is at least three; otherwise
it is a single reference. The native reference generation method 0 selects one;
method 1 integrates the selected subset. The configurable maximum is 3–1024.
Virtual `__integrated__` rows are excluded from the count, matching native LN
ranking. The interactive mode requires `decision={source_ids:[...]}` or
`decision={paths:[...]}`, containing one reference or at least three inputs for a
composite reference. Source IDs must actually have registered. Reference reuse
accepts a verified `cached_reference`; invalid cached files trigger normal ranking.

`integration_weights_from_measurements(document, eligible_ids, parameters=...,
formula_document=..., csv_weights=...)` supports all five native weighting modes
and disabled/unity weights. Pixel-derived inputs must be the actual II-compatible
PSFSignalWeight, PSFSNR, PSFScaleSNR, or SNREstimate measurements. `SNR` is accepted
as an explicit alias for the last field; this is not permission to substitute SS
SNR for the actual II estimator. The helper does not invent a PSFScaleSNR formula.
Without inherited IC properties, the registered image measurement stage supplies
the appropriate values. SS can inherit IC metadata, so its values are not assumed
to differ numerically in every job.

FORMULA consumes the previously calculated `imageWeight` from
`select_frames(...)["measurements"]`. These formula scores must not be recomputed
after subset rejection. Alternatively `csv_weights` supplies explicit identity to
weight mappings, equivalent to the data passed through ImageIntegration's CSV
interface. CSV is the native transport for FORMULA, not an additional WBPP enum.
`export_csv_weights` and `import_csv_weights` serialize/parse full precision values
and explicitly bound paths, with no basename inference. They support mono and
three-channel weights. Scalar formula weights replicate to each channel.

The weight document provides `source_ids`, `raw_weights`, `normalized_weights`,
`weight_mode`, `producer`, and `context="ImageIntegration_registered"`, along with
per-row values. Each channel is normalized by its maximum. Actual minimum-weight
filtering remains the final II operation's responsibility; this function does not
discard frames or decide whether a non-average combination should measure weights.

The shared AI request maps optional decisions as follows:

```json
{
  "decisions": {
    "frame_selection": {"accepted_source_ids": ["F1", "F2"]},
    "registration_reference": {"source_id": "F1"},
    "ln_reference": {"source_ids": ["F1"]},
    "integration_weights": {"weights_by_source_id": {"F1": 0.8, "F2": 1.0}}
  }
}
```

The runner passes each subobject to the relevant helper. Paths and source IDs are
mutually exclusive reference forms. Registration reuse may carry `by_group`
bindings; LN reuse uses one previously generated reference image. Interactive
fields are valid only with their matching interactive setting, except explicit
single-reference reuse. CSV weights require enabled FORMULA weighting. Contract
validation and workflow wiring live in the independent runner, separately from
these metadata functions.

## Source evidence and validation

Installed read-only source root:
`C:/Program Files/PixInsight/src/scripts/BatchPreprocessing/`.
No vendor implementation is copied into this module.

| Source | Behavior checked | SHA256 |
| --- | --- | --- |
| `BPP-Operations.js:1518` | BadFramesRejectionOperation; custom weighting at 1235; explicit filters at 1383 | `04d4dda932b4c1511feae8b9c85d8e90b1a8c8f341fdae57cc733eecd1f3ebb4` |
| `BPP-SubframeAnalyzer.js:84` | Registration ranking, formula at 155, LN ranking at 671 | `d603ffc6930ae89e77116593572c864083d7dae8187702da797512296ad421d9` |
| `BPP-FrameGroup.js:2434` | Strict filter comparisons and missing descriptor behavior | `6cffb0393606608e8eac19dbb026d3acd25752b28810feac413d990d4ed509f6` |
| `BPP-Global.js:146` | Enums and default values | `0872b4108032866d2bee5d64aa148c47845b7cc92956ff6c68a1df0ff86848f6` |
| `BPP-Pipeline.js:564` | Operation order and integrate/weighting guards | `bf0b0880f0f7cd918eda12216bf70d161c9529402463d9da3c90271fd5b02fd3` |

Validation on 2026-10-09: 121 tests passed in `test_wbpp_frame_selection.py`,
covering exact threshold neighbors, per-group normalization, operation ordering,
formula zero ranges, missing values, disabled/failed inputs, reference ties and
counts, finite validation, JS arithmetic/type/short-circuit/safety boundaries,
all preset and weight mappings, RGB CSV transport, interactive decisions, and
manual/keyword/reused reference semantics. Together with existing measurement
tests, 141 passed. Ruff passed.

An isolated native PixInsight process loaded the installed `BPP-Helper.js` and
`BPP-FrameGroup.js` and evaluated 66 expressions through the real
`WBPPUtils.evaluateExpression` and `FrameGroup.evaluateCustomFormula`. Every
supported finite result matched float64 bits, including negative zero; invalid
numeric and unsupported syntax cases matched native null outcomes (syntax is a
configuration error in this API). Evidence:
`C:/wbpp195_benchmark_20261008/expansion_v2/selection/expression_comparison.json`.
This bounded fixture does not certify every transcendental argument or arbitrary
JavaScript expression. Native code runs only to produce development evidence.

A development-only replay of all 200 descriptor rows from
`C:/wbpp195_benchmark_20261008/evidence/wbpp_native_measurements.json` exactly
matches all 200 native BadFramesRejection decisions in
`C:/wbpp195_benchmark_20261008/wbpp/logs/20261008132740.log`:
the native default minimum 0.05 accepts 7 and rejects 193 for those particular
measurements. With minimum zero, the independent selection accepts all 200.
The later successful 193-frame benchmark explicitly used `minWeight=0`; its
seven losses are registration failures. Therefore neither a fixed 200-to-193
selection nor an assertion that the default threshold yields 193 is valid.
This replay verifies frame policies against native measurements; it does not
validate the independent GPU measurement algorithms that must produce them.

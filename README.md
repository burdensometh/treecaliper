# TreeCaliper

TreeCaliper is a small C++20 inference runtime for decision-tree ensembles. It keeps sparse feature presence separate from numeric zero, supports numeric and categorical splits, compiles validated trees into an immutable plan, returns per-tree contributions and path evidence, and includes a structurally independent reference evaluator.

## Compiled feature projection

When the feature dictionary is very large (for example a million features) but a model only splits on a handful of them, resolving every tree node through a per-row `unordered_map` hash lookup is wasteful. The compiler therefore emits a `FeatureProjection`:

- it covers **only the feature ids the trees actually split on**, de-duplicated and sorted into dense slots;
- each compiled split node stores its `feature_slot`, so traversal resolves a feature by direct indexed access instead of hashing;
- a row is converted **once** (`project_row`) into a slot-aligned `ProjectedRow` and the same projection is reused for scoring and evidence;
- missing entries stay absent (`present[slot] == 0`), which remains distinct from an explicit zero (`present[slot] == 1`, value `0.0`); numeric vs categorical kind is retained per slot;
- every projection records the dictionary generation and a content-addressed `layout_token` over the ordered `(id, kind)` slots, and `predict_projected` validates both before running, so a row projected for one model cannot be replayed against another model's slot layout. Models with identical layout content share a token and a projection safely.

The projected path fills the same `PathStep` fields (including the global feature id) as the sparse path, so scores and path evidence are item-for-item identical to the independent sparse reference evaluator.

## Build and run

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure
./build/treecaliper_cli inspect fixtures/models/mixed-v2.tcm
./build/treecaliper_cli score fixtures/models/mixed-v2.tcm temperature=2 country=99 pressure=8
./build/treecaliper_cli explain fixtures/models/mixed-v2.tcm temperature=-1 country=3 pressure=8
./build/treecaliper_cli compare fixtures/models/mixed-v2.tcm temperature=-1 country=3 pressure=8
./build/treecaliper_workload fixtures/models/mixed-v2.tcm
./build/treecaliper_projection_workload
```

`treecaliper_projection_workload` uses fixed constants and a fixed RNG seed for reproducible before/after work numbers: a 1,000,000-feature dictionary, 64 used features and projection slots, 64 trees of depth 8 (255 nodes each), 100,000 rows at fixed 75%/80% numeric/categorical sparsity, and two row shapes (8 and 128 unused entries per row). It reports the analytic work counts (sparse hash lookups, projection input entries, dropped unused entries, projected slot reads), one-time projection cost versus repeated traversal cost, and verifies every sampled row against the independent sparse reference.

The model format is line oriented and intentionally deterministic. `TREECALIPER 1` represents the legacy numeric-only format whose omitted missing direction is left. Version 2 records dictionary generations, aliases, categorical sets and explicit missing directions. Rows use `name=value`; `?` means absent, while `name=0` is an explicit value.

## Product boundaries

The runtime is designed for synthetic and local inference fixtures. It does not train models, fetch remote artifacts or operate on real profiles. Production code contains no hidden acceptance probes. Native tests and public fixtures live with the source; adversarial variants and author-only probe plans are stored outside this directory.

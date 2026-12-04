# TreeCaliper

TreeCaliper is a small C++20 inference runtime for decision-tree ensembles. It keeps sparse feature presence separate from numeric zero, supports numeric and categorical splits, compiles validated trees into an immutable plan, returns per-tree contributions and path evidence, and includes a structurally independent reference evaluator.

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
```

The model format is line oriented and intentionally deterministic. `TREECALIPER 1` represents the legacy numeric-only format whose omitted missing direction is left. Version 2 records dictionary generations, aliases, categorical sets and explicit missing directions. Rows use `name=value`; `?` means absent, while `name=0` is an explicit value.

### Categorical labels

A categorical `FEATURE` line may declare a stable label dictionary as an optional sixth token, either as `label=code` pairs or `code=label` pairs:

```
FEATURE 20 country CAT nation us=1,de=3
```

Rows may then submit either a label (`country=us`) or a legacy integer code (`country=3`); both resolve to the same category. An undeclared label (for example `country=france`) is still a present value -- it is not the same as an absent one -- and is routed by the node's declared unknown direction:

```
NODE 0 CAT 20 us,de RIGHT 1 2 UNKNOWN LEFT END
```

Categorical split sets accept labels (`us,de`) or raw codes (`1,3`). When a node omits the `UNKNOWN` clause, unknown labels default to the right branch, which leaves every pre-label model's integer routing unchanged. Saving and reloading a model preserves label identity and unknown paths, and existing v1/v2 models continue to score exactly as before. Path evidence records the stable label and whether a step was unknown, so a label and a code that happen to reach the same leaf remain distinguishable.

## Product boundaries

The runtime is designed for synthetic and local inference fixtures. It does not train models, fetch remote artifacts or operate on real profiles. Production code contains no hidden acceptance probes. Native tests and public fixtures live with the source; adversarial variants and author-only probe plans are stored outside this directory.

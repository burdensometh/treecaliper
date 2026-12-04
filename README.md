# TreeCaliper

TreeCaliper is a small C++20 inference runtime for decision-tree ensembles. It keeps sparse feature presence separate from numeric zero, supports numeric and categorical splits, compiles validated trees into an immutable plan, returns per-tree contributions and path evidence, and includes a structurally independent reference evaluator.

## Multi-target models

A model may emit several named outputs at once. Version 3 declares the target names, their canonical order and a base score per target; every leaf carries one value per declared target and each tree lists the target dimensions it contributes to. A tree may own only a subset of the outputs, but the total for every dimension is defined as that dimension's base plus the contributions of the trees that declare it, summed in model declaration order. Models without a target declaration stay scalar and keep the v1/v2 single-value behaviour.

```
TREECALIPER 3
REVISION demo-v3
TARGETS risk,comfort,stability
BASE 0,0.5,-1
DICTIONARY 9
FEATURE 10 temperature NUM temp
FEATURE 20 country CAT nation
FEATURE 30 pressure NUM -
TREE numeric primary 0,2 1.5
NODE 0 NUM 10 0 LEFT 1 2 END
LEAF 1 0.8,0,0.1
LEAF 2 -0.3,0,0.5
ENDTREE
...
```

The dimension names, their order and each tree's ownership survive a write/read cycle (and equality of the semantic fingerprint). Declared vector lengths that cannot match the target list — a base vector, a leaf vector, or a tree's dimension set — are rejected before compilation; so are duplicate or undeclared dimensions and any target declaration on a scalar (v1/v2) model. `score`, `explain`, batch prediction, group filtering, the path evidence and the independent reference all report the same per-dimension totals.

## Build and run

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure
./build/treecaliper_cli inspect fixtures/models/mixed-v2.tcm
./build/treecaliper_cli score fixtures/models/mixed-v2.tcm temperature=2 country=99 pressure=8
./build/treecaliper_cli explain fixtures/models/mixed-v2.tcm temperature=-1 country=3 pressure=8
./build/treecaliper_cli compare fixtures/models/mixed-v2.tcm temperature=-1 country=3 pressure=8
./build/treecaliper_cli score fixtures/models/multitarget-v3.tcm temperature=-1 country=3 pressure=8
./build/treecaliper_workload fixtures/models/mixed-v2.tcm
```

The model format is line oriented and intentionally deterministic. `TREECALIPER 1` represents the legacy numeric-only format whose omitted missing direction is left. Version 2 records dictionary generations, aliases, categorical sets and explicit missing directions. Version 3 adds named targets, per-target base vectors and per-tree dimension ownership. Rows use `name=value`; `?` means absent, while `name=0` is an explicit value.

## Product boundaries

The runtime is designed for synthetic and local inference fixtures. It does not train models, fetch remote artifacts or operate on real profiles. Production code contains no hidden acceptance probes. Native tests and public fixtures live with the source; adversarial variants and author-only probe plans are stored outside this directory.

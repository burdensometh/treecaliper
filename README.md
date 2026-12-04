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
./build/treecaliper_cli bound --threshold 0 fixtures/models/mixed-v2.tcm 'temperature=[-1,2]' 'country={1,3}?' 'pressure=[4,8]'
./build/treecaliper_workload fixtures/models/mixed-v2.tcm
```

The model format is line oriented and intentionally deterministic. `TREECALIPER 1` represents the legacy numeric-only format whose omitted missing direction is left. Version 2 records dictionary generations, aliases, categorical sets and explicit missing directions. Rows use `name=value`; `?` means absent, while `name=0` is an explicit value.

## Partial-input bounds (`bound`)

The caliper answers a different question than `score`: given a row where some
features carry an allowed *domain* instead of one value, what are the lowest and
highest total scores over every legal completion, and can the classification
still be decided?

Domain tokens keep missingness and explicit values strictly separate:

| Token | Meaning |
| --- | --- |
| `name=v` | one fixed present value (`name=0` stays an explicit zero, never missing) |
| `name=?` / `name=MISSING` | fixed missing |
| `name=[a,b]`, `name=(a,b]`, … | numeric interval with open/closed ends; `inf`/`-inf` allowed |
| `name={1,2,3}` | categorical set of present codes |
| `name=v?`, `name=[a,b]?`, `name={1}?` | the present domain **or** missing, as two distinct routes |

Features never mentioned are treated as fixed missing, matching sparse row
semantics. One feature takes a single value shared by every tree: the analyzer
couples the trees through one abstract state per feature rather than letting
each tree independently pick its favourite leaf.

Output distinguishes three levels of certainty:

- `outer_low`/`outer_high` — a sound envelope that always covers the true
  coupled range, built from per-tree independent relaxations.
- `low`/`high` — the best extremes actually found, each with a concrete
  `witness_row` that is independently replayed through the compiled plan
  (`witness_verified`). These are the proven optimum whenever `exact=true`.
- When the branch-and-bound search hits `--budget`, `exact` becomes `false`,
  `cutoff=true`, no witness is fabricated, and the envelope still holds. The
  classification is reported as `exact-enumeration`, `envelope` (decided from
  the conservative bounds alone), or `inconclusive`.

`--threshold T` sets the decision boundary (label 1 iff `score > T`);
`--group G` restricts the analysis to one tree group. Options must precede the
model path.


## Product boundaries

The runtime is designed for synthetic and local inference fixtures. It does not train models, fetch remote artifacts or operate on real profiles. Production code contains no hidden acceptance probes. Native tests and public fixtures live with the source; adversarial variants and author-only probe plans are stored outside this directory.

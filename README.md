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
./build/treecaliper_cli classify fixtures/models/mixed-v2.tcm 1 --verify temperature=-1 country=3 pressure=8
./build/treecaliper_cli classify fixtures/models/mixed-v2.tcm 0.5 --group safety temperature=2 country=99
./build/treecaliper_workload fixtures/models/mixed-v2.tcm
```

## Proven early stopping for binary classification

Binary classification only asks whether the score crosses a threshold, so the
runtime can stop before every tree runs. `Predictor::classify` (and the
`classify` CLI command) implements early stopping with a machine-checkable
proof; the full-score path (`Predictor::predict`) is unchanged.

- **Compile-time conservative bounds.** For each tree the compiler records the
  minimum and maximum of `weight * leaf_value` over every leaf. The extrema are
  taken over the products themselves, so **negative-weight trees** are handled
  correctly (a large leaf behind a negative weight becomes the *smallest*
  contribution). It then builds suffix bounds: entry `i` brackets the total
  contribution of trees `[i, n)`, plus one table per group. All bounds are
  accumulated in `long double` and rounded **outwards** when stored, so every
  achievable score stays inside the stored interval under floating point.
- **Runtime decision.** Trees are evaluated in model order with the same Kahan
  accumulation as a full run. Before each tree, the runtime adds the worst-case
  remaining interval to the score already computed. It stops only when the whole
  interval is **strictly** on one side of the threshold:
  `worst_lower > threshold` proves positive, `worst_upper < threshold` proves
  negative. A bound **equal to the threshold never stops** — equality is on the
  boundary, and positive requires the score to be strictly above — so
  evaluation continues until the side is unambiguous.
- **Group filtering.** A `--group` filter selects the matching suffix table;
  excluded trees neither run nor consume any of the remaining budget.
- **The proof.** Each result carries an `EarlyStopProof` with the evaluated
  contributions, evaluated/skipped counts, the conservative remaining bounds,
  the worst-case score interval, whether it stopped early, a decision code
  (`positive-decided`, `negative-decided`, `exhausted`) and a textual rationale.
  With `--verify` the CLI additionally runs an independent full execution on
  both the compiled plan and the structurally separate reference evaluator and
  confirms all three produce the same label.

The model format is line oriented and intentionally deterministic. `TREECALIPER 1` represents the legacy numeric-only format whose omitted missing direction is left. Version 2 records dictionary generations, aliases, categorical sets and explicit missing directions. Rows use `name=value`; `?` means absent, while `name=0` is an explicit value.

## Product boundaries

The runtime is designed for synthetic and local inference fixtures. It does not train models, fetch remote artifacts or operate on real profiles. Production code contains no hidden acceptance probes. Native tests and public fixtures live with the source; adversarial variants and author-only probe plans are stored outside this directory.

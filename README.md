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
./build/treecaliper_cli attest fixtures/models/mixed-v2.tcm temperature=-1 country=3 pressure=8
./build/treecaliper_cli compare fixtures/models/mixed-v2.tcm temperature=-1 country=3 pressure=8
./build/treecaliper_workload fixtures/models/mixed-v2.tcm
```

The model format is line oriented and intentionally deterministic. `TREECALIPER 1` represents the legacy numeric-only format whose omitted missing direction is left. Version 2 records dictionary generations, aliases, categorical sets and explicit missing directions. Rows use `name=value`; `?` means absent, while `name=0` is an explicit value.

## Evidence disclosure modes

`explain` emits full path evidence (`EVIDENCE 2`): every step records the raw feature value or category code next to the routing decision. `attest` emits predicate-level minimal-disclosure evidence (`PREDICATE-EVIDENCE 2`) for auditors who must not see raw feature values. Each step records only feature existence, the predicate outcome (the `<=` comparison result or the set-membership conclusion) and the routing direction, while the document still binds the model fingerprint, row identity, tree and node order, leaves and contributions into the digest.

A verifier holding the original row calls `verify_predicate_evidence`, which re-executes the compiled plan and reports assurance level `full-replay`. A verifier without the row calls `verify_predicate_evidence_structure`, which checks digest integrity, tree and node order, routing rules and the score summary, and reports the lower level `structure-only` because predicate outcomes cannot be re-executed. Missing features and explicit zeros stay distinct in both modes: an absent feature carries no predicate outcome and must follow the node missing direction, while an explicit zero stays present and evaluates its predicate normally. The full evidence format is unchanged and remains readable as before.

## Product boundaries

The runtime is designed for synthetic and local inference fixtures. It does not train models, fetch remote artifacts or operate on real profiles. Production code contains no hidden acceptance probes. Native tests and public fixtures live with the source; adversarial variants and author-only probe plans are stored outside this directory.

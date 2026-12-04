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
./build/treecaliper_cli diff fixtures/models/mixed-v2.tcm fixtures/models/mixed-v3.tcm temperature=-1 country=3 pressure=8
./build/treecaliper_cli diff fixtures/models/mixed-v2.tcm fixtures/models/mixed-v3.tcm --group safety --out review.revdiff temperature=-1 country=3 pressure=8
./build/treecaliper_cli reopen fixtures/models/mixed-v2.tcm fixtures/models/mixed-v3.tcm review.revdiff
./build/treecaliper_workload fixtures/models/mixed-v2.tcm
```

The model format is line oriented and intentionally deterministic. `TREECALIPER 1` represents the legacy numeric-only format whose omitted missing direction is left. Version 2 records dictionary generations, aliases, categorical sets and explicit missing directions. Rows use `name=value`; `?` means absent, while `name=0` is an explicit value.

## Cross-revision review

`diff` scores one sparse row against two model packages and aligns their identities before comparing.

- **Dictionary alignment.** Each old feature is resolved through its canonical name and every alias. A comparison is refused when a name is missing on the new side, one old feature's names split across different new features, two old features collapse onto one new feature, or the feature kind changed. When only the numeric id changed, the same row input is reused: the row is parsed independently against each dictionary and the remapped old-side row must equal the directly parsed new-side row, otherwise the input is not genuinely shared and the comparison is refused.
- **Tree alignment.** Trees with the same name are matched directly. Trees left unmatched are paired by an exact structural signature (group, weight and every node rendered with canonical feature names); a unique old/new signature match is reported as a rename, while a signature shared by more than one tree on either side is ambiguous and the comparison is refused. Remaining trees are listed separately as added or removed.
- **Group filtering and reconciliation.** `--group` keeps every tree in the alignment but only accumulates the selected group into the totals. Each revision's base score plus its per-group weighted contributions must equal its total score, the per-group old contribution plus the group delta must equal the new contribution, and the base delta plus the group delta must equal the score delta. The report records whether the whole decomposition reconciles.
- **Deferred reopen.** `--out` writes a deterministic, digest-signed `REVDIFF 1` record holding both revisions, fingerprints, dictionary generations, the original row and every aligned contribution. `reopen` replays the comparison against the two supplied packages and rejects a record whose digest changed, whose packages are not the originally recorded revisions (fingerprint mismatch), or whose replayed alignment or totals differ.


## Product boundaries

The runtime is designed for synthetic and local inference fixtures. It does not train models, fetch remote artifacts or operate on real profiles. Production code contains no hidden acceptance probes. Native tests and public fixtures live with the source; adversarial variants and author-only probe plans are stored outside this directory.

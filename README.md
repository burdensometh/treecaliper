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

The model format is line oriented and intentionally deterministic. `TREECALIPER 1` represents the legacy numeric-only format whose omitted missing direction is left. Version 2 records dictionary generations, aliases, categorical sets and explicit missing directions, and writes decimal numbers with round-trip precision. Version 3 keeps the version 2 grammar but renders every floating-point scalar as a C99 hexadecimal floating literal (for example `0x1.999999999999ap-4`), so the exact binary64 bit pattern of each split threshold — including adjacent doubles, signed zero and subnormals — survives every save/reopen cycle unchanged. The reader accepts both decimal and hexadecimal numerals in every format, so v1 and v2 files keep loading and execute according to their actual text; rewrites normalize decimal values to the canonical representation of the target version. Model fingerprints are hashes of that canonical text, which makes them distinguish one-ULP threshold changes that move a boundary sample to another leaf while remaining stable when the same model is saved repeatedly. Compiled plans and path evidence bind to that fingerprint as their identity. Rows use `name=value`; `?` means absent, while `name=0` is an explicit value.

## Product boundaries

The runtime is designed for synthetic and local inference fixtures. It does not train models, fetch remote artifacts or operate on real profiles. Production code contains no hidden acceptance probes. Native tests and public fixtures live with the source; adversarial variants and author-only probe plans are stored outside this directory.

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

## Parallel tree evaluation and determinism

`Predictor::predict` evaluates a row's trees concurrently on a small process-wide
thread pool, then assembles the `TreeContribution` vector in stored model order
and performs one fixed-order `long double` accumulation (the same ordered
accumulation the independent `ReferenceEvaluator` uses). Tree evaluation is a
pure function of the compiled tree and the sparse row, so:

* the total score is bit-identical for any worker count and any task completion
  order;
* per-tree contributions always appear in model order (group filtering is a
  stable scan that keeps that order and always adds `base_score`);
* canonical evidence bytes and the FNV-1a evidence digest are byte-stable
  across runs and thread counts;
* large-cancellation leaf scores agree with the sequential reference
  bit-for-bit on the total (and within the established `1e-12` relative
  tolerance via `compare_predictions`);
* if any tree throws (for example a feature kind mismatch), the exception is
  captured by the parallel tasks, all tasks drain, and the original exception
  is rethrown — `predict`/`predict_batch` fail the whole row (or batch) and never
  return partial results.

Worker count configuration, in precedence order:

1. `PredictOptions::worker_threads` per call (`0` = auto; `1` forces serial;
   values `>= 2` force the parallel path even for small ensembles);
2. the `Predictor(CompiledModel, std::size_t worker_threads)` constructor
   default;
3. the `TREECALIPER_WORKERS`, `TREECALIPER_THREADS`,
   `TREECALIPER_PARALLEL_THREADS` or `OMP_NUM_THREADS` environment variable;
4. `std::thread::hardware_concurrency()` (fallback `1`).

Small ensembles below an internal tree-count threshold stay on the inline serial
path to avoid dispatch overhead (this keeps the 100k-row legacy workload at its
original throughput). The CLI accepts an optional `--threads N` flag before the
row tokens, e.g.
`treecaliper_cli explain MODEL --threads 4 temperature=1`.

## Reproducible representative workload

`fixtures/models/representative-large.tcm` is a checked-in, byte-reproducible
large ensemble (640 trees / ~38k nodes, fixed generator seed `20261204`) with
three cohorts: a cancellation cohort (opposite `1e12` leaf scores with small
residuals), a deep-chain cohort (256 trees with 64-step paths — the serial
hotspot shape) and a seeded complete-tree bush cohort with mixed numeric and
categorical splits and the `cancel`/`deep`/`bulk` groups.

Run the thread-matrix verification (determinism, reference agreement and
evidence checks are built in; non-zero exit on failure):

```sh
# End-to-end: build, synth matrix at threads=1,2,4,8, and CLI byte comparison.
./benchmarks/run_parallel_workload.sh
# Or run the modes directly:
./build/treecaliper_workload synth                      # generate + matrix in memory
./build/treecaliper_workload synth emit=/tmp/large.tcm  # also emit the model
./build/treecaliper_workload parallel fixtures/models/representative-large.tcm \
    rows=24 repeats=3 threads=1,2,4,8
TREECALIPER_WORKERS=1 ./build/treecaliper_cli explain \
    fixtures/models/representative-large.tcm temperature=1 rep_category=3 \
    pressure=8 humidity=2 wind=-1 region=2
```

The workload prints one `MATRIX ...` line per worker count with best elapsed
time, checksum and reference/evidence error counts, plus `DETERMINISM ok`,
`REFERENCE ok` and `EVIDENCE ok` verdicts. All randomness is seeded; the emitted
fixture regenerates byte-identically.

## Product boundaries

The runtime is designed for synthetic and local inference fixtures. It does not train models, fetch remote artifacts or operate on real profiles. Production code contains no hidden acceptance probes. Native tests and public fixtures live with the source; adversarial variants and author-only probe plans are stored outside this directory.

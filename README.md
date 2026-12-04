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

## Revision-pinned model repository

`treecaliper/repository.hpp` adds a thread-safe `ModelRepository` for online batches that may cross a model hot-update. It is header-only and sits on top of the unchanged `Predictor`/`Compiler` entry points.

```cpp
treecaliper::ModelRepository repo;
repo.publish(load_model("fixtures/models/mixed-v2.tcm"));  // compile + validate first

// A batch pins the current revision exactly when it starts.
treecaliper::RevisionBatch batch = repo.begin_batch();
repo.publish_text(new_model_text);          // atomic hot-update while the batch runs
auto results = batch.predict_batch(rows);   // every row uses the pinned revision;
for (const auto& r : results) assert(r.revision == batch.revision());

// New batches observe the atomically published revision.
auto fresh = repo.begin_batch();             // fresh.revision() == new revision
```

Guarantees:

- **Revision pinning per batch** — `begin_batch()` (and `acquire(revision)`) returns a `RevisionBatch` holding a strong `shared_ptr<ModelRevision>`; all rows go through that one compiled plan, and each `Prediction` carries the pinned `revision` and `fingerprint`.
- **Atomic publication** — `publish(Ensemble)`, `publish(string_view)`, `publish_text`, `publish_file` and `publish_compiled` fully compile/validate before the mutex-protected registry/current swap. New batches see either the old or the new revision, never a partial one.
- **Failure isolation** — a parse, compile, validation or duplicate-revision conflict throws before the commit point, so the current model and all in-flight pins keep serving. A failed revision id can be published again once fixed.
- **Retention and reclamation** — the registry strongly owns every published revision. `reclaim()` (aliases `gc`, `prune`, `collect`) removes only superseded revisions with no external strong holder; a revision still held by a `RevisionBatch` or a returned `shared_ptr<ModelRevision>` is retained and keeps inferring. After every holder releases and the sweep runs, `has_revision(id)` is false and `acquire(id)` throws. `holder_count(id)` reports outstanding pins.
- **Backward compatibility** — `Predictor(CompiledModel)`, `Predictor::predict` and `Predictor::predict_batch` are unchanged; `ModelRevision::predict` delegates to an owned `Predictor`, and evidence verification works with `batch.predictor()`.

The repository semantics (pinning across a publish, failure isolation, held-revision retention and sweep, and concurrent publish/batch/reclaim stress) are covered by `treecaliper_repository_tests`, which `ctest` builds and runs alongside `treecaliper_tests`. Compatibility aliases `ModelRegistry`, `Batch`, `RevisionLease`, `publish_model`, `open_batch`, `gc`, etc. and the `treecaliper/model_repository.hpp` / `treecaliper/registry.hpp` include shims are provided for alternate naming conventions.

## Product boundaries

The runtime is designed for synthetic and local inference fixtures. It does not train models, fetch remote artifacts or operate on real profiles. Production code contains no hidden acceptance probes. Native tests and public fixtures live with the source; adversarial variants and author-only probe plans are stored outside this directory.

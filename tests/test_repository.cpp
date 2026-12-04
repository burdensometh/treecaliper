#include "treecaliper/evidence.hpp"
#include "treecaliper/model_repository.hpp"
#include "treecaliper/registry.hpp"
#include "treecaliper/repository.hpp"
#include "treecaliper/reference.hpp"

#include <atomic>
#include <cmath>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

using namespace treecaliper;
namespace {

int failures = 0;
void check(bool condition, const char* message) {
  if (!condition) { ++failures; std::cerr << "FAIL: " << message << '\n'; }
}
template <class Function>
void rejects(Function function, const char* message) {
  try { function(); check(false, message); } catch (const std::exception&) {}
}
std::filesystem::path fixture(const char* relative) {
  return std::filesystem::path(TREECALIPER_SOURCE_DIR) / relative;
}
bool close(double a, double b) { return std::abs(a - b) < 1e-12; }

SparseRow numeric_row(std::string key, double value) {
  SparseRow row(std::move(key));
  row.set_numeric(10, value);
  return row;
}

// One numeric split on feature 10 at threshold 0: value <= 0 (and missing,
// default-left) routes to the left leaf; value > 0 routes to the right leaf.
std::string simple_model_text(const std::string& revision, double left_leaf, double right_leaf) {
  std::ostringstream out;
  out << "TREECALIPER 2\n"
      << "REVISION " << revision << '\n'
      << "BASE 0\n"
      << "DICTIONARY 1\n"
      << "FEATURE 10 x NUM -\n"
      << "TREE t g 1\n"
      << "NODE 0 NUM 10 0 LEFT 1 2 END\n"
      << "LEAF 1 " << std::setprecision(17) << left_leaf << '\n'
      << "LEAF 2 " << std::setprecision(17) << right_leaf << '\n'
      << "ENDTREE\n";
  return out.str();
}

std::string cyclic_model_text(const std::string& revision) {
  std::ostringstream out;
  out << "TREECALIPER 2\n"
      << "REVISION " << revision << '\n'
      << "BASE 0\n"
      << "DICTIONARY 1\n"
      << "FEATURE 10 x NUM -\n"
      << "TREE t g 1\n"
      << "NODE 0 NUM 10 0 LEFT 1 1 END\n"
      << "NODE 1 NUM 10 0 LEFT 0 2 END\n"
      << "LEAF 2 1\n"
      << "ENDTREE\n";
  return out.str();
}

std::string concurrency_model_text(int n) {
  const double magnitude = 7000.0 + static_cast<double>(n);
  return simple_model_text("cc-" + std::to_string(n), -magnitude, magnitude);
}

void test_batch_pins_revision_across_hot_update() {
  ModelRepository repo;
  auto v1 = repo.publish_text(simple_model_text("repo-v1", 100.0, 200.0));
  check(v1->revision() == "repo-v1", "publish returns the published revision");

  // Batch starts on v1 and processes its first chunk before the hot update.
  RevisionBatch batch = repo.begin_batch();
  check(batch.revision() == "repo-v1", "batch pins the current revision at start");
  std::vector<SparseRow> rows = {
      numeric_row("r-left", -1.0),   // -> left leaf 100
      numeric_row("r-zero", 0.0),    // threshold is <=: left leaf 100
      numeric_row("r-right", 1.0),   // -> right leaf 200
      SparseRow("r-missing"),        // missing direction LEFT -> leaf 100
  };
  const double expected_v1[4] = {100.0, 100.0, 200.0, 100.0};
  const double expected_v2[4] = {1000.0, 1000.0, 2000.0, 1000.0};

  auto chunk_one = batch.predict_batch({rows[0], rows[1]});
  for (std::size_t i = 0; i < 2; ++i) {
    check(chunk_one[i].revision == "repo-v1", "first chunk carries pinned revision");
    check(close(chunk_one[i].score, expected_v1[i]), "first chunk executes v1");
  }

  // Model hot-update lands while the batch is still processing.
  repo.publish_text(simple_model_text("repo-v2", 1000.0, 2000.0));
  check(repo.current_revision() == "repo-v2", "new current revision is published atomically");
  check(batch.revision() == "repo-v1", "in-flight batch keeps its pinned revision");

  auto chunk_two = batch.predict_batch({rows[2], rows[3]});
  for (std::size_t j = 0; j < 2; ++j) {
    const std::size_t i = j + 2;
    check(chunk_two[j].revision == "repo-v1", "second chunk still carries the original revision");
    check(chunk_two[j].fingerprint == v1->fingerprint(), "second chunk uses pinned fingerprint");
    check(close(chunk_two[j].score, expected_v1[i]), "second chunk still executes v1");
  }

  // A brand-new batch after the publish must see v2 for every row.
  RevisionBatch fresh = repo.begin_batch();
  check(fresh.revision() == "repo-v2", "new batch observes the new revision");
  auto fresh_results = fresh.predict_batch(rows);
  check(fresh_results.size() == rows.size(), "one result per row");
  for (std::size_t i = 0; i < rows.size(); ++i) {
    check(fresh_results[i].revision == "repo-v2", "new batch results carry new revision");
    check(close(fresh_results[i].score, expected_v2[i]), "new batch executes v2");
  }

  // Repository-level one-shot inference also follows the current revision.
  auto one_shot = repo.predict_batch(rows);
  for (std::size_t i = 0; i < rows.size(); ++i)
    check(one_shot[i].revision == "repo-v2" && close(one_shot[i].score, expected_v2[i]),
          "repository predict_batch uses current revision");

  // The pinned handle's direct Predictor agrees with batch execution.
  auto direct = v1->predict(rows[2]);
  check(direct.revision == "repo-v1" && close(direct.score, expected_v1[2]),
        "ModelRevision::predict matches the pinned batch");
}

void test_failed_publish_never_replaces_current() {
  ModelRepository repo;
  repo.publish_text(simple_model_text("keep-v1", 1.0, 2.0));
  const auto current_before = repo.current();

  rejects([&] { repo.publish_text(cyclic_model_text("bad-cycle")); },
          "compiler rejects cyclic model");
  check(repo.current_revision() == "keep-v1", "compile failure keeps current revision");
  check(repo.current().get() == current_before.get(), "current revision object is not replaced");

  rejects([&] { repo.publish_text("NOT A TREECALIPER MODEL\n"); },
          "parse failure is reported");
  check(repo.current_revision() == "keep-v1", "parse failure keeps current revision");

  rejects([&] { repo.publish_text(simple_model_text("keep-v1", 999.0, 999.0)); },
          "same revision id with different content is rejected");
  check(repo.current_revision() == "keep-v1", "conflicting publish keeps current revision");

  auto served = repo.predict_batch({numeric_row("right", 1.0)});
  check(served.size() == 1 && served[0].revision == "keep-v1" && close(served[0].score, 2.0),
        "current model still serves its original scores after failures");

  // A revision id whose earlier publish failed is free to publish once valid.
  auto recovered = repo.publish_text(simple_model_text("bad-cycle", 5.0, 6.0));
  check(recovered->revision() == "bad-cycle", "previously failed revision id can be published");
  check(repo.current_revision() == "bad-cycle", "successful publish advances current");
  auto recovered_rows = repo.predict_batch({numeric_row("right", 1.0)});
  check(close(recovered_rows[0].score, 6.0), "newly published model serves correctly");

  // Publishing a valid Ensemble object through the Ensemble overload works.
  std::istringstream ensemble_input{simple_model_text("ensemble-v", 7.0, 8.0)};
  auto ensemble = parse_model(ensemble_input);
  repo.publish(ensemble);
  check(repo.current_revision() == "ensemble-v", "publish(Ensemble) commits revision");
}

void test_old_revision_retention_and_reclaim() {
  ModelRepository repo;
  auto v1_handle = repo.publish_text(simple_model_text("ret-v1", 10.0, 20.0));

  {
    RevisionBatch batch = repo.begin_batch();  // pins ret-v1
    repo.publish_text(simple_model_text("ret-v2", 100.0, 200.0));
    check(repo.current_revision() == "ret-v2", "ret-v2 is current");
    check(repo.has_revision("ret-v1"), "registry knows old revision while held");
    check(repo.is_retained("ret-v1"), "old revision is retained by the batch");
    check(repo.holder_count("ret-v1") >= 2, "holder count includes publish handle and batch");
    check(repo.revision_count() == 2, "both revisions are live");
    check(repo.reclaim() == 0, "reclaim does not sweep a batch-held revision");

    {
      RevisionBatch held = repo.acquire("ret-v1");
      auto result = held.predict_batch({numeric_row("right", 1.0)});
      check(result[0].revision == "ret-v1" && close(result[0].score, 20.0),
            "held old revision continues inference");
    }  // `held` released here

    batch.release();
    check(!batch.active(), "explicit release deactivates the batch handle");
    v1_handle.reset();  // drop the standalone publish handle too

    check(repo.holder_count("ret-v1") == 0, "no strong holders remain after release");
    const std::size_t swept = repo.reclaim();
    check(swept >= 1, "reclaim sweeps the released old revision");
    check(!repo.has_revision("ret-v1"), "reclaimed revision is no longer available");
    rejects([&] { repo.acquire("ret-v1"); }, "acquiring a reclaimed revision throws");
    check(repo.current_revision() == "ret-v2", "reclaim leaves current revision alone");
    check(repo.revision_count() == 1, "only the current revision remains live");
  }

  // RAII: a batch scoped to a block releases its pin at block exit.
  ModelRepository repo2;
  repo2.publish_text(simple_model_text("raii-a", 1.0, 2.0));
  repo2.publish_text(simple_model_text("raii-b", 3.0, 4.0));
  {
    RevisionBatch old = repo2.acquire("raii-a");
    check(old.revision() == "raii-a", "scoped batch pins the old revision");
    check(repo2.reclaim() == 0, "scoped held revision is not reclaimed");
  }
  check(repo2.gc() == 1, "RAII release followed by gc sweeps old revision");
  check(!repo2.has_revision("raii-a"), "RAII-released revision is gone");
  check(repo2.current_revision() == "raii-b", "RAII scenario keeps new current");
}

void test_concurrent_hot_updates() {
  ModelRepository repo;
  constexpr int PUBLISHES = 200;
  repo.publish_text(concurrency_model_text(0));  // ensure repository is non-empty

  std::atomic<int> thread_failures{0};
  auto worker = [&]() {
    try {
      for (int iteration = 0; iteration < 400; ++iteration) {
        RevisionBatch batch = repo.begin_batch();
        const std::string revision = batch.revision();
        const int n = std::stoi(revision.substr(3));  // "cc-<n>"
        const double magnitude = 7000.0 + static_cast<double>(n);
        std::vector<SparseRow> rows = {
            numeric_row("right", 1.0),   // +magnitude
            numeric_row("left", -1.0),   // -magnitude
            SparseRow("missing"),        // default-left -> -magnitude
        };
        auto results = batch.predict_batch(rows);
        const double expected[3] = {magnitude, -magnitude, -magnitude};
        if (results.size() != 3) { thread_failures.fetch_add(1); continue; }
        for (std::size_t i = 0; i < rows.size(); ++i) {
          if (results[i].revision != revision || results[i].fingerprint != batch.fingerprint())
            thread_failures.fetch_add(1);
          if (results[i].score != expected[i]) thread_failures.fetch_add(1);
        }
      }
    } catch (const std::exception&) {
      thread_failures.fetch_add(1);
    }
  };

  std::vector<std::thread> workers;
  for (int t = 0; t < 6; ++t) workers.emplace_back(worker);
  std::thread publisher([&]() {
    for (int n = 1; n < PUBLISHES; ++n) repo.publish_text(concurrency_model_text(n));
  });
  publisher.join();
  for (auto& worker_thread : workers) worker_thread.join();

  check(thread_failures.load() == 0,
        "concurrent batches always execute one consistent, correctly scored revision");
  check(repo.current_revision() == "cc-199", "publisher's last revision is current");
  const std::size_t swept = repo.reclaim();
  check(swept == static_cast<std::size_t>(PUBLISHES - 1),
        "all superseded revisions without holders are swept after quiescence");
  check(repo.revision_count() == 1, "only the final current revision survives reclaim");
}

void test_fixture_publish_evidence_and_predictor_compat() {
  const auto model = load_model(fixture("fixtures/models/mixed-v2.tcm"));

  // The original single-model Predictor entry points remain fully usable.
  Predictor predictor(Compiler{}.compile(model));
  auto row = parse_row("temperature=-1 country=3 pressure=8", model.dictionary, "proof-row");
  Prediction prediction = predictor.predict(row);
  check(prediction.revision == "demo-v2", "standalone Predictor still reports revision");
  PathEvidence evidence = make_evidence(prediction);
  check(verify_evidence(predictor, row, evidence).valid,
        "evidence verification still works with the standalone Predictor");
  auto batch_results = predictor.predict_batch({row});
  check(batch_results.size() == 1 && batch_results[0].revision == "demo-v2",
        "Predictor::predict_batch entry point unchanged");

  // The repository can publish the same fixture from disk.
  ModelRepository repo;
  auto revision = repo.publish_file(fixture("fixtures/models/mixed-v2.tcm"));
  check(revision->revision() == "demo-v2", "publish_file reads fixture revision");

  Prediction repo_prediction = repo.predict(row);
  check(repo_prediction.revision == "demo-v2", "repository prediction carries fixture revision");
  check(close(repo_prediction.score, prediction.score),
        "repository prediction matches standalone Predictor score");

  RevisionBatch batch = repo.begin_batch();
  Prediction batch_prediction = batch.predict(row);
  Difference difference = compare_predictions(batch_prediction, ReferenceEvaluator(model).evaluate(row));
  check(difference.equal, "pinned batch matches the independent reference evaluator");

  PathEvidence batch_evidence = make_evidence(batch_prediction);
  check(verify_evidence(batch.predictor(), row, batch_evidence).valid,
        "evidence verifies against the revision-owned Predictor");

  // PredictOptions (group filter, path capture) flow through the batch.
  auto grouped = batch.predict(row, PredictOptions{false, std::string("safety")});
  check(grouped.trees.size() == 1 && grouped.trees[0].tree == "pressure",
        "group filtering works through a pinned batch");
  auto no_path = batch.predict(row, PredictOptions{false, std::nullopt});
  check(no_path.trees.size() == 3 && no_path.trees[0].path.empty(),
        "path capture can be disabled through a pinned batch");
}

void test_empty_repository_and_naming_aliases() {
  ModelRepository repo;
  check(repo.empty(), "default repository starts empty");
  check(repo.current() == nullptr && repo.current_revision().empty(),
        "empty repository exposes null current and empty revision id");
  rejects([&] { repo.begin_batch(); }, "begin_batch on empty repository throws");
  rejects([&] { repo.acquire("missing"); }, "acquire on unknown revision throws");
  rejects([&] { repo.predict(numeric_row("x", 1.0)); }, "predict on empty repository throws");

  repo.publish_text(simple_model_text("alias-v", 1.0, 2.0));

  ModelRegistry registry;  // alias for ModelRepository
  registry.publish_text(simple_model_text("registry-v", 1.0, 2.0));
  check(registry.current_revision() == "registry-v", "ModelRegistry alias is the same type");

  ModelRepository::Batch nested_batch = repo.begin_batch();  // nested handle alias
  check(nested_batch.revision() == "alias-v", "ModelRepository::Batch alias works");
  Batch top_level_batch = repo.open_batch();  // namespace-level Batch alias + open_batch verb
  check(top_level_batch.revision() == "alias-v", "Batch alias and open_batch work");
  RevisionLease lease = repo.start_batch();
  check(lease.active() && lease.revision() == "alias-v", "RevisionLease alias and start_batch work");

  int calls = 0;
  repo.with_batch([&](RevisionBatch& batch) {
    ++calls;
    Prediction result = batch.predict(numeric_row("x", 1.0));
    check(result.revision == "alias-v" && close(result.score, 2.0),
          "with_batch pins the current revision for the callable");
  });
  check(calls == 1, "with_batch invokes the callable exactly once");

  auto named = repo.predict_batch_revision("alias-v", {numeric_row("right", 1.0)});
  check(named.size() == 1 && named[0].revision == "alias-v" && close(named[0].score, 2.0),
        "predict_batch_revision targets a named revision");

  check(repo.list_revisions().size() == 1, "list_revisions reports live ids");
  check(repo.prune() == 0 && repo.collect() == 0, "prune/collect reclaim aliases work");

  // Direct construction of a ModelRevision from a compiled plan.
  auto legacy = load_model(fixture("fixtures/models/legacy-v1.tcm"));
  ModelRevision standalone(Compiler{}.compile(legacy));
  check(standalone.revision() == "legacy-v1", "ModelRevision accepts a CompiledModel directly");
  Prediction legacy_prediction = standalone.predict(parse_row("", legacy.dictionary, "m"));
  check(close(legacy_prediction.score, -1.0), "standalone ModelRevision inference matches baseline");
}

void test_publish_overloads_and_constructors() {
  // publish(std::string_view) / publish(std::string) parse model text.
  ModelRepository text_repo;
  const std::string text = simple_model_text("text-overload", 11.0, 22.0);
  auto from_string = text_repo.publish(text);
  check(from_string->revision() == "text-overload", "publish(std::string) publishes text");
  auto from_literal = text_repo.publish(simple_model_text("literal-overload", 1.0, 2.0));
  check(from_literal->revision() == "literal-overload", "publish(temporary text) publishes");
  check(text_repo.current_revision() == "literal-overload", "text publish advances current");

  // Construct from a parsed Ensemble.
  std::istringstream input{simple_model_text("ctor-ensemble", 3.0, 4.0)};
  auto ensemble = parse_model(input);
  ModelRepository from_ensemble(ensemble);
  check(from_ensemble.current_revision() == "ctor-ensemble",
        "ModelRepository(Ensemble) publishes the initial model");
  auto score = from_ensemble.predict_batch({numeric_row("right", 1.0)});
  check(close(score[0].score, 4.0), "repository constructed from Ensemble serves it");

  // Construct from a model file path.
  ModelRepository from_path(fixture("fixtures/models/legacy-v1.tcm"));
  check(from_path.current_revision() == "legacy-v1",
        "ModelRepository(path) publishes the fixture file");
  auto legacy = from_path.predict(parse_row("", from_path.current()->model().dictionary, "m"));
  check(close(legacy.score, -1.0), "path-constructed repository serves legacy model");

  // publish_file and the load_and_publish alias agree.
  ModelRepository file_repo;
  file_repo.load_and_publish(fixture("fixtures/models/mixed-v2.tcm"));
  check(file_repo.current_revision() == "demo-v2", "load_and_publish alias works");
}

}  // namespace

int main() {
  test_batch_pins_revision_across_hot_update();
  test_failed_publish_never_replaces_current();
  test_old_revision_retention_and_reclaim();
  test_concurrent_hot_updates();
  test_fixture_publish_evidence_and_predictor_compat();
  test_empty_repository_and_naming_aliases();
  test_publish_overloads_and_constructors();
  if (failures) {
    std::cerr << failures << " repository test(s) failed\n";
    return 1;
  }
  std::cout << "all TreeCaliper repository tests passed\n";
  return 0;
}

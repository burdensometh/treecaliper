#include "treecaliper/compiled.hpp"
#include "treecaliper/evidence.hpp"
#include "treecaliper/feature.hpp"
#include "treecaliper/inference.hpp"
#include "treecaliper/model.hpp"
#include "treecaliper/reference.hpp"
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

using namespace treecaliper;
namespace {
int failures = 0;
void check(bool condition, const char* message) { if (!condition) { ++failures; std::cerr << "FAIL: " << message << '\n'; } }
template <class Function> void rejects(Function function, const char* message) { try { function(); check(false, message); } catch (const std::exception&) {} }
std::filesystem::path fixture(const char* relative) { return std::filesystem::path(TREECALIPER_SOURCE_DIR) / relative; }
bool close(double a, double b) { return std::abs(a-b) < 1e-12; }

Node make_leaf(std::uint32_t id, double value) { Node node; node.source_id = id; node.leaf = true; node.leaf_value = value; return node; }

// Small deterministic ensemble mixing cancellation pairs, deep chains and groups.
Ensemble make_parallel_test_model() {
  Ensemble model;
  model.format_version = 2;
  model.revision = "parallel-test-v1";
  model.base_score = 0.25;
  model.dictionary = FeatureDictionary(1);
  model.dictionary.add({10, "temperature", FeatureKind::Numeric, {"temp"}});
  model.dictionary.add({20, "country", FeatureKind::Categorical, {"nation"}});
  model.dictionary.add({30, "pressure", FeatureKind::Numeric, {}});

  // Cancellation pairs: every test row sets temperature=1, and the split
  // routes right (threshold -100, missing RIGHT) to the engineered leaves.
  const int pairs = 64;
  for (int k = 0; k < pairs; ++k) {
    Tree plus; plus.name = "cancel-plus-" + std::to_string(k); plus.group = "cancel"; plus.weight = 1.0;
    Node root; root.source_id = 0; root.split = SplitKind::NumericLessEqual; root.feature_id = 10;
    root.threshold = -100.0; root.missing = MissingDirection::Right; root.left = 1; root.right = 2;
    plus.nodes = {root, make_leaf(1, -1.0e15), make_leaf(2, 1.0e12 + (k + 1) * 1e-3)};
    model.trees.push_back(std::move(plus));
    Tree minus; minus.name = "cancel-minus-" + std::to_string(k); minus.group = "cancel"; minus.weight = 1.0;
    Node root2 = root;
    minus.nodes = {root2, make_leaf(1, -1.0e15), make_leaf(2, -1.0e12)};
    model.trees.push_back(std::move(minus));
  }
  // Deep chain trees on alternating features; all test rows follow the chain.
  for (std::uint32_t t = 0; t < 32; ++t) {
    const unsigned depth = 24;
    Tree tree; tree.name = "deep-" + std::to_string(t); tree.group = "deep";
    tree.weight = (t % 5 == 0) ? 0.5 : 1.0;
    tree.nodes.resize(2 * depth + 1);
    for (unsigned d = 0; d < depth; ++d) {
      Node& split = tree.nodes[2 * d];
      split.source_id = 2 * d; split.missing = MissingDirection::Left;
      split.left = static_cast<std::uint32_t>(2 * d + 2);
      split.right = static_cast<std::uint32_t>(2 * d + 1);
      if ((t + d) % 3 == 1) {
        split.split = SplitKind::CategoryIn; split.feature_id = 20; split.categories = {0, 1, 2, 3, 4, 5};
      } else {
        split.split = SplitKind::NumericLessEqual;
        split.feature_id = (t + d) % 2 ? 30 : 10; split.threshold = 100.0;
      }
      tree.nodes[2 * d + 1] = make_leaf(2 * d + 1, static_cast<double>((t + d) % 7) - 3.0);
    }
    tree.nodes[2 * depth] = make_leaf(2 * depth, -1.25 + 0.25 * static_cast<int>(t % 9));
    model.trees.push_back(std::move(tree));
  }
  // A few ordinary two-level trees in another group.
  for (int i = 0; i < 16; ++i) {
    Tree tree; tree.name = "bush-" + std::to_string(i); tree.group = "bulk"; tree.weight = 0.5;
    Node root; root.source_id = 0; root.feature_id = i % 2 ? 30 : 10;
    root.split = SplitKind::NumericLessEqual; root.threshold = 0.0;
    root.missing = i % 2 ? MissingDirection::Right : MissingDirection::Left; root.left = 1; root.right = 2;
    tree.nodes = {root, make_leaf(1, 2.0), make_leaf(2, -1.5)};
    model.trees.push_back(std::move(tree));
  }
  model.validate();
  return model;
}

SparseRow make_parallel_test_row() {
  SparseRow row("parallel-row");
  row.set_numeric(10, 1.0);
  row.set_category(20, 3);
  row.set_numeric(30, 8.0);
  return row;
}

void test_parallel_determinism_and_reference() {
  Ensemble model = make_parallel_test_model();
  Predictor predictor(Compiler{}.compile(model));
  ReferenceEvaluator reference(model);
  const SparseRow row = make_parallel_test_row();
  const std::size_t counts[] = {1, 2, 4, 8};
  double golden_score = 0.0;
  std::string golden_digest;
  std::string golden_bytes;
  std::vector<std::string> golden_order;
  for (std::size_t ci = 0; ci < sizeof(counts) / sizeof(counts[0]); ++ci) {
    const std::size_t threads = counts[ci];
    PredictOptions options{true, std::nullopt, threads};
    Prediction prediction = predictor.predict(row, options);
    PathEvidence evidence = make_evidence(prediction);
    const std::string bytes = canonical_evidence(evidence, false);
    if (ci == 0) {
      golden_score = prediction.score; golden_digest = evidence.digest;
      golden_bytes = bytes;
      golden_order.reserve(prediction.trees.size());
      for (const TreeContribution& tree : prediction.trees) golden_order.push_back(tree.tree);
    } else {
      check(prediction.score == golden_score, "parallel total is bit-stable across worker counts");
      check(evidence.digest == golden_digest, "evidence digest stable across worker counts");
      check(bytes == golden_bytes, "canonical path-evidence bytes stable across worker counts");
      check(prediction.trees.size() == golden_order.size(), "per-tree contribution count stable");
      for (std::size_t i = 0; i < prediction.trees.size() && i < golden_order.size(); ++i)
        check(prediction.trees[i].tree == golden_order[i], "per-tree contribution order is model order");
    }
    Prediction expected = reference.evaluate(row, PredictOptions{true, std::nullopt});
    Difference difference = compare_predictions(prediction, expected, 1e-12);
    if (!difference.equal) {
      std::cerr << "parallel reference mismatch at threads=" << threads << " delta=" << difference.score_delta << '\n';
      for (const auto& problem : difference.problems) std::cerr << "  " << problem << '\n';
    }
    check(difference.equal, "parallel prediction matches independent sequential reference");
    check(difference.score_delta == 0.0, "ordered long-double reduction matches reference bits");
  }
  // Repeated runs at the highest count stay byte-identical.
  for (int repeat = 0; repeat < 5; ++repeat) {
    Prediction prediction = predictor.predict(row, PredictOptions{true, std::nullopt, 8});
    check(make_evidence(prediction).digest == golden_digest, "repeated parallel run keeps digest");
  }
  // Default options (auto worker count + environment) take the parallel path too.
  Prediction automatic = predictor.predict(row);
  check(make_evidence(automatic).digest == golden_digest, "default auto parallelism is deterministic");

  // Group filtering keeps model order and baseline semantics and matches reference.
  for (const char* group : {"cancel", "deep", "bulk"}) {
    PredictOptions group_options{true, std::string(group), 4};
    Prediction grouped = predictor.predict(row, group_options);
    Prediction grouped_ref = reference.evaluate(row, group_options);
    check(compare_predictions(grouped, grouped_ref).equal, "group-filtered parallel matches reference");
    check(grouped.base_score == model.base_score, "base score is retained under group filter");
    std::vector<std::string> expected_names;
    for (const Tree& tree : model.trees) {
      if (tree.group == group) {
        expected_names.push_back(tree.name);
        check(grouped.trees[expected_names.size() - 1].group == group, "group filter only returns requested group");
      }
    }
    check(grouped.trees.size() == expected_names.size(), "group filter tree count preserved");
    for (std::size_t i = 0; i < grouped.trees.size(); ++i)
      check(grouped.trees[i].tree == expected_names[i], "group output keeps original model order");
  }
  // A group matching no trees returns just the baseline score, identically
  // across serial and parallel worker counts and versus the reference.
  for (std::size_t threads : {1u, 8u}) {
    PredictOptions empty_options{true, std::string("does-not-exist"), threads};
    Prediction empty = predictor.predict(row, empty_options);
    Prediction empty_ref = reference.evaluate(row, empty_options);
    check(empty.trees.empty(), "non-matching group yields no tree contributions");
    check(empty.score == model.base_score, "non-matching group keeps baseline score semantics");
    check(empty.score == empty_ref.score, "empty-group score matches reference");
  }
}

void test_representative_fixture_parallel() {
  const auto path = fixture("fixtures/models/representative-large.tcm");
  if (!std::filesystem::exists(path)) { std::cerr << "SKIP representative fixture (run workload synth emit)\n"; return; }
  Ensemble model = load_model(path);
  Predictor predictor(Compiler{}.compile(model));
  ReferenceEvaluator reference(model);
  SparseRow row("fixture-row");
  row.set_numeric(10, 1.0); row.set_category(20, 3); row.set_numeric(30, 8.0);
  row.set_numeric(40, 2.0); row.set_numeric(50, -1.0); row.set_category(60, 2);
  const std::size_t counts[] = {1, 2, 4, 8};
  std::string golden;
  double golden_score = 0.0;
  for (std::size_t ci = 0; ci < 4; ++ci) {
    Prediction prediction = predictor.predict(row, PredictOptions{true, std::nullopt, counts[ci]});
    const std::string bytes = canonical_evidence(make_evidence(prediction), false);
    if (ci == 0) { golden = bytes; golden_score = prediction.score; }
    else {
      check(prediction.score == golden_score, "fixture: score bit-stable across threads");
      check(bytes == golden, "fixture: evidence bytes identical across threads");
    }
    check(compare_predictions(prediction, reference.evaluate(row), 1e-12).equal, "fixture: matches sequential reference");
  }
  PredictOptions group_options{true, std::string("deep"), 8};
  check(compare_predictions(predictor.predict(row, group_options),
                            reference.evaluate(row, group_options), 1e-12).equal,
        "fixture deep-group filter matches reference");
}

void test_parallel_failure_is_atomic() {
  auto model = load_model(fixture("fixtures/models/mixed-v2.tcm"));
  Predictor predictor(Compiler{}.compile(model));
  // Feature 20 is categorical (country); feeding a numeric value makes the
  // category tree throw inside its evaluator.
  SparseRow bad("anomalous-row");
  bad.set_numeric(20, 1.0);
  bool serial_threw_invalid_argument = false;
  try { predictor.predict(bad, PredictOptions{true, std::nullopt, 1}); }
  catch (const std::invalid_argument&) { serial_threw_invalid_argument = true; }
  catch (const std::exception& error) { std::cerr << "unexpected serial error type: " << error.what() << '\n'; }
  check(serial_threw_invalid_argument, "anomalous tree fails serial row with its original error");

  bool parallel_threw_invalid_argument = false;
  try { predictor.predict(bad, PredictOptions{true, std::nullopt, 8}); }
  catch (const std::invalid_argument&) { parallel_threw_invalid_argument = true; }
  catch (const std::exception& error) { std::cerr << "unexpected parallel error type: " << error.what() << '\n'; }
  check(parallel_threw_invalid_argument, "anomalous tree fails the whole parallel row (no partial result)");

  // The predictor and its pool remain usable after the failed row.
  SparseRow good = parse_row("temperature=-1 country=3 pressure=8", model.dictionary, "recovery");
  Prediction recovered = predictor.predict(good, PredictOptions{true, std::nullopt, 8});
  check(close(recovered.score, 0.25), "predictor recovers after a failed parallel row");
  check(verify_evidence(predictor, good, make_evidence(recovered)).valid, "evidence still verifies after failure");

  // A batch containing one anomalous row must fail the entire batch.
  std::vector<SparseRow> batch{good, bad};
  rejects([&] { predictor.predict_batch(batch, PredictOptions{false, std::nullopt, 8}); },
          "predict_batch propagates the anomalous tree failure");
}

void test_cancellation_agrees_with_reference_exactly() {
  Ensemble model;
  model.format_version = 2; model.revision = "cancel-exact"; model.base_score = 0.0;
  model.dictionary = FeatureDictionary(1);
  model.dictionary.add({10, "f", FeatureKind::Numeric, {}});
  const int pairs = 256;
  for (int k = 0; k < pairs; ++k) {
    for (int side = 0; side < 2; ++side) {
      Tree tree; tree.name = std::string(side ? "neg-" : "pos-") + std::to_string(k);
      tree.group = "cancel"; tree.weight = (k % 3 == 0) ? 0.1 : 1.0;
      Node root; root.source_id = 0; root.feature_id = 10; root.split = SplitKind::NumericLessEqual;
      root.threshold = -100.0; root.missing = MissingDirection::Right; root.left = 1; root.right = 2;
      // Engineered leaf magnitudes are large enough to cancel across the pair;
      // the small positive residual survives only in the ordered accumulation.
      const double right_value = side ? -1.0e15 : (1.0e15 + (k + 1) * 0.5);
      tree.nodes = {root, make_leaf(1, 0.0), make_leaf(2, right_value)};
      model.trees.push_back(std::move(tree));
    }
  }
  model.validate();
  Predictor predictor(Compiler{}.compile(model));
  ReferenceEvaluator reference(model);
  SparseRow row("cancel-exact-row"); row.set_numeric(10, 1.0);
  const Prediction expected = reference.evaluate(row);
  for (std::size_t threads : {1u, 2u, 8u}) {
    Prediction actual = predictor.predict(row, PredictOptions{true, std::nullopt, threads});
    check(actual.score == expected.score, "large-cancellation total is bit-identical to sequential reference");
    Difference difference = compare_predictions(actual, expected, 1e-12);
    check(difference.equal, "large-cancellation ensemble stays within established tolerance");
  }
}


void test_sparse_semantics() {
  auto model = load_model(fixture("fixtures/models/mixed-v2.tcm"));
  Predictor predictor(Compiler{}.compile(model));
  auto missing = parse_row("country=1 pressure=0", model.dictionary, "missing");
  auto zero = parse_row("temperature=0 country=1 pressure=0", model.dictionary, "zero");
  check(!missing.present(10) && zero.present(10), "explicit zero must remain present");
  check(close(predictor.predict(missing).score, 2.25), "missing follows numeric default-left");
  check(close(predictor.predict(zero).score, 2.25), "zero compares at threshold rather than becoming missing");
  auto positive = parse_row("temperature=2 country=99 pressure=8", model.dictionary, "positive");
  check(close(predictor.predict(positive).score, 0.25), "mixed numeric/category/default routes score correctly");
}

void test_evidence_and_reference() {
  auto model = load_model(fixture("fixtures/models/mixed-v2.tcm"));
  Predictor predictor(Compiler{}.compile(model));
  auto row = parse_row("temperature=-1 country=3 pressure=8", model.dictionary, "proof-row");
  auto prediction = predictor.predict(row);
  auto reference = ReferenceEvaluator(model).evaluate(row);
  check(compare_predictions(prediction, reference).equal, "compiled and reference results match");
  auto evidence = make_evidence(prediction);
  check(verify_evidence(predictor, row, evidence).valid, "fresh evidence verifies");
  evidence.score += 1;
  check(verify_evidence(predictor, row, evidence).code == "digest-mismatch", "edited evidence fails digest before replay");
}

void test_legacy_and_remap() {
  auto legacy = load_model(fixture("fixtures/models/legacy-v1.tcm"));
  Predictor predictor(Compiler{}.compile(legacy));
  check(close(predictor.predict(parse_row("", legacy.dictionary, "m")).score, -1), "v1 omitted missing direction means left");
  FeatureDictionary target(2); target.add({99, "signal", FeatureKind::Numeric, {"legacy_signal"}});
  auto old_row = parse_row("signal=3", legacy.dictionary, "r");
  auto remapped = remap_row(old_row, legacy.dictionary, target);
  check(remapped.present(99) && !remapped.present(1), "dictionary remap follows canonical name");
}

void test_rejections_and_identity() {
  const char* cyclic = R"(TREECALIPER 2
REVISION bad
BASE 0
DICTIONARY 1
FEATURE 1 x NUM -
TREE t g 1
NODE 0 NUM 1 0 LEFT 1 1 END
NODE 1 NUM 1 0 LEFT 0 2 END
LEAF 2 1
ENDTREE
)";
  std::istringstream input(cyclic); auto model = parse_model(input);
  rejects([&] { Compiler{}.compile(model); }, "compiler rejects cyclic tree");
  auto good = load_model(fixture("fixtures/models/mixed-v2.tcm"));
  const auto first = Compiler::semantic_fingerprint(good); good.trees[0].weight = 2;
  check(first != Compiler::semantic_fingerprint(good), "tree weight belongs to semantic fingerprint");
  rejects([&] { parse_row("temperature=nan", good.dictionary, "bad"); }, "NaN input is rejected");
}
}

void test_concurrent_predict_calls() {
  const auto path = fixture("fixtures/models/representative-large.tcm");
  if (!std::filesystem::exists(path)) return;
  Ensemble model = load_model(path);
  Predictor predictor(Compiler{}.compile(model));
  ReferenceEvaluator reference(model);
  std::vector<SparseRow> rows;
  for (int i = 0; i < 8; ++i) {
    SparseRow row("conc-" + std::to_string(i));
    row.set_numeric(10, static_cast<double>(i) - 3.0);
    row.set_category(20, i % 6);
    row.set_numeric(30, 8.0 - i);
    row.set_numeric(40, 2.0);
    row.set_numeric(50, -1.0);
    row.set_category(60, i % 6);
    rows.push_back(std::move(row));
  }
  std::vector<std::string> digests(rows.size());
  std::vector<bool> reference_ok(rows.size(), true);
  std::vector<std::thread> workers;
  for (std::size_t t = 0; t < rows.size(); ++t) {
    workers.emplace_back([&, t] {
      Prediction prediction = predictor.predict(rows[t], PredictOptions{true, std::nullopt, 4});
      digests[t] = make_evidence(prediction).digest;
      Prediction expected = reference.evaluate(rows[t]);
      if (!compare_predictions(prediction, expected, 1e-12).equal) reference_ok[t] = false;
    });
  }
  for (std::thread& worker : workers) worker.join();
  for (std::size_t t = 0; t < rows.size(); ++t) {
    check(reference_ok[t], "concurrent Predictor calls each match the sequential reference");
    Prediction serial = predictor.predict(rows[t], PredictOptions{true, std::nullopt, 1});
    check(make_evidence(serial).digest == digests[t], "concurrent call result equals serial ordered result");
  }
}

int main() {
  test_sparse_semantics(); test_evidence_and_reference(); test_legacy_and_remap(); test_rejections_and_identity();
  test_parallel_determinism_and_reference();
  test_representative_fixture_parallel();
  test_parallel_failure_is_atomic();
  test_cancellation_agrees_with_reference_exactly();
  test_concurrent_predict_calls();
  if (failures) { std::cerr << failures << " test(s) failed\n"; return 1; }
  std::cout << "all TreeCaliper tests passed\n"; return 0;
}


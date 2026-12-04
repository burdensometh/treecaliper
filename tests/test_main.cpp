#include <algorithm>
#include "treecaliper/compiled.hpp"
#include "treecaliper/evidence.hpp"
#include "treecaliper/feature.hpp"
#include "treecaliper/inference.hpp"
#include "treecaliper/model.hpp"
#include "treecaliper/reference.hpp"
#include <cmath>
#include <filesystem>
#include <iostream>
#include <sstream>
#include <stdexcept>

using namespace treecaliper;
namespace {
int failures = 0;
void check(bool condition, const char* message) { if (!condition) { ++failures; std::cerr << "FAIL: " << message << '\n'; } }
template <class Function> void rejects(Function function, const char* message) { try { function(); check(false, message); } catch (const std::exception&) {} }
std::filesystem::path fixture(const char* relative) { return std::filesystem::path(TREECALIPER_SOURCE_DIR) / relative; }
bool close(double a, double b) { return std::abs(a-b) < 1e-12; }

void test_sparse_semantics() {
  auto model = load_model(fixture("fixtures/models/mixed-v2.tcm"));
  Predictor predictor(Compiler{}.compile(model));
  auto missing = parse_row("country=1 pressure=0", model.dictionary, "missing");
  auto zero = parse_row("temperature=0 country=1 pressure=0", model.dictionary, "zero");
  check(!missing.present(10) && zero.present(10), "explicit zero must remain present");
  check(close(predictor.predict(missing).score(), 2.25), "missing follows numeric default-left");
  check(close(predictor.predict(zero).score(), 2.25), "zero compares at threshold rather than becoming missing");
  auto positive = parse_row("temperature=2 country=99 pressure=8", model.dictionary, "positive");
  check(close(predictor.predict(positive).score(), 0.25), "mixed numeric/category/default routes score correctly");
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
  evidence.scores.front() += 1;
  check(verify_evidence(predictor, row, evidence).code == "digest-mismatch", "edited evidence fails digest before replay");
}

void test_legacy_and_remap() {
  auto legacy = load_model(fixture("fixtures/models/legacy-v1.tcm"));
  Predictor predictor(Compiler{}.compile(legacy));
  check(close(predictor.predict(parse_row("", legacy.dictionary, "m")).score(), -1), "v1 omitted missing direction means left");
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

void test_multitarget_vector() {
  auto model = load_model(fixture("fixtures/models/multitarget-v3.tcm"));
  check(model.targets.size() == 3, "v3 declares three named targets");
  check(model.targets[0] == "risk" && model.targets[1] == "comfort" && model.targets[2] == "stability",
        "target names and order are preserved");
  auto compiled = Compiler{}.compile(model);
  Predictor predictor(compiled);
  ReferenceEvaluator reference(model);

  auto row = parse_row("temperature=-1 country=3 pressure=8", model.dictionary, "vector-row");
  auto prediction = predictor.predict(row);
  check(prediction.dimensions() == 3, "prediction exposes three dimensions");
  // Expected: base (0,0.5,-1) + numeric(left: 0.8,0,0.1)*1.5 + category(left: 0,1.2,0)*0.5
  // + pressure(right: -0.5,0.3,0)*2 == (0.2,1.7,-0.85)
  check(close(prediction.score(0), 0.2) && close(prediction.score(1), 1.7) && close(prediction.score(2), -0.85),
        "per-dimension totals equal base plus declared-order contributions");
  check(close(prediction.score(), prediction.score(0)), "scalar accessor exposes dimension zero");

  // Sum invariant recomputed independently from the contribution vectors.
  // The runtime defines each total as base plus contributing trees in model
  // declaration order, so recomputation in that same order is bit-exact.
  for (std::size_t dimension = 0; dimension < 3; ++dimension) {
    double total = prediction.base_scores[dimension];
    for (const auto& tree : prediction.trees) total += tree.contributions[dimension];
    check(total == prediction.scores[dimension],
          "dimension total equals base plus tree contributions in declaration order");
  }

  // Trees own only declared dimensions; others stay neutral.
  check(prediction.trees[0].dimensions.size() == 2 && prediction.trees[0].contributions[1] == 0.0,
        "tree numeric owns risk and stability but not comfort");
  check(prediction.trees[1].dimensions.size() == 1 && prediction.trees[1].contributions[0] == 0.0,
        "tree category owns only comfort");
  check(prediction.trees[2].dimensions.size() == 2 && prediction.trees[2].contributions[2] == 0.0,
        "tree pressure owns risk and comfort but not stability");

  // Batch, group filter, reference and evidence all agree per dimension.
  const auto batch = predictor.predict_batch({row});
  check(compare_predictions(batch.front(), prediction).equal, "batch result matches single prediction");

  const auto grouped = predictor.predict(row, PredictOptions{true, std::string("primary")});
  check(grouped.trees.size() == 2, "group filter keeps only primary trees");
  for (std::size_t dimension = 0; dimension < 3; ++dimension) {
    double total = grouped.base_scores[dimension];
    for (const auto& tree : grouped.trees) total += tree.contributions[dimension];
    check(total == grouped.scores[dimension], "group-filtered totals stay per-dimension");
  }
  const auto grouped_reference = reference.evaluate(row, PredictOptions{true, std::string("primary")});
  check(compare_predictions(grouped, grouped_reference).equal, "group-filtered compiled matches reference");

  check(compare_predictions(prediction, reference.evaluate(row)).equal, "compiled matches reference per dimension");
  auto evidence = make_evidence(prediction);
  check(evidence.version == 3, "multi-target evidence uses version 3");
  check(verify_evidence(predictor, row, evidence).valid, "multi-target evidence verifies");
  auto tampered = evidence; tampered.scores[2] += 1;
  check(verify_evidence(predictor, row, tampered).code == "digest-mismatch", "tampered multi-target evidence rejected");
}

void test_multitarget_roundtrip() {
  auto model = load_model(fixture("fixtures/models/multitarget-v3.tcm"));
  const auto text = canonical_model_text(model);
  std::istringstream input(text);
  auto reparsed = parse_model(input);
  check(reparsed.targets == model.targets, "target order survives a write/read cycle");
  check(reparsed.base_scores == model.base_scores, "base vector survives a write/read cycle");
  for (std::size_t i = 0; i < model.trees.size(); ++i)
    check(reparsed.trees[i].dimensions == model.trees[i].dimensions, "tree dimension ownership survives a write/read cycle");
  check(Compiler::semantic_fingerprint(reparsed) == Compiler::semantic_fingerprint(model),
        "fingerprint is stable across write/read");

  // Saving and reloading through disk keeps the same declaration too.
  const auto path = std::filesystem::temp_directory_path() / "treecaliper-multitarget-roundtrip.tcm";
  save_model(model, path);
  auto reloaded = load_model(path);
  std::filesystem::remove(path);
  check(reloaded.targets == model.targets && reloaded.base_scores == model.base_scores,
        "disk round-trip preserves target declarations");
}

void test_multitarget_compile_rejections() {
  auto make = [](std::size_t target_count, std::size_t base_count, std::size_t leaf_count, std::vector<std::uint32_t> dims) {
    Ensemble model; model.format_version = 3; model.revision = "bad";
    for (std::size_t i = 0; i < target_count; ++i) model.targets.push_back("t" + std::to_string(i));
    model.base_scores.assign(base_count, 0.0);
    FeatureDictionary dictionary(1); dictionary.add({1, "x", FeatureKind::Numeric, {}});
    model.dictionary = std::move(dictionary);
    Tree tree; tree.name = "a"; tree.group = "g"; tree.dimensions = std::move(dims);
    Node split; split.source_id = 0; split.split = SplitKind::NumericLessEqual; split.feature_id = 1;
    split.threshold = 0; split.left = 1; split.right = 2;
    Node left; left.source_id = 1; left.leaf = true; left.leaf_values.assign(leaf_count, 1.0);
    Node right; right.source_id = 2; right.leaf = true; right.leaf_values.assign(leaf_count, 0.0);
    tree.nodes = {split, left, right}; model.trees.push_back(std::move(tree));
    return model;
  };
  rejects([&] { Compiler{}.compile(make(2, 1, 2, {0, 1})); }, "compile rejects short base vector");
  rejects([&] { Compiler{}.compile(make(2, 2, 1, {0, 1})); }, "compile rejects short leaf vector");
  rejects([&] { Compiler{}.compile(make(2, 2, 2, std::vector<std::uint32_t>{})); }, "compile rejects tree with no dimensions");
  rejects([&] { Compiler{}.compile(make(2, 2, 2, {0, 9})); }, "compile rejects undeclared dimension");
  check(Compiler{}.compile(make(2, 2, 2, {0, 1})).dimensions() == 2, "well-formed vector model compiles");
}

void test_multitarget_dimension_order_normalization() {
  // A tree declaring its ownership out of canonical order still round-trips
  // in declared-target order, so repackaging is byte-stable.
  const char* unsorted = R"(TREECALIPER 3
REVISION order
TARGETS a,b,c
BASE 1,2,3
DICTIONARY 1
FEATURE 1 x NUM -
TREE t g 2,0 1
NODE 0 NUM 1 0 LEFT 1 2 END
LEAF 1 1,0,3
LEAF 2 4,0,6
ENDTREE
)";
  std::istringstream input(unsorted);
  auto model = parse_model(input);
  check(model.trees[0].dimensions == std::vector<std::uint32_t>({0, 2}),
        "ownership is normalized to canonical target order at parse");
  const auto text = canonical_model_text(model);
  std::istringstream reparsed_input(text);
  auto reparsed = parse_model(reparsed_input);
  check(reparsed.trees[0].dimensions == model.trees[0].dimensions, "normalized ownership survives a repackage");
  check(Compiler::semantic_fingerprint(reparsed) == Compiler::semantic_fingerprint(model),
        "out-of-order input fingerprints identically after normalization");
}

void test_multitarget_evidence_matches_reference() {
  auto model = load_model(fixture("fixtures/models/multitarget-v3.tcm"));
  auto compiled = Compiler{}.compile(model);
  Predictor predictor(compiled);
  ReferenceEvaluator reference(model);
  const std::vector<std::string> rows = {
      "temperature=-1 country=3 pressure=8",
      "temperature=2 country=99 pressure=8",
      "country=1 pressure=0",
      "",
  };
  for (const auto& text : rows) {
    auto row = parse_row(text, model.dictionary, text);
    auto prediction = predictor.predict(row);
    auto reprojected = reference.evaluate(row);
    auto evidence = make_evidence(prediction);
    check(verify_evidence(predictor, row, evidence).valid, "evidence verifies against compiled execution");
    check(compare_predictions(prediction, reprojected).equal, "compiled and reference agree per dimension");
    // Evidence produced from the reference result still verifies against the
    // compiled predictor, since both agree per dimension within tolerance.
    auto reference_evidence = make_evidence(reprojected);
    check(verify_evidence(predictor, row, reference_evidence).valid,
          "reference evidence verifies against compiled execution");
    for (std::size_t dimension = 0; dimension < prediction.dimensions(); ++dimension)
      check(close(prediction.scores[dimension], reference_evidence.scores[dimension]),
            "reference evidence carries the same per-dimension totals");
    // A legacy scalar-shaped evidence payload cannot verify against a vector model.
    PathEvidence legacy_shape = evidence;
    legacy_shape.version = 2;
    legacy_shape.scores = {evidence.scores.front()};
    check(verify_evidence(predictor, row, legacy_shape).code == "shape-mismatch",
          "v2 evidence shape is rejected for a vector model");
    // Each tree contribution vector bisects cleanly by ownership.
    for (const auto& tree : prediction.trees) {
      if (tree.dimensions.empty()) continue;
      for (std::size_t dimension = 0; dimension < prediction.dimensions(); ++dimension) {
        const bool owned = std::find(tree.dimensions.begin(), tree.dimensions.end(),
                                     static_cast<std::uint32_t>(dimension)) != tree.dimensions.end();
        if (!owned) check(tree.contributions[dimension] == 0.0, "unowned dimension stays neutral");
      }
    }
  }
}

void test_multitarget_rejections() {
  // Missing a base value for one target must fail before compilation.
  const char* short_base = R"(TREECALIPER 3
REVISION bad
TARGETS a,b
BASE 0
DICTIONARY 1
FEATURE 1 x NUM -
TREE t g 0,1 1
NODE 0 NUM 1 0 LEFT 1 2 END
LEAF 1 1,2
LEAF 2 3,4
ENDTREE
)";
  rejects([&] { std::istringstream in(short_base); parse_model(in); }, "base vector length must match targets");

  // A leaf vector shorter than the declared targets must fail before compilation.
  const char* short_leaf = R"(TREECALIPER 3
REVISION bad
TARGETS a,b
BASE 0,0
DICTIONARY 1
FEATURE 1 x NUM -
TREE t g 0,1 1
NODE 0 NUM 1 0 LEFT 1 2 END
LEAF 1 1
LEAF 2 3,4
ENDTREE
)";
  rejects([&] { std::istringstream in(short_leaf); parse_model(in); }, "leaf vector length must match targets");

  // A tree may not reference an undeclared dimension.
  const char* wild_dimension = R"(TREECALIPER 3
REVISION bad
TARGETS a,b
BASE 0,0
DICTIONARY 1
FEATURE 1 x NUM -
TREE t g 0,5 1
NODE 0 NUM 1 0 LEFT 1 2 END
LEAF 1 1,0
LEAF 2 0,1
ENDTREE
)";
  rejects([&] { std::istringstream in(wild_dimension); parse_model(in); }, "tree dimension must be declared");

  // Duplicate dimension ownership is rejected too.
  const char* duplicate_dimension = R"(TREECALIPER 3
REVISION bad
TARGETS a,b
BASE 0,0
DICTIONARY 1
FEATURE 1 x NUM -
TREE t g 0,0 1
NODE 0 NUM 1 0 LEFT 1 2 END
LEAF 1 1,0
LEAF 2 0,1
ENDTREE
)";
  rejects([&] { std::istringstream in(duplicate_dimension); parse_model(in); }, "tree dimension must not repeat");

  // A tree with no declared dimensions is rejected.
  const char* unowned = R"(TREECALIPER 3
REVISION bad
TARGETS a,b
BASE 0,0
DICTIONARY 1
FEATURE 1 x NUM -
TREE t g - 1
NODE 0 NUM 1 0 LEFT 1 2 END
LEAF 1 1,0
LEAF 2 0,1
ENDTREE
)";
  rejects([&] { std::istringstream in(unowned); parse_model(in); }, "tree must own at least one dimension");

  // Scalar v2 models cannot carry named targets.
  const char* scalar_with_targets = R"(TREECALIPER 2
REVISION bad
TARGETS a,b
BASE 0
DICTIONARY 1
FEATURE 1 x NUM -
TREE t g 1
NODE 0 NUM 1 0 LEFT 1 2 END
LEAF 1 1
LEAF 2 2
ENDTREE
)";
  rejects([&] { std::istringstream in(scalar_with_targets); parse_model(in); }, "v2 model rejects named targets");

  // A scalar model keeps the legacy single-dimension behaviour.
  auto legacy = load_model(fixture("fixtures/models/mixed-v2.tcm"));
  auto prediction = Predictor(Compiler{}.compile(legacy)).predict(parse_row("temperature=-1 country=3 pressure=8", legacy.dictionary, "s"));
  check(prediction.scalar() && prediction.dimensions() == 1, "scalar model stays single-dimension");
  check(close(prediction.score(0), prediction.score()), "scalar model total matches its only dimension");
}
}

int main() {
  test_sparse_semantics(); test_evidence_and_reference(); test_legacy_and_remap(); test_rejections_and_identity();
  test_multitarget_vector(); test_multitarget_roundtrip(); test_multitarget_compile_rejections();
  test_multitarget_dimension_order_normalization();
  test_multitarget_evidence_matches_reference(); test_multitarget_rejections();
  if (failures) { std::cerr << failures << " test(s) failed\n"; return 1; }
  std::cout << "all TreeCaliper tests passed\n"; return 0;
}


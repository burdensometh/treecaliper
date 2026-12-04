#include "treecaliper/compiled.hpp"
#include "treecaliper/evidence.hpp"
#include "treecaliper/feature.hpp"
#include "treecaliper/inference.hpp"
#include "treecaliper/model.hpp"
#include "treecaliper/projection.hpp"
#include "treecaliper/reference.hpp"
#include <cmath>
#include <cstdint>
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

Ensemble synthetic_model(std::uint64_t generation, const char* revision, std::uint32_t offset) {
  Ensemble model;
  model.format_version = 2;
  model.revision = revision;
  model.base_score = 0.0;
  model.dictionary = FeatureDictionary(generation);
  model.dictionary.add({10 + offset, "temperature", FeatureKind::Numeric, {}});
  model.dictionary.add({20 + offset, "country", FeatureKind::Categorical, {}});
  model.dictionary.add({30 + offset, "pressure", FeatureKind::Numeric, {}});
  Tree tree; tree.name = "t"; tree.group = "g"; tree.weight = 1.0;
  Node n0; n0.source_id = 0; n0.feature_id = 10 + offset; n0.split = SplitKind::NumericLessEqual;
  n0.threshold = 0; n0.missing = MissingDirection::Left; n0.left = 1; n0.right = 2;
  Node l1; l1.source_id = 1; l1.leaf = true; l1.leaf_value = -1.0;
  Node l2; l2.source_id = 2; l2.leaf = true; l2.leaf_value = 2.0;
  tree.nodes = {n0, l1, l2};
  model.trees.push_back(std::move(tree));
  model.validate();
  return model;
}

void test_projection_covers_only_used_features() {
  auto model = load_model(fixture("fixtures/models/mixed-v2.tcm"));
  auto compiled = Compiler{}.compile(model);
  const auto& projection = compiled.projection;
  // The dictionary has three features and every one is split on, so the
  // projection has exactly three dense slots in sorted id order.
  check(projection.slot_count() == 3, "projection covers exactly the used features");
  check(projection.feature_id(0) == 10 && projection.feature_id(1) == 20 &&
            projection.feature_id(2) == 30,
        "projection slots follow sorted feature ids");
  check(projection.kind(0) == FeatureKind::Numeric &&
            projection.kind(1) == FeatureKind::Categorical &&
            projection.kind(2) == FeatureKind::Numeric,
        "projection retains numeric/categorical kind per slot");
  check(projection.slot_for(20) == 1, "slot_for resolves a used feature id");
  check(projection.slot_for(999) == kInvalidSlot, "slot_for rejects an unused feature id");
  check(projection.dictionary_generation() == 7, "projection keeps dictionary generation");
  // Every internal compiled node carries a valid dense slot; leaves do not.
  for (const auto& tree : compiled.trees)
    for (const auto& node : tree.nodes)
      check(node.leaf ? node.feature_slot == kInvalidSlot
                      : node.feature_slot != kInvalidSlot,
            "compiled split nodes carry a projection slot and leaves do not");
}

void test_projection_preserves_missing_zero_and_kind() {
  auto model = load_model(fixture("fixtures/models/mixed-v2.tcm"));
  auto compiled = Compiler{}.compile(model);
  const auto& projection = compiled.projection;

  auto missing = parse_row("country=1 pressure=0", model.dictionary, "missing");
  auto zero = parse_row("temperature=0 country=1 pressure=0", model.dictionary, "zero");
  auto pm = project_row(missing, model.dictionary, projection);
  auto pz = project_row(zero, model.dictionary, projection);

  const auto temp_slot = projection.slot_for(10);
  const auto pressure_slot = projection.slot_for(30);
  // Missing temperature stays absent; explicit-zero temperature is present with 0.
  check(!pm.has(temp_slot), "missing feature is absent in the projection");
  check(pz.has(temp_slot) && pz.numeric_value(temp_slot) == 0.0,
        "explicit zero stays present with value zero");
  // Explicit-zero pressure is present in both rows (never conflated with missing).
  check(pm.has(pressure_slot) && pm.numeric_value(pressure_slot) == 0.0 &&
            pz.has(pressure_slot),
        "explicit zero never becomes missing");
  // Kinds survive the conversion.
  check(pm.kind(projection.slot_for(20)) == FeatureKind::Categorical &&
            pm.kind(temp_slot) == FeatureKind::Numeric,
        "projected row keeps numeric and categorical kinds");
  check(pm.present_count() == 2 && pz.present_count() == 3,
        "projected present count reflects real entries only");
}

void test_projection_drops_unused_dictionary_features() {
  // A large dictionary where only one feature is ever split on.
  Ensemble model;
  model.format_version = 2;
  model.revision = "wide-dict";
  model.base_score = 0.0;
  model.dictionary = FeatureDictionary(99);
  model.dictionary.add({7, "used", FeatureKind::Numeric, {}});
  for (std::uint32_t id = 100; id < 1100; ++id)
    model.dictionary.add({id, std::string("filler_") + std::to_string(id),
                          FeatureKind::Numeric, {}});
  Tree tree; tree.name = "t"; tree.group = "g"; tree.weight = 1.0;
  Node n0; n0.source_id = 0; n0.feature_id = 7; n0.split = SplitKind::NumericLessEqual;
  n0.threshold = 1; n0.missing = MissingDirection::Right; n0.left = 1; n0.right = 2;
  Node l1; l1.source_id = 1; l1.leaf = true; l1.leaf_value = 5.0;
  Node l2; l2.source_id = 2; l2.leaf = true; l2.leaf_value = -5.0;
  tree.nodes = {n0, l1, l2};
  model.trees.push_back(std::move(tree));
  model.validate();

  auto compiled = Compiler{}.compile(model);
  check(compiled.projection.slot_count() == 1, "million-style dictionary projects to one slot");

  SparseRow row("wide");
  row.set_numeric(7, 0.5);
  for (std::uint32_t id = 100; id < 1100; ++id) row.set_numeric(id, static_cast<double>(id));
  auto projected = project_row(row, model.dictionary, compiled.projection);
  check(projected.slot_count() == 1 && projected.present_count() == 1,
        "unused dictionary entries are dropped by the projection");
  check(projected.numeric_value(0) == 0.5, "the single used value is retained");

  Predictor predictor(compiled);
  // Dropped fillers must not change the score versus the sparse row.
  check(close(predictor.predict_projected(projected).score, predictor.predict(row).score),
        "dropping unused features leaves the score unchanged");
}

void test_projection_equivalence_and_single_conversion() {
  auto model = load_model(fixture("fixtures/models/mixed-v2.tcm"));
  Predictor predictor(Compiler{}.compile(model));
  ReferenceEvaluator reference(model);
  const auto& projection = predictor.model().projection;

  const char* rows[] = {
      "country=1 pressure=0",
      "temperature=0 country=99",
      "temperature=2 pressure=8",
      "temperature=-1 country=3 pressure=8",
      "",
  };
  for (const auto* text : rows) {
    auto sparse = parse_row(text, model.dictionary, "row");
    // Convert once, then reuse the same projection for score and evidence.
    auto projected = project_row(sparse, model.dictionary, projection);
    const auto fast = predictor.predict_projected(projected);
    const auto slow = predictor.predict(sparse);
    const auto ref = reference.evaluate(sparse);
    check(compare_predictions(fast, ref).equal, "projected score matches independent reference");
    check(compare_predictions(fast, slow).equal, "projected and sparse scores match");

    // Path evidence must be item-for-item identical, including global ids.
    const auto fast_evidence = make_evidence(fast);
    const auto slow_evidence = make_evidence(slow);
    check(canonical_evidence(fast_evidence, true) == canonical_evidence(slow_evidence, true),
          "projected path evidence is byte-identical to sparse evidence");
    check(verify_evidence(predictor, sparse, fast_evidence).valid,
          "projected evidence verifies against independent replay");
  }
}

void test_projection_layout_isolation_and_generation() {
  auto model_a = synthetic_model(7, "model-a", 0);
  auto model_b = synthetic_model(8, "model-b", 100);  // different generation and feature ids
  Predictor predictor_a(Compiler{}.compile(model_a));
  Predictor predictor_b(Compiler{}.compile(model_b));

  check(predictor_a.model().projection.layout_token() !=
            predictor_b.model().projection.layout_token(),
        "different feature layouts produce different layout tokens");

  SparseRow row("shared");
  row.set_numeric(10, 3.0);
  row.set_category(20, 1);
  row.set_numeric(30, 8.0);

  auto projected_a = project_row(row, model_a.dictionary, predictor_a.model().projection);
  check(matches_layout(projected_a, predictor_a.model().projection),
        "a fresh projection matches its own layout");
  // The row projected for model A must not be replayable against model B slots.
  rejects([&] { predictor_b.predict_projected(projected_a); },
          "cross-model projected row is rejected by layout token");
  rejects([&] { require_layout(projected_a, predictor_b.model().projection); },
          "require_layout detects a foreign projection");

  // A generation mismatch is rejected at projection build time.
  FeatureDictionary other_generation(123);
  other_generation.add({10, "temperature", FeatureKind::Numeric, {}});
  std::vector<std::uint32_t> used = {10};
  rejects([&] { FeatureProjection::build(other_generation, 7, used); },
          "projection build rejects a dictionary generation mismatch");
  rejects([&] { project_row(row, other_generation, predictor_a.model().projection); },
          "project_row rejects a generation mismatch");

  // Identical content (same generation, ids, kinds) yields a shared token, so
  // the projection is safely reusable across models with the same layout.
  auto model_a2 = synthetic_model(7, "model-a-copy", 0);
  check(predictor_a.model().projection.layout_token() ==
            Compiler{}.compile(model_a2).projection.layout_token(),
        "identical layouts share a content-addressed layout token");
}
}

int main() {
  test_sparse_semantics(); test_evidence_and_reference(); test_legacy_and_remap(); test_rejections_and_identity();
  test_projection_covers_only_used_features();
  test_projection_preserves_missing_zero_and_kind();
  test_projection_drops_unused_dictionary_features();
  test_projection_equivalence_and_single_conversion();
  test_projection_layout_isolation_and_generation();
  if (failures) { std::cerr << failures << " test(s) failed\n"; return 1; }
  std::cout << "all TreeCaliper tests passed\n"; return 0;
}


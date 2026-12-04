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
  check(close(predictor.predict(missing).score, 2.25), "missing follows numeric default-left");
  check(close(predictor.predict(zero).score, 2.25), "zero compares at threshold rather than becoming missing");
  auto positive = parse_row("temperature=2 country=99 pressure=8", model.dictionary, "positive");
  check(close(predictor.predict(positive).score, 0.25), "mixed numeric/category/default routes score correctly");
}

void test_category_labels() {
  auto model = load_model(fixture("fixtures/models/mixed-v2.tcm"));
  Predictor predictor(Compiler{}.compile(model));
  // A declared label and its legacy integer code are the same category.
  auto label_us = parse_row("country=us", model.dictionary, "label-us");
  auto code_us = parse_row("country=1", model.dictionary, "code-us");
  check(label_us.find(20) && !label_us.find(20)->unknown_category, "declared label resolves to a known code");
  check(label_us.find(20)->category == 1, "label us maps to code 1");
  check(close(predictor.predict(label_us).score, predictor.predict(code_us).score), "label and code route identically");
  check(close(predictor.predict(parse_row("country=de", model.dictionary, "de")).score, 0.25), "second declared label matches the split");
  // Undeclared labels are present, not missing, and follow the unknown
  // direction (LEFT here) rather than the missing direction (RIGHT).
  auto unknown = parse_row("country=france", model.dictionary, "unknown");
  check(unknown.present(20), "undeclared label stays present");
  check(unknown.find(20)->unknown_category, "undeclared label is marked unknown, not missing");
  check(close(predictor.predict(unknown).score, 0.25), "unknown label follows the node's unknown direction");
  auto absent = parse_row("pressure=0", model.dictionary, "absent");
  check(!absent.present(20), "absent category is missing");
  check(close(predictor.predict(absent).score, -0.75), "missing category follows the missing direction");
  // Raw integer codes that never had a label still behave exactly as before.
  check(close(predictor.predict(parse_row("country=99", model.dictionary, "code-99")).score, -2.75), "legacy integer code still routes as not-in-set");
}

void test_label_round_trip_and_evidence() {
  auto model = load_model(fixture("fixtures/models/mixed-v2.tcm"));
  // Saving and reloading preserves both label identity and unknown routing.
  std::ostringstream text; write_model(model, text);
  std::istringstream input(text.str());
  auto reloaded = parse_model(input);
  check(reloaded.dictionary.by_name("country").labels.at(1) == "us", "label dictionary survives a write/reload");
  check(canonical_model_text(model) == canonical_model_text(reloaded), "model text is stable across a reload");
  auto original = Predictor(Compiler{}.compile(model));
  auto predictor = Predictor(Compiler{}.compile(reloaded));
  auto unknown = parse_row("country=france", reloaded.dictionary, "unknown");
  check(close(predictor.predict(unknown).score, 0.25), "unknown routing survives a write/reload");
  auto evidence = make_evidence(predictor.predict(unknown));
  check(verify_evidence(predictor, unknown, evidence).valid, "evidence with label identity verifies after reload");
  // Label identity and unknown flags live in the evidence payload, so the
  // digest is stable across the round trip and distinguishes the route.
  auto before = make_evidence(original.predict(parse_row("country=france", model.dictionary, "unknown")));
  check(before.digest == evidence.digest, "path evidence identity is stable across a reload");
  check(before.model_fingerprint == evidence.model_fingerprint, "reload keeps the semantic fingerprint");
  // A raw code and a declared label reach the same leaf, but their identity
  // differs; a swapped authored path is rejected even if the score agrees.
  auto labelled = predictor.predict(parse_row("country=us", reloaded.dictionary, "us"));
  auto coded = predictor.predict(parse_row("country=1", reloaded.dictionary, "one"));
  check(labelled.score == coded.score, "label and code share the score");
  check(canonical_evidence(make_evidence(labelled)) != canonical_evidence(make_evidence(coded)),
        "label and code carry different evidence identity");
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

int main() {
  test_sparse_semantics(); test_evidence_and_reference(); test_legacy_and_remap(); test_rejections_and_identity();
  test_category_labels(); test_label_round_trip_and_evidence();
  if (failures) { std::cerr << failures << " test(s) failed\n"; return 1; }
  std::cout << "all TreeCaliper tests passed\n"; return 0;
}


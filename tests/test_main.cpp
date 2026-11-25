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
  if (failures) { std::cerr << failures << " test(s) failed\n"; return 1; }
  std::cout << "all TreeCaliper tests passed\n"; return 0;
}


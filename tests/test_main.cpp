#include "treecaliper/compiled.hpp"
#include "treecaliper/evidence.hpp"
#include "treecaliper/feature.hpp"
#include "treecaliper/inference.hpp"
#include "treecaliper/model.hpp"
#include "treecaliper/reference.hpp"
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <utility>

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

std::string test_hash(std::string_view text) {
  std::uint64_t hash = 1469598103934665603ULL;
  for (const unsigned char byte : text) { hash ^= byte; hash *= 1099511628211ULL; }
  std::ostringstream out; out << std::hex << std::setfill('0') << std::setw(16) << hash; return out.str();
}
void reseal(PredicateEvidence& evidence) { evidence.digest = "fnv1a64:" + test_hash(canonical_predicate_evidence(evidence)); }
bool has_token(const std::string& text, const std::string& token) {
  std::istringstream input(text);
  for (std::string word; input >> word;) if (word == token) return true;
  return false;
}

void test_predicate_disclosure() {
  auto model = load_model(fixture("fixtures/models/mixed-v2.tcm"));
  Predictor predictor(Compiler{}.compile(model));

  // Redaction: distinctive raw values must not appear, structure must remain.
  auto row = parse_row("temperature=3.5 country=7 pressure=9", model.dictionary, "audit-row");
  auto prediction = predictor.predict(row);
  auto disclosed = make_predicate_evidence(prediction);
  const auto minimal_text = canonical_predicate_evidence(disclosed, true);
  const auto full_text = canonical_evidence(make_evidence(prediction), true);
  check(minimal_text.rfind("PREDICATE-EVIDENCE 2\n", 0) == 0, "predicate evidence carries its own header");
  check(full_text.rfind("EVIDENCE 2\n", 0) == 0, "full evidence keeps the version 2 header");
  check(!has_token(minimal_text, "3.5") && !has_token(minimal_text, "7"), "predicate evidence hides raw values and category codes");
  check(has_token(full_text, "3.5") && has_token(full_text, "7"), "full evidence keeps raw values readable");
  bool saw_step = false;
  { std::istringstream lines(minimal_text);
    for (std::string line; std::getline(lines, line);) {
      if (line.rfind("PSTEP ", 0) != 0) continue;
      saw_step = true;
      std::istringstream fields(line); std::size_t count = 0;
      for (std::string field; fields >> field;) ++count;
      check(count == 7, "predicate step carries only node, feature, split, presence, outcome, direction");
    } }
  check(saw_step, "predicate evidence contains path steps");

  // Two assurance levels.
  const auto replayed = verify_predicate_evidence(predictor, row, disclosed);
  check(replayed.valid && replayed.level == AssuranceLevel::FullReplay, "row holder fully replays predicate evidence");
  const auto structural = verify_predicate_evidence_structure(predictor, disclosed);
  check(structural.valid && structural.level == AssuranceLevel::StructureOnly, "row-less auditor verifies structure at structure-only level");
  check(to_string(AssuranceLevel::FullReplay) == "full-replay" && to_string(AssuranceLevel::StructureOnly) == "structure-only", "assurance levels are explicit");

  // Tampering is caught by the digest in both modes.
  auto tampered = disclosed; tampered.trees[0].path[0].outcome = !tampered.trees[0].path[0].outcome;
  check(verify_predicate_evidence(predictor, row, tampered).code == "digest-mismatch", "replay rejects tampered predicate evidence");
  check(verify_predicate_evidence_structure(predictor, tampered).code == "digest-mismatch", "structural check rejects tampered predicate evidence");

  // Forged but correctly sealed evidence is caught by structural rules.
  auto routed = disclosed; routed.trees[0].path[0].went_left = !routed.trees[0].path[0].went_left; reseal(routed);
  check(verify_predicate_evidence_structure(predictor, routed).code == "predicate-inconsistent", "present feature must route by its predicate outcome");
  auto scored = disclosed; scored.score += 1; reseal(scored);
  check(verify_predicate_evidence_structure(predictor, scored).code == "score-mismatch", "score summary is checked without the row");
  auto leaf = disclosed; leaf.trees[0].leaf_id += 1; reseal(leaf);
  check(verify_predicate_evidence_structure(predictor, leaf).code == "leaf-mismatch", "declared leaf is bound to the model");
  auto boosted = disclosed; boosted.trees[0].contribution += 0.5; reseal(boosted);
  check(verify_predicate_evidence_structure(predictor, boosted).code == "contribution-mismatch", "contribution equals leaf value times weight");
  auto reordered = disclosed; std::swap(reordered.trees[0], reordered.trees[1]); reseal(reordered);
  check(verify_predicate_evidence_structure(predictor, reordered).code == "tree-mismatch", "tree order is bound");
  Predictor legacy(Compiler{}.compile(load_model(fixture("fixtures/models/legacy-v1.tcm"))));
  check(verify_predicate_evidence_structure(legacy, disclosed).code == "model-mismatch", "predicate evidence is bound to its model");

  // Missing and explicit zero never merge.
  auto missing_row = parse_row("country=1 pressure=0", model.dictionary, "mz");
  auto zero_row = parse_row("temperature=0 country=1 pressure=0", model.dictionary, "mz");
  auto missing_evidence = make_predicate_evidence(predictor.predict(missing_row));
  auto zero_evidence = make_predicate_evidence(predictor.predict(zero_row));
  check(!missing_evidence.trees[0].path[0].present && !missing_evidence.trees[0].path[0].outcome, "missing feature carries no predicate outcome");
  check(zero_evidence.trees[0].path[0].present && zero_evidence.trees[0].path[0].outcome, "explicit zero stays present and evaluates its predicate");
  check(missing_evidence.digest != zero_evidence.digest, "missing and explicit zero produce different evidence");
  check(verify_predicate_evidence(predictor, missing_row, missing_evidence).valid, "missing-row evidence replays");
  check(verify_predicate_evidence_structure(predictor, zero_evidence).valid, "zero-row evidence verifies structurally");
  check(verify_predicate_evidence(predictor, zero_row, missing_evidence).code == "path-mismatch", "explicit zero cannot stand in for a missing feature");
  check(verify_predicate_evidence(predictor, missing_row, zero_evidence).code == "path-mismatch", "missing feature cannot stand in for an explicit zero");

  // Absent-step routing rules are structurally enforced.
  auto drifted = missing_evidence; drifted.trees[0].path[0].went_left = false; reseal(drifted);
  check(verify_predicate_evidence_structure(predictor, drifted).code == "missing-direction-mismatch", "absent feature must follow the node missing direction");
  auto claimed = missing_evidence; claimed.trees[0].path[0].outcome = true; reseal(claimed);
  check(verify_predicate_evidence_structure(predictor, claimed).code == "predicate-inconsistent", "absent feature cannot claim a predicate outcome");

  // Node order is bound across multi-step paths.
  const char* deep_text = R"(TREECALIPER 2
REVISION deep
BASE 0
DICTIONARY 1
FEATURE 1 x NUM -
FEATURE 2 y NUM -
TREE t g 1
NODE 0 NUM 1 0 LEFT 1 4 END
NODE 1 NUM 2 10 LEFT 2 3 END
LEAF 2 1
LEAF 3 2
LEAF 4 3
ENDTREE
)";
  std::istringstream deep_input(deep_text);
  auto deep = parse_model(deep_input);
  Predictor deep_predictor(Compiler{}.compile(deep));
  auto deep_row = parse_row("x=-1 y=5", deep.dictionary, "deep-row");
  auto deep_evidence = make_predicate_evidence(deep_predictor.predict(deep_row));
  check(deep_evidence.trees[0].path.size() == 2, "deep path has two steps");
  check(verify_predicate_evidence_structure(deep_predictor, deep_evidence).valid, "deep predicate evidence verifies structurally");
  std::swap(deep_evidence.trees[0].path[0], deep_evidence.trees[0].path[1]); reseal(deep_evidence);
  check(verify_predicate_evidence_structure(deep_predictor, deep_evidence).code == "node-order-mismatch", "node order is bound");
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
  test_sparse_semantics(); test_evidence_and_reference(); test_predicate_disclosure(); test_legacy_and_remap(); test_rejections_and_identity();
  if (failures) { std::cerr << failures << " test(s) failed\n"; return 1; }
  std::cout << "all TreeCaliper tests passed\n"; return 0;
}


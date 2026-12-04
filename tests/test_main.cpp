#include "treecaliper/compiled.hpp"
#include "treecaliper/evidence.hpp"
#include "treecaliper/feature.hpp"
#include "treecaliper/inference.hpp"
#include "treecaliper/model.hpp"
#include "treecaliper/reference.hpp"
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>

using namespace treecaliper;
namespace {
int failures = 0;
void check(bool condition, const char* message) { if (!condition) { ++failures; std::cerr << "FAIL: " << message << '\n'; } }
template <class Function> void rejects(Function function, const char* message) { try { function(); check(false, message); } catch (const std::exception&) {} }
std::filesystem::path fixture(const char* relative) { return std::filesystem::path(TREECALIPER_SOURCE_DIR) / relative; }
bool close(double a, double b) { return std::abs(a-b) < 1e-12; }

std::uint64_t bits_of(double value) {
  std::uint64_t bits{};
  std::memcpy(&bits, &value, sizeof(bits));
  return bits;
}
double from_bits(std::uint64_t bits) {
  double value{};
  std::memcpy(&value, &bits, sizeof(value));
  return value;
}

Ensemble single_threshold_model(double threshold, std::uint32_t version) {
  Ensemble model;
  model.format_version = version;
  model.revision = "threshold-probe";
  model.base_score = 0.0;
  model.dictionary = FeatureDictionary(1);
  model.dictionary.add({1, "x", FeatureKind::Numeric, {}});
  Tree tree{"probe", "primary", 1.0, {}};
  Node split;
  split.source_id = 0;
  split.feature_id = 1;
  split.threshold = threshold;
  split.missing = MissingDirection::Left;
  split.left = 1;
  split.right = 2;
  Node left;
  left.source_id = 1;
  left.leaf = true;
  left.leaf_value = -1.0;
  Node right;
  right.source_id = 2;
  right.leaf = true;
  right.leaf_value = 2.0;
  tree.nodes = {split, left, right};
  model.trees.push_back(std::move(tree));
  return model;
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

void test_exact_threshold_roundtrip() {
  // Adjacent binary64 values must keep distinct bit patterns through write/reopen.
  const double lower = 0.1;
  const double upper = std::nextafter(lower, 1.0);
  check(bits_of(lower) != bits_of(upper), "fixture thresholds really are adjacent doubles");
  const double specials[] = {lower, upper, 0.0, -0.0, 5e-324, -5e-324,
                             std::numeric_limits<double>::max(),
                             std::numeric_limits<double>::min(),
                             9007199254740993.0};
  for (const std::uint32_t version : {2u, 3u}) {
    for (const double threshold : specials) {
      std::ostringstream text;
      write_model(single_threshold_model(threshold, version), text);
      std::istringstream input(text.str());
      const auto reopened = parse_model(input);
      check(bits_of(reopened.trees[0].nodes[0].threshold) == bits_of(threshold),
            "threshold bit pattern survives write/reopen");
      std::ostringstream rewritten;
      write_model(reopened, rewritten);
      check(rewritten.str() == text.str(), "repeated serialization produces identical text");
    }
  }
  // v3 renders thresholds as hexadecimal floats; v2 stays decimal.
  std::ostringstream v3_text;
  write_model(single_threshold_model(lower, 3), v3_text);
  check(v3_text.str().find("0x1.999999999999ap-4") != std::string::npos,
        "format 3 uses exact hexadecimal float thresholds");
  std::ostringstream v2_text;
  write_model(single_threshold_model(lower, 2), v2_text);
  check(v2_text.str().find("0.10000000000000001") != std::string::npos,
        "format 2 uses round-trip exact decimal thresholds");
}

void test_fingerprint_precision_and_stability() {
  const double lower = 0.1;
  const double upper = std::nextafter(lower, 1.0);
  for (const std::uint32_t version : {2u, 3u}) {
    const auto model_lower = single_threshold_model(lower, version);
    const auto model_upper = single_threshold_model(upper, version);
    const auto fp_lower = Compiler::semantic_fingerprint(model_lower);
    const auto fp_upper = Compiler::semantic_fingerprint(model_upper);
    check(fp_lower != fp_upper, "one-ULP threshold change changes the fingerprint");
    check(fp_lower == Compiler::semantic_fingerprint(model_lower),
          "fingerprint is stable across repeated calls");
    std::ostringstream text;
    write_model(model_lower, text);
    std::istringstream input(text.str());
    const auto reopened = parse_model(input);
    check(Compiler::semantic_fingerprint(reopened) == fp_lower,
          "fingerprint survives a save/reopen cycle");
  }
  // A model saved twice to disk yields byte-identical packages and fingerprints.
  const auto model = load_model(fixture("fixtures/models/exact-v3.tcm"));
  const auto path_a = std::filesystem::temp_directory_path() / "treecaliper-a.tcm";
  const auto path_b = std::filesystem::temp_directory_path() / "treecaliper-b.tcm";
  save_model(model, path_a);
  save_model(model, path_b);
  std::ifstream fa(path_a);
  std::ifstream fb(path_b);
  std::ostringstream sa;
  std::ostringstream sb;
  sa << fa.rdbuf();
  sb << fb.rdbuf();
  check(sa.str() == sb.str(), "repeated saves of the same model are byte identical");
  check(Compiler::semantic_fingerprint(load_model(path_a)) ==
            Compiler::semantic_fingerprint(load_model(path_b)),
        "reloaded copies share one fingerprint");
  std::filesystem::remove(path_a);
  std::filesystem::remove(path_b);
}

void test_boundary_sample_routing() {
  const double lower = 0.1;
  const double upper = std::nextafter(lower, 1.0);
  for (const std::uint32_t version : {2u, 3u}) {
    Predictor predictor_lower(Compiler{}.compile(single_threshold_model(lower, version)));
    Predictor predictor_upper(Compiler{}.compile(single_threshold_model(upper, version)));
    SparseRow critical("critical");
    critical.set_numeric(1, upper);  // bit-identical to the higher threshold
    const auto via_lower = predictor_lower.predict(critical);
    const auto via_upper = predictor_upper.predict(critical);
    check(via_lower.trees[0].leaf_id == 2, "critical sample exceeds the lower threshold");
    check(via_upper.trees[0].leaf_id == 1, "critical sample compares <= the adjacent threshold");
    // The compiled identities (the cache key) and evidence stay bound to each model.
    check(predictor_lower.model().fingerprint != predictor_upper.model().fingerprint,
          "compiled cache identities follow the precise thresholds");
    const auto evidence = make_evidence(predictor_upper.predict(critical));
    check(evidence.model_fingerprint == predictor_upper.model().fingerprint,
          "path evidence carries the repaired model identity");
    check(verify_evidence(predictor_upper, critical, evidence).valid,
          "evidence verifies against its own compiled model");
    check(!verify_evidence(predictor_lower, critical, evidence).valid,
          "evidence from one threshold identity is rejected by the adjacent one");
  }
}

void test_legacy_files_keep_textual_semantics() {
  // Legacy fixtures still load and execute exactly as their text states.
  const auto legacy = load_model(fixture("fixtures/models/legacy-v1.tcm"));
  check(legacy.format_version == 1, "legacy v1 model still parses");
  check(legacy.trees[0].nodes[0].missing == MissingDirection::Left,
        "v1 omitted missing direction remains left");
  Predictor legacy_predictor(Compiler{}.compile(legacy));
  check(close(legacy_predictor.predict(parse_row("", legacy.dictionary, "m")).score, -1),
        "legacy v1 inference unchanged");
  const auto v2 = load_model(fixture("fixtures/models/mixed-v2.tcm"));
  check(v2.format_version == 2, "v2 model still parses at version 2");
  check(bits_of(v2.trees[0].nodes[0].threshold) == bits_of(0.0),
        "legacy v2 threshold executes by its actual decimal text");
  check(v2.trees[2].nodes[0].missing == MissingDirection::Right,
        "legacy v2 explicit missing direction is retained");
  // A decimal threshold written in an old file is read by its parsed decimal
  // semantics, even when embedded in a version 3 package.
  std::istringstream mixed(
      "TREECALIPER 3\nREVISION mixed\nBASE 0x0p+0\nDICTIONARY 1\n"
      "FEATURE 1 x NUM -\nTREE t g 0x1p+0\n"
      "NODE 0 NUM 1 0.30000000000000004 LEFT 1 2 END\n"
      "LEAF 1 -1\nLEAF 2 2\nENDTREE\n");
  const auto parsed = parse_model(mixed);
  check(bits_of(parsed.trees[0].nodes[0].threshold) ==
            bits_of(std::nextafter(0.3, 1.0)),
        "decimal text inside v3 executes by its actual parsed value");
  std::ostringstream normalized;
  write_model(parsed, normalized);
  check(normalized.str().find("0x1.3333333333334p-2") != std::string::npos,
        "v3 rewrites decimal input as canonical hexadecimal float");
  rejects([&] {
    std::istringstream bad(
        "TREECALIPER 9\nREVISION x\nBASE 0\nDICTIONARY 1\nFEATURE 1 x NUM -\n"
        "TREE t g 1\nNODE 0 NUM 1 0 LEFT 1 2 END\nLEAF 1 -1\nLEAF 2 2\nENDTREE\n");
    parse_model(bad);
  }, "unknown model versions are rejected");
  const auto v3 = load_model(fixture("fixtures/models/exact-v3.tcm"));
  check(v3.format_version == 3, "new exact fixture loads as version 3");
  Predictor v3_predictor(Compiler{}.compile(v3));
  ReferenceEvaluator reference(v3);
  auto row = parse_row("temperature=0 country=1 pressure=8", v3.dictionary, "ref-row");
  check(compare_predictions(v3_predictor.predict(row), reference.evaluate(row)).equal,
        "compiled and reference evaluators agree on v3 models");
}
}

int main() {
  test_sparse_semantics(); test_evidence_and_reference(); test_legacy_and_remap(); test_rejections_and_identity();
  test_exact_threshold_roundtrip(); test_fingerprint_precision_and_stability();
  test_boundary_sample_routing(); test_legacy_files_keep_textual_semantics();
  if (failures) { std::cerr << failures << " test(s) failed\n"; return 1; }
  std::cout << "all TreeCaliper tests passed\n"; return 0;
}


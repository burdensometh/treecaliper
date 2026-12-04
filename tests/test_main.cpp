#include "treecaliper/bounds.hpp"
#include "treecaliper/compiled.hpp"
#include "treecaliper/evidence.hpp"
#include "treecaliper/feature.hpp"
#include "treecaliper/inference.hpp"
#include "treecaliper/model.hpp"
#include "treecaliper/reference.hpp"
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <iostream>
#include <random>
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

// The compile-time per-tree bounds must contain every contribution the tree
// can actually produce, on both sides, after outward rounding.
void test_compiled_bounds_are_conservative() {
  auto model = load_model(fixture("fixtures/models/mixed-v2.tcm"));
  const auto compiled = Compiler{}.compile(model);
  Predictor predictor(compiled);
  check(compiled.full_suffix_bounds.size() == compiled.trees.size() + 1, "full suffix table has n+1 entries");
  check(compiled.full_suffix_bounds.back().min_contribution == 0.0 &&
        compiled.full_suffix_bounds.back().max_contribution == 0.0, "empty suffix is the zero interval");
  for (const auto& tree : compiled.trees) {
    check(tree.min_contribution <= tree.max_contribution, "per-tree bounds are ordered");
    for (const auto& node : tree.nodes) {
      if (!node.leaf) continue;
      const double product = node.leaf_value * tree.weight;
      check(tree.min_contribution <= product && product <= tree.max_contribution,
            "leaf product lies inside the compiled per-tree bounds");
    }
  }
  // Empirical containment over random rows: the suffix interval at the first
  // tree must bracket the exact (long double) contribution total.
  std::mt19937 rng(4242);
  std::uniform_real_distribution<double> number(-10, 10);
  std::uniform_int_distribution<int> category(0, 5);
  const auto& suffix = compiled.full_suffix_bounds.front();
  for (int trial = 0; trial < 2000; ++trial) {
    SparseRow row(std::to_string(trial));
    if (trial % 4) row.set_numeric(10, number(rng));
    if (trial % 3) row.set_category(20, category(rng));
    if (trial % 5) row.set_numeric(30, number(rng));
    const auto prediction = predictor.predict(row, PredictOptions{false, std::nullopt});
    // Suffix bounds cover the tree contributions only; the base score is
    // added separately at runtime, so compare against the same quantity.
    long double exact = 0.0L;
    for (const auto& tree : prediction.trees) exact += static_cast<long double>(tree.contribution);
    const double total = static_cast<double>(exact);
    const double slack = 1e-15 * std::max({1.0, std::abs(suffix.min_contribution),
                                           std::abs(suffix.max_contribution)});
    check(suffix.min_contribution - slack <= total && total <= suffix.max_contribution + slack,
          "achievable score lies inside the compile-time worst-case interval");
  }
}

// Negative weights invert which leaf is minimal: bounds must be taken over
// weight * leaf_value, never over leaf_value alone.
void test_negative_weight_bounds() {
  const char* text = R"(TREECALIPER 2
REVISION neg
BASE 0
DICTIONARY 1
FEATURE 1 x NUM -
TREE flip g -2
NODE 0 NUM 1 0 LEFT 1 2 END
LEAF 1 1
LEAF 2 4
ENDTREE
)";
  std::istringstream input(text);
  auto model = parse_model(input);
  const auto compiled = Compiler{}.compile(model);
  const auto& tree = compiled.trees.front();
  // Products are -2 and -8: minimum is -8 (the largest leaf), maximum is -2.
  check(close(tree.min_contribution, -8.0) && close(tree.max_contribution, -2.0),
        "negative weight swaps the leaf extrema");
  Predictor predictor(compiled);
  auto low_row = parse_row("x=-5", model.dictionary, "left");
  auto high_row = parse_row("x=9", model.dictionary, "right");
  check(close(predictor.predict(low_row).score, -2.0), "negative-weight left leaf scored");
  check(close(predictor.predict(high_row).score, -8.0), "negative-weight right leaf scored");
  // Threshold 0: every achievable score is negative, so one tree suffices to
  // decide negative, and the proof interval reflects the inverted bounds.
  const auto decision = predictor.classify(high_row, EarlyStopOptions{0.0, std::nullopt, false});
  check(decision.label == BinaryLabel::Negative && decision.proof.stopped_early,
        "negative-weight bounds still allow a sound early negative decision");
  check(decision.proof.worst_upper < 0.0, "worst-case upper bound is negative under a negative weight");
}

// Exhaustive randomized cross-check: the early-stop label must always equal
// the label of a full compiled run and of the structurally independent
// reference evaluator; evaluated prefixes must match the full prefixes.
void test_early_stop_matches_full_execution() {
  auto model = load_model(fixture("fixtures/models/mixed-v2.tcm"));
  const auto compiled = Compiler{}.compile(model);
  Predictor predictor(compiled);
  ReferenceEvaluator reference(model);
  std::mt19937 rng(9917);
  std::uniform_real_distribution<double> number(-10, 10);
  std::uniform_int_distribution<int> category(0, 5);
  std::uniform_real_distribution<double> threshold(-4, 4);
  int early_stops = 0;
  for (int trial = 0; trial < 5000; ++trial) {
    SparseRow row(std::to_string(trial));
    if (trial % 4) row.set_numeric(10, number(rng));
    if (trial % 3) row.set_category(20, category(rng));
    if (trial % 5) row.set_numeric(30, number(rng));
    const double cut = threshold(rng);
    const auto decision = predictor.classify(row, EarlyStopOptions{cut, std::nullopt, false});
    const auto full = predictor.predict(row, PredictOptions{false, std::nullopt});
    const auto ref = reference.evaluate(row, PredictOptions{false, std::nullopt});
    const auto full_label = full.score > cut ? BinaryLabel::Positive : BinaryLabel::Negative;
    const auto ref_label = ref.score > cut ? BinaryLabel::Positive : BinaryLabel::Negative;
    check(decision.label == full_label, "early-stop label equals full compiled label");
    check(decision.label == ref_label, "early-stop label equals independent reference label");
    check(compare_predictions(full, ref).equal, "full and reference scores still agree");
    check(decision.trees.size() == decision.proof.evaluated_count, "proof count matches evaluated trees");
    for (std::size_t i = 0; i < decision.trees.size(); ++i)
      check(decision.trees[i].tree == full.trees[i].tree &&
            close(decision.trees[i].contribution, full.trees[i].contribution),
            "evaluated prefix contributions are identical to the full run");
    if (decision.proof.stopped_early) {
      ++early_stops;
      check(decision.proof.worst_lower > cut || decision.proof.worst_upper < cut,
            "an early stop always has a strictly one-sided interval");
    }
  }
  check(early_stops > 0, "randomized workload actually exercises early stops");
}

// A worst-case bound equal to the threshold must never stop: equality is on
// the boundary, and the positive label requires the score strictly above.
void test_equality_boundary_continues() {
  // Wide leaf ranges keep outward rounding negligible relative to the gaps,
  // so the three stopping depths (no tree, one tree, both trees) are exact.
  const char* text = R"(TREECALIPER 2
REVISION boundary
BASE 0
DICTIONARY 1
FEATURE 1 x NUM -
TREE a g 1
NODE 0 NUM 1 0 LEFT 1 2 END
LEAF 1 -10
LEAF 2 40
ENDTREE
TREE b g 1
NODE 0 NUM 1 0 LEFT 1 2 END
LEAF 1 20
LEAF 2 30
ENDTREE
)";
  std::istringstream input(text);
  auto model = parse_model(input);
  Predictor predictor(Compiler{}.compile(model));
  auto row = parse_row("x=?", model.dictionary, "absent");  // missing -> left
  // Per-tree ranges: a in [-10, 40], b in [20, 30]; initial worst [10, 70].
  // Tree a contributes -10 on this row; after it, the remaining suffix [20,30]
  // yields a worst interval of [10, 20].
  // Threshold 10 equals the post-prefix worst lower bound: no early stop,
  // both trees run; final score 10 == threshold maps to the negative label.
  const auto lower_boundary = predictor.classify(row, EarlyStopOptions{10.0, std::nullopt, false});
  check(!lower_boundary.proof.stopped_early, "worst-case lower bound equal to the threshold continues");
  check(lower_boundary.proof.evaluated_count == 2 && lower_boundary.label == BinaryLabel::Negative,
        "equality on the boundary runs every tree and stays negative");
  // Threshold 20 equals the post-prefix worst upper bound: also no stop.
  const auto upper_boundary = predictor.classify(row, EarlyStopOptions{20.0, std::nullopt, false});
  check(!upper_boundary.proof.stopped_early && upper_boundary.proof.evaluated_count == 2,
        "worst-case upper bound equal to the threshold also continues");
  // Cut 25 is inside the initial interval [10, 70], so tree a must run, but
  // strictly above the post-prefix worst upper bound (20), so the negative
  // label is then proven after exactly one evaluated tree.
  const auto one_tree = predictor.classify(row, EarlyStopOptions{25.0, std::nullopt, false});
  check(one_tree.proof.stopped_early && one_tree.label == BinaryLabel::Negative &&
        one_tree.proof.evaluated_count == 1 && close(one_tree.score, -10.0),
        "a cut straddled initially but one-sided after tree a stops after one tree");
  // A threshold below the initial worst lower bound (10) decides positive at once.
  const auto none_positive = predictor.classify(row, EarlyStopOptions{0.0, std::nullopt, false});
  check(none_positive.proof.stopped_early && none_positive.label == BinaryLabel::Positive &&
        none_positive.proof.evaluated_count == 0,
        "an initially one-sided interval stops before evaluating any tree");
  // A threshold above the initial worst upper bound (70) decides negative at once.
  const auto none_negative = predictor.classify(row, EarlyStopOptions{100.0, std::nullopt, false});
  check(none_negative.proof.stopped_early && none_negative.label == BinaryLabel::Negative &&
        none_negative.proof.evaluated_count == 0,
        "a threshold above every achievable score stops before any tree");
}
}

// Group filtering: trees outside the selected group neither run nor count in
// the remaining bounds, and the filtered decision matches a filtered full run.
void test_group_filtered_early_stop() {
  auto model = load_model(fixture("fixtures/models/mixed-v2.tcm"));
  const auto compiled = Compiler{}.compile(model);
  Predictor predictor(compiled);
  ReferenceEvaluator reference(model);
  check(compiled.group_suffix_bounds.contains("primary") &&
        compiled.group_suffix_bounds.contains("safety"), "suffix tables exist per group");
  std::mt19937 rng(5531);
  std::uniform_real_distribution<double> number(-10, 10);
  std::uniform_int_distribution<int> category(0, 5);
  for (int trial = 0; trial < 2000; ++trial) {
    SparseRow row(std::to_string(trial));
    if (trial % 4) row.set_numeric(10, number(rng));
    if (trial % 3) row.set_category(20, category(rng));
    if (trial % 5) row.set_numeric(30, number(rng));
    const double cut = number(rng);
    const auto decision = predictor.classify(row, EarlyStopOptions{cut, std::string("primary"), false});
    const auto full = predictor.predict(row, PredictOptions{false, std::string("primary")});
    const auto ref = reference.evaluate(row, PredictOptions{false, std::string("primary")});
    const auto full_label = full.score > cut ? BinaryLabel::Positive : BinaryLabel::Negative;
    check(decision.label == full_label, "group-filtered early stop matches the filtered full label");
    check(decision.label == (ref.score > cut ? BinaryLabel::Positive : BinaryLabel::Negative),
          "group-filtered early stop matches the filtered reference label");
    for (const auto& tree : decision.trees) check(tree.group == "primary", "only selected-group trees are evaluated");
  }
  rejects([&] { predictor.classify(parse_row("", model.dictionary, "r"),
                                   EarlyStopOptions{0.0, std::string("nope"), false}); },
          "unknown group is rejected instead of silently using empty bounds");
}

int main() {
  test_sparse_semantics(); test_evidence_and_reference(); test_legacy_and_remap(); test_rejections_and_identity();
  test_compiled_bounds_are_conservative(); test_negative_weight_bounds();
  test_early_stop_matches_full_execution(); test_equality_boundary_continues(); test_group_filtered_early_stop();
  if (failures) { std::cerr << failures << " test(s) failed\n"; return 1; }
  std::cout << "all TreeCaliper tests passed\n"; return 0;
}


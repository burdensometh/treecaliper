#include "treecaliper/caliper.hpp"
#include "treecaliper/compiled.hpp"
#include "treecaliper/feature.hpp"
#include "treecaliper/inference.hpp"
#include "treecaliper/model.hpp"
#include <cmath>
#include <filesystem>
#include <iostream>
#include <sstream>
#include <stdexcept>

using namespace treecaliper;
namespace {
int failures = 0;
void check(bool condition, const char* message) {
  if (!condition) { ++failures; std::cerr << "FAIL: " << message << '\n'; }
}
template <class Function> void rejects(Function function, const char* message) {
  try { function(); check(false, message); } catch (const std::exception&) {}
}
bool close(double a, double b) { return std::abs(a - b) <= 1e-11; }

Ensemble make_coupling_model() {
  // Two trees split the same numeric feature f (id 1, threshold 0).
  //   T1: f<=0 -> leaf -10 (left), f>0 -> leaf +1 (right), missing routes LEFT
  //   T2: f<=0 -> leaf +1 (left),  f>0 -> leaf +10 (right), missing routes LEFT
  // Independent per-tree bounds would span [-9, 11]; because f takes ONE value
  // the coupled extremes are both on the left (f<=0): -10+1 = -9, or right: 1+10 = 11.
  // The trap is a solver that lets T1 pick left and T2 pick right and reports a
  // score that no single completion realizes.
  Ensemble model;
  model.format_version = 2;
  model.revision = "coupling";
  model.base_score = 0;
  FeatureDictionary dictionary(1);
  dictionary.add({1, "f", FeatureKind::Numeric, {}});
  model.dictionary = std::move(dictionary);
  for (int which = 0; which < 2; ++which) {
    Tree tree;
    tree.name = which == 0 ? "t1" : "t2";
    tree.group = "primary";
    tree.weight = 1;
    Node split;
    split.source_id = 0;
    split.leaf = false;
    split.split = SplitKind::NumericLessEqual;
    split.feature_id = 1;
    split.threshold = 0;
    split.missing = MissingDirection::Left;
    split.left = 1;
    split.right = 2;
    Node left;
    left.source_id = 1;
    left.leaf = true;
    left.leaf_value = which == 0 ? -10 : 1;
    Node right;
    right.source_id = 2;
    right.leaf = true;
    right.leaf_value = which == 0 ? 1 : 10;
    tree.nodes = {split, left, right};
    model.trees.push_back(std::move(tree));
  }
  model.validate();
  return model;
}

Ensemble make_wide_model() {
  // Two 3-leaf trees on one numeric feature, producing 4 feasible leaves per
  // query; used to force a budget cutoff and inspect the conservative envelope.
  Ensemble model;
  model.format_version = 2;
  model.revision = "wide";
  model.base_score = 0;
  FeatureDictionary dictionary(1);
  dictionary.add({1, "f", FeatureKind::Numeric, {}});
  model.dictionary = std::move(dictionary);
  Tree tree;
  tree.name = "t";
  tree.group = "g";
  tree.weight = 1;
  Node root;
  root.source_id = 0; root.leaf = false; root.split = SplitKind::NumericLessEqual;
  root.feature_id = 1; root.threshold = 0; root.missing = MissingDirection::Right;
  root.left = 1; root.right = 2;
  Node left; left.source_id = 1; left.leaf = true; left.leaf_value = -5;
  Node rightsplit;
  rightsplit.source_id = 2; rightsplit.leaf = false;
  rightsplit.split = SplitKind::NumericLessEqual;
  rightsplit.feature_id = 1; rightsplit.threshold = 10;
  rightsplit.missing = MissingDirection::Right; rightsplit.left = 3; rightsplit.right = 4;
  Node mid; mid.source_id = 3; mid.leaf = true; mid.leaf_value = 2;
  Node far; far.source_id = 4; far.leaf = true; far.leaf_value = 8;
  tree.nodes = {root, left, rightsplit, mid, far};
  model.trees.push_back(std::move(tree));
  model.validate();
  return model;
}

void test_coupling_uses_one_value() {
  auto model = make_coupling_model();
  Caliper caliper(Compiler{}.compile(model));
  auto row = parse_partial_row("f=[-5,5]", model.dictionary, "r");
  auto result = caliper.analyze(row);
  check(result.exact, "small coupling space must be solved exactly");
  check(close(result.low.value, -9.0) && close(result.high.value, 11.0),
        "coupled extremes match a single shared feature value");
  check(result.low.witness && result.low.witness->verified, "low witness replays through the plan");
  check(result.high.witness && result.high.witness->verified, "high witness replays through the plan");
  // Each reported witness must itself reproduce the claimed score.
  Predictor predictor(Compiler{}.compile(model));
  for (const BoundExtreme* extreme : {&result.low, &result.high}) {
    const auto replayed = predictor.predict(extreme->witness->row, PredictOptions{false, std::nullopt});
    check(close(replayed.score, extreme->value), "witness score is genuinely achievable");
  }
}

void test_missing_distinct_from_explicit() {
  auto model = make_coupling_model();  // both trees route missing to the left
  Caliper caliper(Compiler{}.compile(model));

  // Fixed missing: only the left leaves are reachable.
  auto missing = parse_partial_row("f=?", model.dictionary, "m");
  auto missing_result = caliper.analyze(missing);
  check(close(missing_result.low.value, -9.0) && close(missing_result.high.value, -9.0),
        "fixed missing follows the declared missing direction");
  check(missing_result.low.witness && !missing_result.low.witness->row.present(1),
        "missing witness leaves the feature absent");

  // Fixed explicit zero: <=0 takes the left split, never the missing route.
  auto zero = parse_partial_row("f=0", model.dictionary, "z");
  auto zero_result = caliper.analyze(zero);
  check(close(zero_result.low.value, -9.0), "explicit zero compares at the threshold");
  check(zero_result.low.witness && zero_result.low.witness->row.present(1),
        "explicit zero witness keeps the feature present");

  // Value OR missing keeps both routes and therefore widens the range.
  auto either = parse_partial_row("f=5?", model.dictionary, "e");
  auto either_result = caliper.analyze(either);
  check(close(either_result.low.value, -9.0) && close(either_result.high.value, 11.0),
        "value-or-missing domain keeps both routes");
}

void test_interval_edges_and_open_bounds() {
  auto model = make_coupling_model();
  Caliper caliper(Compiler{}.compile(model));

  // Open upper bound at 0: no present value may take the <=0 branch, so present
  // completions go right; missing still routes left.
  auto open_row = parse_partial_row("f=(0,5]", model.dictionary, "o");
  auto open_result = caliper.analyze(open_row);
  check(close(open_result.high.value, 11.0), "open interval excludes the threshold value");
  check(open_result.high.witness && open_result.high.witness->row.find(1)->numeric > 0,
        "open-bound witness picks a strictly greater value");

  // Entirely positive interval rules out the left leaves.
  auto positive = parse_partial_row("f=[1,5]", model.dictionary, "p");
  auto positive_result = caliper.analyze(positive);
  check(close(positive_result.low.value, 11.0), "positive interval cannot reach left leaves");
}

void test_conservative_envelope_on_cutoff() {
  auto model = make_wide_model();
  Caliper caliper(Compiler{}.compile(model));
  auto row = parse_partial_row("f=[-100,100]", model.dictionary, "w");

  auto exact = caliper.analyze(row, CaliperOptions{100000, 0.0, std::nullopt});
  check(exact.exact && close(exact.low.value, -5.0) && close(exact.high.value, 8.0),
        "wide model is exact under a generous budget");

  auto starved = caliper.analyze(row, CaliperOptions{0, 0.0, std::nullopt});
  check(starved.cutoff && !starved.exact, "zero budget reports a cutoff, not a fake exact result");
  // The envelope must still cover the proven exact range.
  check(starved.outer_low <= exact.low.value + 1e-12 &&
            starved.outer_high >= exact.high.value - 1e-12,
        "conservative envelope covers the true exact range");
  check(close(starved.outer_low, -5.0) && close(starved.outer_high, 8.0),
        "single-tree envelope equals its per-leaf relaxation");
  check(!starved.low.has_witness && !starved.high.has_witness,
        "no fabricated witness is reported when nothing was explored");
}

void test_classification_determination() {
  auto model = make_coupling_model();  // scores are -9 or 11
  Caliper caliper(Compiler{}.compile(model));
  auto row = parse_partial_row("f=[-5,5]", model.dictionary, "c");

  auto at_zero = caliper.analyze(row, CaliperOptions{100000, 0.0, std::nullopt});
  check(!at_zero.classification.determined, "both classes occur, so the label is undetermined");
  check(at_zero.classification.proof == ClassProof::ExactEnumeration,
        "undetermined result still carries an exact proof");

  auto low_threshold = caliper.analyze(row, CaliperOptions{100000, -100.0, std::nullopt});
  check(low_threshold.classification.determined && low_threshold.classification.label == 1,
        "threshold below every score determines label 1");
  auto high_threshold = caliper.analyze(row, CaliperOptions{100000, 100.0, std::nullopt});
  check(high_threshold.classification.determined && high_threshold.classification.label == 0,
        "threshold above every score determines label 0");
}

void test_categorical_sets_and_missing() {
  Ensemble model;
  model.format_version = 2;
  model.revision = "cat";
  model.base_score = 0;
  FeatureDictionary dictionary(1);
  dictionary.add({7, "country", FeatureKind::Categorical, {}});
  model.dictionary = std::move(dictionary);
  Tree tree;
  tree.name = "t"; tree.group = "g"; tree.weight = 1;
  Node split;
  split.source_id = 0; split.leaf = false; split.split = SplitKind::CategoryIn;
  split.feature_id = 7; split.categories = {1, 2};
  split.missing = MissingDirection::Right; split.left = 1; split.right = 2;
  Node inside; inside.source_id = 1; inside.leaf = true; inside.leaf_value = 5;
  Node outside; outside.source_id = 2; outside.leaf = true; outside.leaf_value = -5;
  tree.nodes = {split, inside, outside};
  model.trees.push_back(std::move(tree));
  model.validate();

  Caliper caliper(Compiler{}.compile(model));
  auto inside_row = parse_partial_row("country={1,2}", model.dictionary, "i");
  check(close(caliper.analyze(inside_row).low.value, 5.0), "categorical set membership routes left");
  auto outside_row = parse_partial_row("country={3,4}", model.dictionary, "o");
  check(close(caliper.analyze(outside_row).low.value, -5.0), "excluded categories route right");
  auto both = parse_partial_row("country={1,3}", model.dictionary, "b");
  auto both_result = caliper.analyze(both);
  check(close(both_result.low.value, -5.0) && close(both_result.high.value, 5.0),
        "mixed categorical set spans both leaves");
  auto with_missing = parse_partial_row("country={1,3}?", model.dictionary, "m");
  auto missing_result = caliper.analyze(with_missing);
  check(close(missing_result.low.value, -5.0) && close(missing_result.high.value, 5.0),
        "missing option routes right like the excluded categories");
}

void test_parser_rejections() {
  auto model = make_coupling_model();
  rejects([&] { parse_partial_row("f=(5,5]", model.dictionary, "x"); },
          "empty open interval is rejected");
  rejects([&] { parse_partial_row("f=[5,1]", model.dictionary, "x"); },
          "inverted interval is rejected");
  rejects([&] { parse_partial_row("f=[0,1] f=2", model.dictionary, "x"); },
          "duplicate feature is rejected");
  rejects([&] { parse_partial_row("f={1,2}", model.dictionary, "x"); },
          "set domain on numeric feature is rejected");
  bool accepted = true;
  try { parse_partial_row("f=[0,1]", model.dictionary, "x"); }
  catch (const std::exception&) { accepted = false; }
  check(accepted, "well-formed numeric interval is accepted");
}

void test_unmentioned_feature_is_missing() {
  auto model = load_model(std::filesystem::path(TREECALIPER_SOURCE_DIR) /
                          "fixtures/models/mixed-v2.tcm");
  Caliper caliper(Compiler{}.compile(model));
  // Only temperature present; country and pressure are unmentioned -> missing.
  auto row = parse_partial_row("temperature=2", model.dictionary, "u");
  auto result = caliper.analyze(row);
  check(close(result.low.value, result.high.value), "fully fixed completion has one score");
  Predictor predictor(Compiler{}.compile(model));
  SparseRow concrete("u");
  concrete.set_numeric(10, 2);
  check(close(predictor.predict(concrete).score, result.low.value),
        "unmentioned features behave exactly like sparse missing values");
}

void test_fixture_model_matches_direct_scoring() {
  auto model = load_model(std::filesystem::path(TREECALIPER_SOURCE_DIR) /
                          "fixtures/models/mixed-v2.tcm");
  auto compiled = Compiler{}.compile(model);
  Caliper caliper(compiled);
  Predictor predictor(compiled);
  // A fully fixed partial row must reproduce ordinary prediction exactly.
  auto partial = parse_partial_row("temperature=-1 country=3 pressure=8", model.dictionary, "fixed");
  auto bound = caliper.analyze(partial);
  auto concrete = parse_row("temperature=-1 country=3 pressure=8", model.dictionary, "fixed");
  check(close(bound.low.value, bound.high.value) &&
            close(bound.low.value, predictor.predict(concrete).score),
        "fixed partial row collapses to the predictor score");
}

void test_finite_category_domain_never_leaks() {
  // A leaf whose path only accumulates categorical exclusions must still be
  // bounded by the query's finite allowed set, never reach a code outside it.
  Ensemble model;
  model.format_version = 2;
  model.revision = "leak";
  model.base_score = 0;
  FeatureDictionary dictionary(1);
  dictionary.add({1, "c", FeatureKind::Categorical, {}});
  model.dictionary = std::move(dictionary);
  Tree tree;
  tree.name = "t"; tree.group = "g"; tree.weight = 1;
  Node split;  // category in {4} goes left; everything else goes right
  split.source_id = 0; split.split = SplitKind::CategoryIn;
  split.feature_id = 1; split.categories = {4};
  split.missing = MissingDirection::Right; split.left = 1; split.right = 2;
  Node inside; inside.source_id = 1; inside.leaf = true; inside.leaf_value = 9;
  Node outside; outside.source_id = 2; outside.leaf = true; outside.leaf_value = -9;
  tree.nodes = {split, inside, outside};
  model.trees.push_back(std::move(tree));
  model.validate();

  Caliper caliper(Compiler{}.compile(model));
  // Allowed codes {2,5}: neither equals 4, so only the outside leaf is reachable
  // and every witness code must belong to {2,5}.
  auto result = caliper.analyze(parse_partial_row("c={2,5}", model.dictionary, "d"));
  check(close(result.low.value, -9.0) && close(result.high.value, -9.0),
        "exclusion-only path stays inside the finite domain");
  check(result.low.witness && result.low.witness->verified, "finite-domain witness verifies");
  if (result.low.witness) {
    const auto* value = result.low.witness->row.find(1);
    check(value && (value->category == 2 || value->category == 5),
          "witness never picks an out-of-domain category");
  }
}

void test_repeated_split_missing_conjunction() {
  // One feature split twice along each root-to-leaf path. A missing value only
  // reaches a leaf when EVERY split routes missing that way; a single
  // assignment-style flag would wrongly reopen the missing route downstream.
  Ensemble model;
  model.format_version = 2;
  model.revision = "repeat";
  model.base_score = 0;
  FeatureDictionary dictionary(1);
  dictionary.add({1, "f", FeatureKind::Numeric, {}});
  model.dictionary = std::move(dictionary);
  Tree tree;
  tree.name = "t"; tree.group = "g"; tree.weight = 1;
  Node root;  // f<=0, missing -> LEFT
  root.source_id = 0; root.split = SplitKind::NumericLessEqual;
  root.feature_id = 1; root.threshold = 0; root.missing = MissingDirection::Left;
  root.left = 1; root.right = 4;
  Node inner_left;  // f<=5, missing -> LEFT
  inner_left.source_id = 1; inner_left.split = SplitKind::NumericLessEqual;
  inner_left.feature_id = 1; inner_left.threshold = 5;
  inner_left.missing = MissingDirection::Left; inner_left.left = 2; inner_left.right = 3;
  Node leaf2; leaf2.source_id = 2; leaf2.leaf = true; leaf2.leaf_value = 10;
  Node leaf3; leaf3.source_id = 3; leaf3.leaf = true; leaf3.leaf_value = 20;
  Node inner_right;  // f>-5 region, missing -> RIGHT
  inner_right.source_id = 4; inner_right.split = SplitKind::NumericLessEqual;
  inner_right.feature_id = 1; inner_right.threshold = -5;
  inner_right.missing = MissingDirection::Right; inner_right.left = 5; inner_right.right = 6;
  Node leaf5; leaf5.source_id = 5; leaf5.leaf = true; leaf5.leaf_value = 30;
  Node leaf6; leaf6.source_id = 6; leaf6.leaf = true; leaf6.leaf_value = 40;
  tree.nodes = {root, inner_left, leaf2, leaf3, inner_right, leaf5, leaf6};
  model.trees.push_back(std::move(tree));
  model.validate();

  Caliper caliper(Compiler{}.compile(model));
  // Fixed missing: root left then inner_left left -> only leaf 10.
  auto missing = caliper.analyze(parse_partial_row("f=?", model.dictionary, "m"));
  check(close(missing.low.value, 10.0) && close(missing.high.value, 10.0),
        "missing survives only when every split routes missing");
  // Present over a wide interval: leaf 10 (f<=0) and leaf 40 (f>0); leaves 20
  // and 30 are internally contradictory and unreachable by any present value.
  auto present = caliper.analyze(parse_partial_row("f=[-10,10]", model.dictionary, "p"));
  check(close(present.low.value, 10.0) && close(present.high.value, 40.0),
        "contradictory repeated-split leaves are excluded");
  // Present OR missing keeps the same numeric range.
  auto either = caliper.analyze(parse_partial_row("f=[-10,10]?", model.dictionary, "e"));
  check(close(either.low.value, 10.0) && close(either.high.value, 40.0),
        "missing route is unioned with the present interval");
}

}  // namespace

int main() {
  test_coupling_uses_one_value();
  test_missing_distinct_from_explicit();
  test_interval_edges_and_open_bounds();
  test_conservative_envelope_on_cutoff();
  test_classification_determination();
  test_categorical_sets_and_missing();
  test_parser_rejections();
  test_unmentioned_feature_is_missing();
  test_fixture_model_matches_direct_scoring();
  test_finite_category_domain_never_leaks();
  test_repeated_split_missing_conjunction();
  if (failures) { std::cerr << failures << " caliper test(s) failed\n"; return 1; }
  std::cout << "all TreeCaliper caliper tests passed\n";
  return 0;
}

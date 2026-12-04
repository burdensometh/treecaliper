#include "treecaliper/compiled.hpp"
#include "treecaliper/diff.hpp"
#include "treecaliper/evidence.hpp"
#include "treecaliper/feature.hpp"
#include "treecaliper/inference.hpp"
#include "treecaliper/model.hpp"
#include "treecaliper/reference.hpp"
#include <algorithm>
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

Ensemble parse_text(const std::string& text) {
  std::istringstream input(text);
  return parse_model(input);
}

bool has_bridge(const RevisionDiff& diff, std::uint32_t old_id, std::uint32_t new_id) {
  return std::any_of(diff.feature_bridges.begin(), diff.feature_bridges.end(),
                     [&](const FeatureBridge& bridge) {
                       return bridge.old_id == old_id && bridge.new_id == new_id;
                     });
}

const TreeLink* find_link(const std::vector<TreeLink>& links, const std::string& name) {
  const auto found = std::find_if(links.begin(), links.end(),
                                  [&](const TreeLink& link) { return link.old_name == name; });
  return found == links.end() ? nullptr : &*found;
}

bool has_side(const std::vector<TreeSide>& sides, const std::string& name) {
  return std::any_of(sides.begin(), sides.end(),
                     [&](const TreeSide& side) { return side.name == name; });
}

void test_revision_diff_alignment() {
  auto old_model = load_model(fixture("fixtures/models/mixed-v2.tcm"));
  auto new_model = load_model(fixture("fixtures/models/mixed-v3.tcm"));
  auto diff = build_revision_diff(old_model, new_model,
                                  "temperature=-1 country=3 pressure=8", "review-row");
  check(diff.old_revision == "demo-v2" && diff.new_revision == "demo-v3", "diff keeps both revisions");
  check(diff.old_dictionary_generation == 7 && diff.new_dictionary_generation == 8,
        "diff keeps both dictionary generations");
  check(has_bridge(diff, 10, 110) && has_bridge(diff, 20, 120) && has_bridge(diff, 30, 130),
        "renumbered features align by name and alias");
  check(diff.feature_bridges.size() == 3, "new-only feature does not create a bridge");
  check(diff.matched.size() == 1 && diff.matched.front().old_name == "numeric",
        "same-name trees are matched");
  const auto* numeric = find_link(diff.matched, "numeric");
  check(numeric && close(numeric->old_contribution, -1) && close(numeric->new_contribution, -1)
        && close(numeric->delta, 0), "matched tree carries both contributions and delta");
  check(diff.renamed.size() == 2, "category and pressure trees are recovered as renames");
  const auto* category = find_link(diff.renamed, "category");
  const auto* pressure = find_link(diff.renamed, "pressure");
  check(category && category->new_name == "categorical", "category tree rename is detected");
  check(pressure && pressure->new_name == "pressure-guard" && pressure->renamed,
        "equal semantic signature recovers a renamed tree");
  check(has_side(diff.added, "humidity-guard"), "new tree is listed as added");
  check(diff.removed.empty(), "no tree was removed");
  check(close(diff.old_score, 0.25) && close(diff.new_score, 0.75)
        && close(diff.score_delta, 0.5), "both sides score the same input and delta is reported");
  check(diff.reconciled, "base plus group totals reconcile to the score delta");
  check(close(diff.base_delta, 0.25) && close(diff.group_delta, 0.25),
        "delta decomposes into base and weighted tree contributions");
  check(diff.groups.size() == 2, "per-group weighted totals are reported");
  const auto safety = std::find_if(diff.groups.begin(), diff.groups.end(),
                                   [](const GroupTotal& item) { return item.group == "safety"; });
  check(safety != diff.groups.end() && close(safety->old_contribution, -1)
        && close(safety->new_contribution, -0.75) && close(safety->delta, 0.25),
        "group weighted totals include rename and added trees");
}

void test_revision_diff_group_filter() {
  auto old_model = load_model(fixture("fixtures/models/mixed-v2.tcm"));
  auto new_model = load_model(fixture("fixtures/models/mixed-v3.tcm"));
  auto diff = build_revision_diff(old_model, new_model,
                                  "temperature=-1 country=3 pressure=8", "review-row", "safety");
  check(diff.group.value_or("") == "safety", "group filter is recorded");
  check(diff.matched.size() == 1 && diff.renamed.size() == 2, "alignment covers the whole ensemble");
  check(!diff.matched.front().included, "trees outside the group are excluded from totals");
  const auto renamed = find_link(diff.renamed, "pressure");
  check(renamed && renamed->included, "renamed tree in the group stays included");
  const auto excluded_rename = find_link(diff.renamed, "category");
  check(excluded_rename && !excluded_rename->included,
        "renamed tree outside the group is excluded from totals");
  check(diff.groups.size() == 1 && diff.groups.front().group == "safety",
        "only the selected group contributes totals");
  check(close(diff.old_group_total, -1) && close(diff.new_group_total, -0.75),
        "filtered group totals hold on both revisions");
  check(close(diff.old_base + diff.old_group_total, diff.old_score)
        && close(diff.new_base + diff.new_group_total, diff.new_score),
        "filtered scores still reconcile against the same base score");
  check(diff.excluded_trees > 0, "excluded tree count is reported");
}

void test_revision_diff_roundtrip_and_replay() {
  auto old_model = load_model(fixture("fixtures/models/mixed-v2.tcm"));
  auto new_model = load_model(fixture("fixtures/models/mixed-v3.tcm"));
  auto original = build_revision_diff(old_model, new_model,
                                      "temperature=-1 country=3 pressure=8", "review-row");
  std::ostringstream record;
  write_diff(original, record);
  std::istringstream input(record.str());
  auto reopened = parse_diff(input);
  check(reopened.old_revision == original.old_revision
        && reopened.new_revision == original.new_revision, "report round trip keeps revisions");
  check(reopened.digest == original.digest, "report round trip keeps the digest");
  const auto verification = verify_diff(old_model, new_model, reopened);
  check(verification.valid, "reopened report replays against the original revisions");
}

void test_revision_diff_tamper_and_wrong_revision() {
  auto old_model = load_model(fixture("fixtures/models/mixed-v2.tcm"));
  auto new_model = load_model(fixture("fixtures/models/mixed-v3.tcm"));
  auto original = build_revision_diff(old_model, new_model,
                                      "temperature=-1 country=3 pressure=8", "review-row");
  auto tampered = original;
  tampered.score_delta += 1;
  check(verify_diff(old_model, new_model, tampered).code == "digest-mismatch",
        "edited diff report fails digest verification");
  auto swapped_base = new_model;
  swapped_base.base_score = 0.75;
  check(verify_diff(old_model, swapped_base, original).code == "new-model-mismatch",
        "replaying against another revision is refused by fingerprint");
}

void test_revision_diff_refusals() {
  const char* many_to_one[] = {
      R"(TREECALIPER 2
REVISION a
BASE 0
DICTIONARY 1
FEATURE 1 alpha NUM -
FEATURE 2 beta NUM -
TREE t g 1
NODE 0 NUM 1 0 LEFT 1 2 END
LEAF 1 1
LEAF 2 2
ENDTREE
)",
      R"(TREECALIPER 2
REVISION b
BASE 0
DICTIONARY 2
FEATURE 7 alpha NUM beta
TREE t g 1
NODE 0 NUM 7 0 LEFT 1 2 END
LEAF 1 1
LEAF 2 2
ENDTREE
)"};
  const auto ambiguous_dict = parse_text(many_to_one[0]);
  const auto collapsed_dict = parse_text(many_to_one[1]);
  rejects([&] { build_revision_diff(ambiguous_dict, collapsed_dict, "alpha=1", "r"); },
          "many-to-one dictionary alignment is refused");

  FeatureDictionary kind_source(1);
  kind_source.add({1, "alpha", FeatureKind::Numeric, {}});
  FeatureDictionary kind_target(2);
  kind_target.add({9, "alpha", FeatureKind::Categorical, {}});
  Ensemble kind_old; kind_old.revision = "a"; kind_old.base_score = 0; kind_old.dictionary = kind_source;
  Ensemble kind_new; kind_new.revision = "b"; kind_new.base_score = 0; kind_new.dictionary = kind_target;
  kind_old.trees.push_back(Tree{"t", "g", 1, {Node{0, true, 1}}});
  kind_new.trees.push_back(Tree{"t", "g", 1, {Node{0, true, 1}}});
  rejects([&] { build_revision_diff(kind_old, kind_new, "alpha=1", "r"); },
          "feature kind change is refused");

  const char* missing_feature_old = R"(TREECALIPER 2
REVISION a
BASE 0
DICTIONARY 1
FEATURE 1 alpha NUM -
TREE t g 1
NODE 0 NUM 1 0 LEFT 1 2 END
LEAF 1 1
LEAF 2 2
ENDTREE
)";
  const char* missing_feature_new = R"(TREECALIPER 2
REVISION b
BASE 0
DICTIONARY 2
FEATURE 1 beta NUM -
TREE t g 1
NODE 0 NUM 1 0 LEFT 1 2 END
LEAF 1 1
LEAF 2 2
ENDTREE
)";
  rejects([&] { build_revision_diff(parse_text(missing_feature_old),
                                    parse_text(missing_feature_new), "alpha=1", "r"); },
          "input feature absent from the new dictionary is refused");

  const char* tree_ambiguous_old = R"(TREECALIPER 2
REVISION a
BASE 0
DICTIONARY 1
FEATURE 1 alpha NUM -
TREE t1 g 1
NODE 0 NUM 1 0 LEFT 1 2 END
LEAF 1 1
LEAF 2 2
ENDTREE
TREE t2 g 1
NODE 0 NUM 1 0 LEFT 1 2 END
LEAF 1 1
LEAF 2 2
ENDTREE
)";
  const char* tree_ambiguous_new = R"(TREECALIPER 2
REVISION b
BASE 0
DICTIONARY 2
FEATURE 1 alpha NUM -
TREE r1 g 1
NODE 0 NUM 1 0 LEFT 1 2 END
LEAF 1 1
LEAF 2 2
ENDTREE
TREE r2 g 1
NODE 0 NUM 1 0 LEFT 1 2 END
LEAF 1 1
LEAF 2 2
ENDTREE
)";
  rejects([&] { build_revision_diff(parse_text(tree_ambiguous_old),
                                    parse_text(tree_ambiguous_new), "alpha=1", "r"); },
          "ambiguous tree rename pairing is refused");
}

void test_revision_diff_group_move_and_input_divergence() {
  const char* moved_old = R"(TREECALIPER 2
REVISION a
BASE 0
DICTIONARY 1
FEATURE 1 alpha NUM -
TREE t primary 1
NODE 0 NUM 1 0 LEFT 1 2 END
LEAF 1 1
LEAF 2 2
ENDTREE
)";
  const char* moved_new = R"(TREECALIPER 2
REVISION b
BASE 0
DICTIONARY 2
FEATURE 1 alpha NUM -
TREE t secondary 1
NODE 0 NUM 1 0 LEFT 1 2 END
LEAF 1 1
LEAF 2 2
ENDTREE
)";
  auto diff = build_revision_diff(parse_text(moved_old), parse_text(moved_new), "alpha=1", "r");
  check(has_side(diff.removed, "t") && has_side(diff.added, "t"),
        "same-name tree moving groups is reported as remove plus add, not a rename");
  check(diff.removed.front().group == "primary" && diff.added.front().group == "secondary",
        "group move keeps each side's group attribution");
  check(diff.reconciled, "group move still reconciles on both revisions");
  auto filtered = build_revision_diff(parse_text(moved_old), parse_text(moved_new),
                                      "alpha=1", "r", "primary");
  check(filtered.groups.size() == 1 && filtered.groups.front().group == "primary",
        "group filter counts the old-side attribution only");
  check(close(filtered.old_group_total, 2) && close(filtered.new_group_total, 0)
        && close(filtered.score_delta, filtered.base_delta + filtered.group_delta),
        "filtered delta still decomposes into base and group totals");
}
}

int main() {
  test_sparse_semantics(); test_evidence_and_reference(); test_legacy_and_remap(); test_rejections_and_identity();
  test_revision_diff_alignment(); test_revision_diff_group_filter();
  test_revision_diff_roundtrip_and_replay(); test_revision_diff_tamper_and_wrong_revision();
  test_revision_diff_refusals(); test_revision_diff_group_move_and_input_divergence();
  if (failures) { std::cerr << failures << " test(s) failed\n"; return 1; }
  std::cout << "all TreeCaliper tests passed\n"; return 0;
}


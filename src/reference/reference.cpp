#include "treecaliper/reference.hpp"
#include "treecaliper/compiled.hpp"
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace treecaliper {
namespace {

TreeContribution interpret(const Tree& tree, const SparseRow& row, bool capture) {
  TreeContribution result; result.tree = tree.name; result.group = tree.group; result.weight = tree.weight;
  std::uint32_t index = 0;
  for (std::size_t guard = 0; guard <= tree.nodes.size(); ++guard) {
    const auto& node = tree.nodes.at(index);
    if (node.leaf) {
      result.leaf_id = node.source_id; result.leaf_value = node.leaf_value;
      result.contribution = node.leaf_value * tree.weight; return result;
    }
    PathStep step; step.node_id = node.source_id; step.feature_id = node.feature_id; step.split = node.split;
    const auto* value = row.find(node.feature_id); step.present = value != nullptr;
    bool left = node.missing == MissingDirection::Left;
    if (value) {
      if (node.split == SplitKind::NumericLessEqual) {
        if (value->kind != FeatureKind::Numeric) throw std::invalid_argument("reference type mismatch");
        step.numeric = value->numeric; left = value->numeric <= node.threshold;
      } else {
        if (value->kind != FeatureKind::Categorical) throw std::invalid_argument("reference type mismatch");
        step.category = value->category; step.unknown = value->unknown_category; step.category_label = value->category_label;
        if (value->unknown_category) left = node.unknown == MissingDirection::Left;
        else left = std::find(node.categories.begin(), node.categories.end(), value->category) != node.categories.end();
      }
    }
    step.went_left = left; if (capture) result.path.push_back(step); index = left ? node.left : node.right;
  }
  throw std::logic_error("reference tree did not terminate");
}

}  // namespace

ReferenceEvaluator::ReferenceEvaluator(const Ensemble& model) : model_(model) { model_.validate(); }

Prediction ReferenceEvaluator::evaluate(const SparseRow& row, const PredictOptions& options) const {
  Prediction result; result.row_key = row.key(); result.revision = model_.revision;
  result.fingerprint = Compiler::semantic_fingerprint(model_); result.base_score = model_.base_score;
  long double score = model_.base_score;
  for (const auto& tree : model_.trees) {
    if (options.group && tree.group != *options.group) continue;
    auto contribution = interpret(tree, row, options.capture_path);
    score += static_cast<long double>(contribution.contribution);
    result.trees.push_back(std::move(contribution));
  }
  result.score = static_cast<double>(score); return result;
}

Difference compare_predictions(const Prediction& compiled, const Prediction& reference, double tolerance) {
  Difference difference; difference.score_delta = compiled.score - reference.score;
  const auto close = [&](double a, double b) { return std::abs(a - b) <= tolerance * std::max({1.0, std::abs(a), std::abs(b)}); };
  if (compiled.fingerprint != reference.fingerprint) difference.problems.push_back("model fingerprint differs");
  if (!close(compiled.score, reference.score)) difference.problems.push_back("total score differs");
  if (compiled.trees.size() != reference.trees.size()) difference.problems.push_back("tree count differs");
  const auto count = std::min(compiled.trees.size(), reference.trees.size());
  for (std::size_t i = 0; i < count; ++i) {
    if (compiled.trees[i].tree != reference.trees[i].tree) difference.problems.push_back("tree order differs at " + std::to_string(i));
    if (compiled.trees[i].leaf_id != reference.trees[i].leaf_id) difference.problems.push_back("leaf differs at " + std::to_string(i));
    if (!close(compiled.trees[i].contribution, reference.trees[i].contribution)) difference.problems.push_back("contribution differs at " + std::to_string(i));
  }
  difference.equal = difference.problems.empty(); return difference;
}

}  // namespace treecaliper

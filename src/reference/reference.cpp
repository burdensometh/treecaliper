#include "treecaliper/reference.hpp"
#include "treecaliper/compiled.hpp"
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace treecaliper {
namespace {

TreeContribution interpret(const Tree& tree, const SparseRow& row, std::size_t dimensions, bool capture) {
  TreeContribution result; result.tree = tree.name; result.group = tree.group;
  result.dimensions = tree.dimensions; result.weight = tree.weight;
  std::uint32_t index = 0;
  for (std::size_t guard = 0; guard <= tree.nodes.size(); ++guard) {
    const auto& node = tree.nodes.at(index);
    if (node.leaf) {
      result.leaf_id = node.source_id; result.leaf_values = node.leaf_values;
      result.contributions.assign(dimensions, 0.0);
      if (tree.dimensions.empty()) {
        result.contributions[0] = node.leaf_values.front() * tree.weight;
      } else {
        for (const auto dimension : tree.dimensions) {
          if (dimension >= dimensions) throw std::invalid_argument("reference tree targets an undeclared dimension");
          result.contributions[dimension] = node.leaf_values[dimension] * tree.weight;
        }
      }
      return result;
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
        step.category = value->category;
        left = std::find(node.categories.begin(), node.categories.end(), value->category) != node.categories.end();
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
  result.fingerprint = Compiler::semantic_fingerprint(model_);
  result.targets = model_.targets;
  const std::size_t dimensions = model_.dimensions();
  result.base_scores = model_.base_scores;
  if (result.base_scores.empty()) result.base_scores.assign(dimensions, 0.0);
  std::vector<long double> scores(dimensions);
  for (std::size_t dimension = 0; dimension < dimensions; ++dimension)
    scores[dimension] = static_cast<long double>(result.base_scores[dimension]);
  for (const auto& tree : model_.trees) {
    if (options.group && tree.group != *options.group) continue;
    auto contribution = interpret(tree, row, dimensions, options.capture_path);
    for (std::size_t dimension = 0; dimension < dimensions; ++dimension)
      scores[dimension] += static_cast<long double>(contribution.contributions[dimension]);
    result.trees.push_back(std::move(contribution));
  }
  result.scores.assign(dimensions, 0.0);
  for (std::size_t dimension = 0; dimension < dimensions; ++dimension)
    result.scores[dimension] = static_cast<double>(scores[dimension]);
  return result;
}

Difference compare_predictions(const Prediction& compiled, const Prediction& reference, double tolerance) {
  Difference difference;
  const auto close = [&](double a, double b) { return std::abs(a - b) <= tolerance * std::max({1.0, std::abs(a), std::abs(b)}); };
  if (compiled.fingerprint != reference.fingerprint) difference.problems.push_back("model fingerprint differs");
  if (compiled.scores.size() != reference.scores.size()) {
    difference.problems.push_back("dimension count differs");
  } else {
    difference.score_delta.resize(compiled.scores.size());
    for (std::size_t dimension = 0; dimension < compiled.scores.size(); ++dimension) {
      difference.score_delta[dimension] = compiled.scores[dimension] - reference.scores[dimension];
      if (!close(compiled.scores[dimension], reference.scores[dimension]))
        difference.problems.push_back("total score differs at dimension " + std::to_string(dimension));
    }
  }
  if (compiled.targets != reference.targets) difference.problems.push_back("declared targets differ");
  if (compiled.trees.size() != reference.trees.size()) difference.problems.push_back("tree count differs");
  const auto count = std::min(compiled.trees.size(), reference.trees.size());
  for (std::size_t i = 0; i < count; ++i) {
    if (compiled.trees[i].tree != reference.trees[i].tree) difference.problems.push_back("tree order differs at " + std::to_string(i));
    if (compiled.trees[i].leaf_id != reference.trees[i].leaf_id) difference.problems.push_back("leaf differs at " + std::to_string(i));
    if (compiled.trees[i].contributions.size() != reference.trees[i].contributions.size()) {
      difference.problems.push_back("contribution shape differs at " + std::to_string(i));
      continue;
    }
    for (std::size_t dimension = 0; dimension < compiled.trees[i].contributions.size(); ++dimension)
      if (!close(compiled.trees[i].contributions[dimension], reference.trees[i].contributions[dimension]))
        difference.problems.push_back("contribution differs at " + std::to_string(i) + "," + std::to_string(dimension));
  }
  difference.equal = difference.problems.empty(); return difference;
}

}  // namespace treecaliper

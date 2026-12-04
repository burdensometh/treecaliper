#include "treecaliper/inference.hpp"
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace treecaliper {
namespace {

bool decide(const CompiledNode& node, const FeatureValue* value, PathStep& step) {
  step.node_id = node.source_id;
  step.feature_id = node.feature_id;
  step.split = node.split;
  step.present = value != nullptr;
  if (!value) return node.missing == MissingDirection::Left;
  if (node.split == SplitKind::NumericLessEqual) {
    if (value->kind != FeatureKind::Numeric) throw std::invalid_argument("numeric node received categorical value");
    step.numeric = value->numeric;
    return value->numeric <= node.threshold;
  }
  if (value->kind != FeatureKind::Categorical) throw std::invalid_argument("categorical node received numeric value");
  step.category = value->category;
  return std::binary_search(node.categories.begin(), node.categories.end(), value->category);
}

TreeContribution run_tree(const CompiledTree& tree, const SparseRow& row, std::size_t dimensions, bool capture) {
  TreeContribution contribution;
  contribution.tree = tree.name;
  contribution.group = tree.group;
  contribution.dimensions = tree.dimensions;
  contribution.weight = tree.weight;
  std::uint32_t index = 0;
  std::size_t remaining = tree.nodes.size() + 1;
  std::size_t steps = 0;
  while (remaining--) {
    const auto& node = tree.nodes.at(index);
    if (node.leaf) {
      contribution.leaf_id = node.source_id;
      contribution.leaf_values = node.leaf_values;
      contribution.contributions.assign(dimensions, 0.0);
      // A scalar tree (v1/v2) owns the implicit dimension 0 even though its
      // dimensions vector is empty in the compiled plan.
      if (tree.dimensions.empty()) {
        contribution.contributions[0] = node.leaf_values.front() * tree.weight;
      } else {
        for (const auto dimension : tree.dimensions) {
          if (dimension >= dimensions) throw std::logic_error("tree targets an undeclared dimension");
          contribution.contributions[dimension] = node.leaf_values[dimension] * tree.weight;
        }
      }
      return contribution;
    }
    if (++steps > tree.nodes.size()) throw std::logic_error("compiled tree did not terminate");
    PathStep step;
    const bool left = decide(node, row.find(node.feature_id), step);
    step.went_left = left;
    if (capture) contribution.path.push_back(step);
    index = left ? node.left : node.right;
  }
  throw std::logic_error("compiled tree did not terminate");
}

}  // namespace

Predictor::Predictor(CompiledModel model) : model_(std::move(model)) {}

Prediction Predictor::predict(const SparseRow& row, const PredictOptions& options) const {
  Prediction result;
  result.row_key = row.key(); result.revision = model_.revision; result.fingerprint = model_.fingerprint;
  result.targets = model_.targets;
  const std::size_t dimensions = model_.dimensions();
  result.base_scores = model_.base_scores;
  if (result.base_scores.empty()) result.base_scores.assign(dimensions, 0.0);
  result.scores = result.base_scores;
  for (const auto& tree : model_.trees) {
    if (options.group && tree.group != *options.group) continue;
    auto value = run_tree(tree, row, dimensions, options.capture_path);
    // Totals are defined as base plus tree contributions in declared order,
    // so every dimension accumulates left-to-right in that same order.
    for (std::size_t dimension = 0; dimension < dimensions; ++dimension)
      result.scores[dimension] += value.contributions[dimension];
    result.trees.push_back(std::move(value));
  }
  return result;
}

std::vector<Prediction> Predictor::predict_batch(const std::vector<SparseRow>& rows,
                                                  const PredictOptions& options) const {
  std::vector<Prediction> result; result.reserve(rows.size());
  for (const auto& row : rows) result.push_back(predict(row, options));
  return result;
}

}  // namespace treecaliper

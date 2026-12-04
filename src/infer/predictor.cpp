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
  // Absent and unknown are distinct inputs: missing follows the declared
  // missing direction, an unresolved categorical label the unknown direction.
  if (!value) return node.missing == MissingDirection::Left;
  if (node.split == SplitKind::NumericLessEqual) {
    if (value->kind != FeatureKind::Numeric) throw std::invalid_argument("numeric node received categorical value");
    step.numeric = value->numeric;
    return value->numeric <= node.threshold;
  }
  if (value->kind != FeatureKind::Categorical) throw std::invalid_argument("categorical node received numeric value");
  step.category = value->category;
  step.unknown = value->unknown_category;
  step.category_label = value->category_label;
  if (value->unknown_category) return node.unknown == MissingDirection::Left;
  return std::binary_search(node.categories.begin(), node.categories.end(), value->category);
}

TreeContribution run_tree(const CompiledTree& tree, const SparseRow& row, bool capture) {
  TreeContribution contribution;
  contribution.tree = tree.name;
  contribution.group = tree.group;
  contribution.weight = tree.weight;
  std::uint32_t index = 0;
  std::size_t remaining = tree.nodes.size() + 1;
  while (remaining--) {
    const auto& node = tree.nodes.at(index);
    if (node.leaf) {
      contribution.leaf_id = node.source_id;
      contribution.leaf_value = node.leaf_value;
      contribution.contribution = node.leaf_value * tree.weight;
      return contribution;
    }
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
  result.base_score = model_.base_score;
  double sum = model_.base_score;
  double compensation = 0.0;
  for (const auto& tree : model_.trees) {
    if (options.group && tree.group != *options.group) continue;
    auto value = run_tree(tree, row, options.capture_path);
    const double adjusted = value.contribution - compensation;
    const double next = sum + adjusted;
    compensation = (next - sum) - adjusted;
    sum = next;
    result.trees.push_back(std::move(value));
  }
  result.score = sum;
  return result;
}

std::vector<Prediction> Predictor::predict_batch(const std::vector<SparseRow>& rows,
                                                  const PredictOptions& options) const {
  std::vector<Prediction> result; result.reserve(rows.size());
  for (const auto& row : rows) result.push_back(predict(row, options));
  return result;
}

}  // namespace treecaliper

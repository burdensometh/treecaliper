#include "treecaliper/inference.hpp"
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace treecaliper {
namespace {

// View of a single feature value as seen by a split. `present == false` means
// the sparse row had no entry (or the projected slot is unmarked); an explicit
// zero is present with numeric == 0.0.
struct FeatureLookup {
  bool present{false};
  FeatureKind kind{FeatureKind::Numeric};
  double numeric{};
  std::int32_t category{};
};

// Shared decision semantics for the sparse and projected paths. The PathStep
// is filled identically in both, including the global feature_id, so evidence
// is item-for-item comparable.
bool decide(const CompiledNode& node, const FeatureLookup* lookup, PathStep& step) {
  step.node_id = node.source_id;
  step.feature_id = node.feature_id;
  step.split = node.split;
  step.present = lookup != nullptr && lookup->present;
  if (!step.present) return node.missing == MissingDirection::Left;
  if (node.split == SplitKind::NumericLessEqual) {
    if (lookup->kind != FeatureKind::Numeric)
      throw std::invalid_argument("numeric node received categorical value");
    step.numeric = lookup->numeric;
    return lookup->numeric <= node.threshold;
  }
  if (lookup->kind != FeatureKind::Categorical)
    throw std::invalid_argument("categorical node received numeric value");
  step.category = lookup->category;
  return std::binary_search(node.categories.begin(), node.categories.end(), lookup->category);
}

TreeContribution run_tree_sparse(const CompiledTree& tree, const SparseRow& row, bool capture) {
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
    const FeatureValue* value = row.find(node.feature_id);
    FeatureLookup lookup;
    if (value) lookup = {true, value->kind, value->numeric, value->category};
    PathStep step;
    const bool left = decide(node, value ? &lookup : nullptr, step);
    step.went_left = left;
    if (capture) contribution.path.push_back(step);
    index = left ? node.left : node.right;
  }
  throw std::logic_error("compiled tree did not terminate");
}

// Specialized projected traversal: no FeatureLookup temporary and no hash
// lookup. Presence is the slot bitmap; kind is the slot's static dictionary
// kind. The PathStep is still filled with the global feature_id and exactly
// the same fields as the sparse path, keeping evidence item-for-item equal.
TreeContribution run_tree_projected(const CompiledTree& tree, const ProjectedRow& row, bool capture) {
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
    const auto slot = node.feature_slot;
    if (slot == kInvalidSlot || slot >= row.slot_count())
      throw std::logic_error("compiled node references an invalid projection slot");
    PathStep step;
    step.node_id = node.source_id;
    step.feature_id = node.feature_id;
    step.split = node.split;
    bool left;
    if (!row.has(slot)) {
      step.present = false;
      left = node.missing == MissingDirection::Left;
    } else {
      step.present = true;
      if (node.split == SplitKind::NumericLessEqual) {
        if (row.kind(slot) != FeatureKind::Numeric)
          throw std::invalid_argument("numeric node received categorical value");
        const double value = row.numeric_value(slot);
        step.numeric = value;
        left = value <= node.threshold;
      } else {
        if (row.kind(slot) != FeatureKind::Categorical)
          throw std::invalid_argument("categorical node received numeric value");
        const auto value = row.category_value(slot);
        step.category = value;
        left = std::binary_search(node.categories.begin(), node.categories.end(), value);
      }
    }
    step.went_left = left;
    if (capture) contribution.path.push_back(step);
    index = left ? node.left : node.right;
  }
  throw std::logic_error("compiled tree did not terminate");
}

Prediction assemble_prediction(const CompiledModel& model, std::string row_key,
                               const std::vector<TreeContribution>& trees) {
  Prediction result;
  result.row_key = std::move(row_key);
  result.revision = model.revision;
  result.fingerprint = model.fingerprint;
  result.base_score = model.base_score;
  result.trees = trees;
  double sum = model.base_score;
  double compensation = 0.0;
  for (const auto& value : trees) {
    const double adjusted = value.contribution - compensation;
    const double next = sum + adjusted;
    compensation = (next - sum) - adjusted;
    sum = next;
  }
  result.score = sum;
  return result;
}

template <class Row, class Runner>
Prediction predict_impl(const CompiledModel& model, const Row& row, const PredictOptions& options,
                        Runner runner) {
  std::vector<TreeContribution> trees;
  trees.reserve(model.trees.size());
  for (const auto& tree : model.trees) {
    if (options.group && tree.group != *options.group) continue;
    trees.push_back(runner(tree, row, options.capture_path));
  }
  return assemble_prediction(model, row.key(), trees);
}

}  // namespace

Predictor::Predictor(CompiledModel model) : model_(std::move(model)) {}

Prediction Predictor::predict(const SparseRow& row, const PredictOptions& options) const {
  return predict_impl(model_, row, options,
                      [](const CompiledTree& tree, const SparseRow& r, bool capture) {
                        return run_tree_sparse(tree, r, capture);
                      });
}

std::vector<Prediction> Predictor::predict_batch(const std::vector<SparseRow>& rows,
                                                 const PredictOptions& options) const {
  std::vector<Prediction> result;
  result.reserve(rows.size());
  for (const auto& row : rows) result.push_back(predict(row, options));
  return result;
}

Prediction Predictor::predict_projected(const ProjectedRow& row, const PredictOptions& options) const {
  require_layout(row, model_.projection);
  return predict_impl(model_, row, options,
                      [](const CompiledTree& tree, const ProjectedRow& r, bool capture) {
                        return run_tree_projected(tree, r, capture);
                      });
}

std::vector<Prediction> Predictor::predict_batch_projected(const std::vector<ProjectedRow>& rows,
                                                           const PredictOptions& options) const {
  std::vector<Prediction> result;
  result.reserve(rows.size());
  for (const auto& row : rows) result.push_back(predict_projected(row, options));
  return result;
}

}  // namespace treecaliper

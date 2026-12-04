#include "treecaliper/inference.hpp"
#include "treecaliper/bounds.hpp"
#include <algorithm>
#include <cmath>
#include <iomanip>
#include <limits>
#include <sstream>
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

namespace {

std::string format_proof(double value) {
  std::ostringstream out;
  out << std::setprecision(17) << value;
  return out.str();
}

}  // namespace

ClassificationResult Predictor::classify(const SparseRow& row, const EarlyStopOptions& options) const {
  if (!std::isfinite(options.threshold)) throw std::invalid_argument("classification threshold must be finite");
  // Select the suffix table matching the requested filter.  Tables are built
  // at compile time from the same per-tree conservative bounds, so trees
  // excluded by the group filter contribute nothing to the remaining budget.
  const std::vector<ContributionBounds>* suffix = &model_.full_suffix_bounds;
  if (options.group) {
    const auto found = model_.group_suffix_bounds.find(*options.group);
    if (found == model_.group_suffix_bounds.end())
      throw std::invalid_argument("unknown tree group " + *options.group);
    suffix = &found->second;
  }

  ClassificationResult result;
  result.row_key = row.key();
  result.revision = model_.revision;
  result.fingerprint = model_.fingerprint;
  result.base_score = model_.base_score;
  result.threshold = options.threshold;

  // The prefix accumulation is the same Kahan loop used by predict(), so the
  // evaluated prefix is bit-for-bit the same computation a full run does.
  double sum = model_.base_score;
  double compensation = 0.0;
  std::uint32_t evaluated = 0;
  std::uint32_t skipped = 0;
  for (std::size_t i = 0; i < model_.trees.size(); ++i) {
    const auto& tree = model_.trees[i];
    if (options.group && tree.group != *options.group) { ++skipped; continue; }

    // Decide using the bounds of the trees remaining *before* this one runs.
    // Strict comparisons only: a bound equal to the threshold means an
    // achievable score on the boundary, whose label is not yet settled, so
    // the loop must continue.
    const auto& remaining = (*suffix)[i];
    const auto worst = shift_bounds(remaining, static_cast<long double>(sum));
    if (worst.min_contribution > options.threshold || worst.max_contribution < options.threshold) {
      const bool positive = worst.min_contribution > options.threshold;
      result.label = positive ? BinaryLabel::Positive : BinaryLabel::Negative;
      result.score = sum;
      result.proof = {
          options.threshold, evaluated, skipped, sum,
          remaining.min_contribution, remaining.max_contribution,
          worst.min_contribution, worst.max_contribution, true,
          positive ? "positive-decided" : "negative-decided",
          (positive ? "worst-case lower bound " : "worst-case upper bound ") +
              format_proof(positive ? worst.min_contribution : worst.max_contribution) +
              (positive ? " > " : " < ") + "threshold " + format_proof(options.threshold) +
              "; every achievable full score stays on this side of the boundary"};
      return result;
    }

    auto value = run_tree(tree, row, options.capture_path);
    const double adjusted = value.contribution - compensation;
    const double next = sum + adjusted;
    compensation = (next - sum) - adjusted;
    sum = next;
    result.trees.push_back(std::move(value));
    ++evaluated;
  }

  // Every eligible tree ran: the exact score decides, with equality mapping
  // to the negative label (positive requires score strictly above).
  const bool positive = sum > options.threshold;
  result.label = positive ? BinaryLabel::Positive : BinaryLabel::Negative;
  result.score = sum;
  const auto& zero = suffix->back();
  result.proof = {
      options.threshold, evaluated, skipped, sum,
      zero.min_contribution, zero.max_contribution, sum, sum, false, "exhausted",
      "all " + std::to_string(evaluated) + " eligible tree(s) evaluated; final score " +
          format_proof(sum) + (positive ? " > " : " <= ") + "threshold " + format_proof(options.threshold)};
  return result;
}

std::vector<ClassificationResult> Predictor::classify_batch(const std::vector<SparseRow>& rows,
                                                             const EarlyStopOptions& options) const {
  std::vector<ClassificationResult> result; result.reserve(rows.size());
  for (const auto& row : rows) result.push_back(classify(row, options));
  return result;
}

}  // namespace treecaliper

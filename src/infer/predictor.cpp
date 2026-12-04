#include "treecaliper/inference.hpp"
#include "thread_pool.hpp"
#include <algorithm>
#include <atomic>
#include <cmath>
#include <exception>
#include <future>
#include <numeric>
#include <stdexcept>
#include <utility>

namespace treecaliper {
namespace {

// Below this many selected trees the parallel machinery costs more than the
// tree evaluation it saves; such calls stay on the serial path. An explicit
// PredictOptions::worker_threads > 1 bypasses the threshold so callers (and
// deterministic multi-thread checks) can force the parallel path on any model.
constexpr std::size_t kParallelMinTrees = 16;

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

Predictor::Predictor(CompiledModel model, std::size_t worker_threads)
    : model_(std::move(model)), default_workers_(worker_threads) {}

Prediction Predictor::predict(const SparseRow& row, const PredictOptions& options) const {
  Prediction result;
  result.row_key = row.key(); result.revision = model_.revision; result.fingerprint = model_.fingerprint;
  result.base_score = model_.base_score;

  // Deterministic output order: the selected trees are the model's trees in
  // their stored order, with group filtering applied by a stable scan. Every
  // worker writes its own slot; nothing here depends on completion order.
  std::vector<std::size_t> order;
  order.reserve(model_.trees.size());
  for (std::size_t i = 0; i < model_.trees.size(); ++i) {
    if (!options.group || model_.trees[i].group == *options.group) order.push_back(i);
  }
  const std::size_t tree_count = order.size();
  result.trees.resize(tree_count);

  const std::size_t requested = options.worker_threads;
  const bool explicit_parallel = requested >= 2;
  std::size_t resolved = requested;
  if (resolved == 0) resolved = default_workers_;
  if (resolved == 0) resolved = detail::environment_workers();
  const std::size_t workers =
      tree_count == 0 ? 1 : detail::clamp_workers(resolved, tree_count);
  const bool use_parallel = tree_count > 0 && workers >= 2 &&
                            (explicit_parallel || tree_count >= kParallelMinTrees);

  if (!use_parallel) {
    for (std::size_t slot = 0; slot < tree_count; ++slot)
      result.trees[slot] = run_tree(model_.trees[order[slot]], row, options.capture_path);
  } else {
    // Dynamic parallel-for over the ordered slots: `workers` worker jobs pull
    // the next slot from an atomic cursor, so heterogeneous tree costs balance
    // themselves instead of leaving one chunk with all the deep trees. Every
    // slot is written by exactly one job into its own vector element; the
    // packaged tasks capture any throwing tree evaluator and the drain below
    // rethrows the first failure, so an anomalous tree fails the whole row
    // instead of producing a partial Prediction.
    auto& pool = detail::process_pool();
    std::atomic<std::size_t> next_slot{0};
    std::vector<std::future<void>> futures;
    futures.reserve(workers);
    for (std::size_t worker = 0; worker < workers; ++worker) {
      futures.push_back(pool.submit([&]() {
        for (;;) {
          const std::size_t slot = next_slot.fetch_add(1, std::memory_order_relaxed);
          if (slot >= tree_count) break;
          result.trees[slot] = run_tree(model_.trees[order[slot]], row, options.capture_path);
        }
      }));
    }
    std::exception_ptr failure;
    for (std::future<void>& future : futures) {
      try {
        future.get();
      } catch (...) {
        if (!failure) failure = std::current_exception();
      }
    }
    if (failure) std::rethrow_exception(failure);
  }

  // Fixed-order reduction. This is the same ordered long-double accumulation
  // the structurally independent ReferenceEvaluator performs, so the total is
  // bit-stable across worker counts and completion orders and agrees with the
  // sequential reference even when large leaf scores cancel.
  long double total = static_cast<long double>(result.base_score);
  for (const TreeContribution& contribution : result.trees)
    total += static_cast<long double>(contribution.contribution);
  result.score = static_cast<double>(total);
  return result;
}

std::vector<Prediction> Predictor::predict_batch(const std::vector<SparseRow>& rows,
                                                  const PredictOptions& options) const {
  std::vector<Prediction> result; result.reserve(rows.size());
  for (const auto& row : rows) result.push_back(predict(row, options));
  return result;
}

}  // namespace treecaliper

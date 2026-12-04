#pragma once
#include "treecaliper/compiled.hpp"
#include "treecaliper/feature.hpp"
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace treecaliper {

struct PathStep {
  std::uint32_t node_id{};
  std::uint32_t feature_id{};
  SplitKind split{SplitKind::NumericLessEqual};
  bool present{false};
  double numeric{};
  std::int32_t category{};
  bool went_left{false};
};

struct TreeContribution {
  std::string tree;
  std::string group;
  std::vector<std::uint32_t> dimensions;
  // The full leaf vector and per-dimension contribution, indexed by the
  // model's declared target order. Dimensions the tree does not own are
  // neutral (leaf 0, contribution 0) so callers can slice by index.
  std::vector<double> leaf_values;
  std::vector<double> contributions;
  double weight{};
  std::uint32_t leaf_id{};
  std::vector<PathStep> path;
};

struct Prediction {
  std::string row_key;
  std::string revision;
  std::string fingerprint;
  std::vector<std::string> targets;
  std::vector<double> base_scores;
  // Per-dimension totals in declared target order; the scalar legacy view of
  // each is also available through score()/score(dimension).
  std::vector<double> scores;
  std::vector<TreeContribution> trees;
  // Scalar view: returns the total for dimension 0 (the legacy score).
  double score() const { return scores.empty() ? 0.0 : scores.front(); }
  double score(std::size_t dimension) const { return scores.at(dimension); }
  double base_score() const { return base_scores.empty() ? 0.0 : base_scores.front(); }
  std::size_t dimensions() const noexcept { return scores.empty() ? 1 : scores.size(); }
  bool scalar() const noexcept { return targets.empty(); }
};

struct PredictOptions {
  bool capture_path{true};
  std::optional<std::string> group;
};

class Predictor {
 public:
  explicit Predictor(CompiledModel model);
  const CompiledModel& model() const noexcept { return model_; }
  Prediction predict(const SparseRow& row, const PredictOptions& options = {}) const;
  std::vector<Prediction> predict_batch(const std::vector<SparseRow>& rows,
                                        const PredictOptions& options = {}) const;
 private:
  CompiledModel model_;
};

}  // namespace treecaliper


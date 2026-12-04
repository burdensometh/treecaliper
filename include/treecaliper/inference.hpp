#pragma once
#include "treecaliper/compiled.hpp"
#include "treecaliper/feature.hpp"
#include "treecaliper/projection.hpp"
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
  double leaf_value{};
  double weight{};
  double contribution{};
  std::uint32_t leaf_id{};
  std::vector<PathStep> path;
};

struct Prediction {
  std::string row_key;
  std::string revision;
  std::string fingerprint;
  double base_score{};
  double score{};
  std::vector<TreeContribution> trees;
};

struct PredictOptions {
  bool capture_path{true};
  std::optional<std::string> group;
};

class Predictor {
 public:
  explicit Predictor(CompiledModel model);
  const CompiledModel& model() const noexcept { return model_; }
  // Sparse path: every split hashes into the row's unordered_map.
  Prediction predict(const SparseRow& row, const PredictOptions& options = {}) const;
  std::vector<Prediction> predict_batch(const std::vector<SparseRow>& rows,
                                        const PredictOptions& options = {}) const;
  // Projected path: the row was converted once into the model's dense layout,
  // so every split resolves by direct slot index. Layout generation and token
  // are validated before execution.
  Prediction predict_projected(const ProjectedRow& row,
                               const PredictOptions& options = {}) const;
  std::vector<Prediction> predict_batch_projected(const std::vector<ProjectedRow>& rows,
                                                  const PredictOptions& options = {}) const;
 private:
  CompiledModel model_;
};

}  // namespace treecaliper


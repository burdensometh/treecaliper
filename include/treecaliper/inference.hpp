#pragma once
#include "treecaliper/compiled.hpp"
#include "treecaliper/feature.hpp"
#include <cstddef>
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
  // Number of worker threads used to evaluate the ensemble's trees in
  // parallel. 0 selects the predictor default, then the
  // TREECALIPER_WORKERS / TREECALIPER_THREADS / OMP_NUM_THREADS environment
  // variables, then hardware concurrency. A value of 1 forces serial
  // evaluation. Results are always assembled in model order and reduced in a
  // fixed order, so this setting never changes the score, contribution order
  // or evidence bytes.
  std::size_t worker_threads{0};
};

class Predictor {
 public:
  // worker_threads is the default parallelism for predictions made with
  // PredictOptions::worker_threads == 0 (0 = environment/hardware auto).
  explicit Predictor(CompiledModel model, std::size_t worker_threads = 0);
  const CompiledModel& model() const noexcept { return model_; }
  Prediction predict(const SparseRow& row, const PredictOptions& options = {}) const;
  std::vector<Prediction> predict_batch(const std::vector<SparseRow>& rows,
                                        const PredictOptions& options = {}) const;
 private:
  CompiledModel model_;
  std::size_t default_workers_{0};
};

}  // namespace treecaliper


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

// Binary decision rule: positive iff score is strictly above the threshold.
// A score equal to the threshold is the negative label and, when it can only
// be reached through remaining trees, forces evaluation to continue.
enum class BinaryLabel : std::int8_t { Negative = 0, Positive = 1 };

struct EarlyStopOptions {
  double threshold{};
  std::optional<std::string> group;
  // Path evidence is only needed for full explanations; default off keeps
  // the early-stop path as cheap as the batch scorer.
  bool capture_path{false};
};

// Self-contained justification of an early-stop (or exhaustive) decision.
// Every numeric field is derived from the compile-time conservative bounds
// plus contributions actually evaluated, so the proof can be replayed
// without rerunning the trees.
struct EarlyStopProof {
  double threshold{};
  // Contributions evaluated so far (identical to the first evaluated_count
  // entries of a full run), and the partial score they produce.
  std::uint32_t evaluated_count{};
  std::uint32_t skipped_count{};
  double partial_score{};
  // Conservative interval bracketing the total contribution of the trees
  // not yet evaluated (group filtering already applied).
  double remaining_lower{};
  double remaining_upper{};
  // Worst-case totals: partial score plus the remaining interval.  The true
  // full score is guaranteed to lie within [worst_lower, worst_upper].
  double worst_lower{};
  double worst_upper{};
  bool stopped_early{false};
  // "positive-decided" : worst_lower > threshold, label must be positive
  // "negative-decided" : worst_upper < threshold, label must be negative
  // "exhausted"        : every tree ran; the score decides directly
  std::string decision;
  // Human-readable statement of the interval argument, including equality.
  std::string rationale;
};

struct ClassificationResult {
  std::string row_key;
  std::string revision;
  std::string fingerprint;
  double base_score{};
  double threshold{};
  BinaryLabel label{BinaryLabel::Negative};
  // Score of the evaluated prefix when stopping early, otherwise the exact
  // full score.  The full-score path (Predictor::predict) is unchanged.
  double score{};
  EarlyStopProof proof;
  // Only the trees actually evaluated; their contributions match a full run
  // one-for-one because prefix order and summation are identical.
  std::vector<TreeContribution> trees;
};

class Predictor {
 public:
  explicit Predictor(CompiledModel model);
  const CompiledModel& model() const noexcept { return model_; }
  Prediction predict(const SparseRow& row, const PredictOptions& options = {}) const;
  std::vector<Prediction> predict_batch(const std::vector<SparseRow>& rows,
                                        const PredictOptions& options = {}) const;
  // Binary classification with proven early stopping.  Trees are evaluated
  // in model order; after each tree the compile-time suffix bounds are added
  // to the accumulated score.  Stopping is allowed only while the whole
  // worst-case interval stays strictly on one side of the threshold.  An
  // interval touching the threshold (either bound equals it) never stops.
  ClassificationResult classify(const SparseRow& row, const EarlyStopOptions& options) const;
  std::vector<ClassificationResult> classify_batch(const std::vector<SparseRow>& rows,
                                                   const EarlyStopOptions& options) const;
 private:
  CompiledModel model_;
};

}  // namespace treecaliper


#include "treecaliper/evidence.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <ostream>
#include <sstream>

namespace treecaliper {
namespace {

std::string hash_text(std::string_view text) {
  std::uint64_t hash = 1469598103934665603ULL;
  for (const unsigned char byte : text) { hash ^= byte; hash *= 1099511628211ULL; }
  std::ostringstream out; out << std::hex << std::setfill('0') << std::setw(16) << hash; return out.str();
}

bool close(double left, double right) { return std::abs(left - right) <= 1e-12 * std::max({1.0, std::abs(left), std::abs(right)}); }

std::string join_names(const std::vector<std::string>& values) {
  std::ostringstream out;
  for (std::size_t i = 0; i < values.size(); ++i) { if (i) out << ','; out << values[i]; }
  return out.str();
}

std::string join_values(const std::vector<double>& values) {
  std::ostringstream out;
  out << std::setprecision(17);
  for (std::size_t i = 0; i < values.size(); ++i) { if (i) out << ','; out << values[i]; }
  return out.str();
}

}  // namespace

std::string canonical_evidence(const PathEvidence& evidence, bool include_digest) {
  std::ostringstream out;
  out << "EVIDENCE " << evidence.version << '\n' << "ROW " << evidence.row_key << '\n'
      << "MODEL " << evidence.model_fingerprint << '\n' << "REVISION " << evidence.revision << '\n';
  if (evidence.version >= 3) {
    out << "TARGETS " << join_names(evidence.targets) << '\n'
        << "BASE " << join_values(evidence.base_scores) << '\n'
        << "SCORES " << join_values(evidence.scores) << '\n';
  } else {
    out << "SCORE " << std::setprecision(17) << (evidence.scores.empty() ? 0.0 : evidence.scores.front()) << '\n';
  }
  for (const auto& tree : evidence.trees) {
    out << "TREE " << tree.tree << ' ' << tree.group << ' ' << tree.leaf_id << ' '
        << std::setprecision(17) << join_values(tree.leaf_values) << ' ' << tree.weight << ' '
        << join_values(tree.contributions) << '\n';
    for (const auto& step : tree.path)
      out << "STEP " << step.node_id << ' ' << step.feature_id << ' ' << to_string(step.split) << ' '
          << (step.present ? 1 : 0) << ' ' << std::setprecision(17) << step.numeric << ' '
          << step.category << ' ' << (step.went_left ? 'L' : 'R') << '\n';
  }
  if (include_digest) out << "DIGEST " << evidence.digest << '\n';
  return out.str();
}

PathEvidence make_evidence(const Prediction& prediction) {
  PathEvidence evidence;
  evidence.version = prediction.scalar() ? 2 : 3;
  evidence.row_key = prediction.row_key; evidence.model_fingerprint = prediction.fingerprint;
  evidence.revision = prediction.revision;
  evidence.targets = prediction.targets;
  evidence.base_scores = prediction.base_scores;
  evidence.scores = prediction.scores;
  evidence.trees = prediction.trees;
  evidence.digest = "fnv1a64:" + hash_text(canonical_evidence(evidence));
  return evidence;
}

Verification verify_evidence(const Predictor& predictor, const SparseRow& row, const PathEvidence& evidence) {
  if (evidence.version != 2 && evidence.version != 3)
    return {false, "unsupported-version", "only evidence versions 2 and 3 are accepted"};
  if (evidence.model_fingerprint != predictor.model().fingerprint) return {false, "model-mismatch", "evidence belongs to another model"};
  if (evidence.row_key != row.key()) return {false, "row-mismatch", "evidence row identity differs"};
  // Shape is structural: a scalar payload can never describe a vector model
  // and vice versa, so reject it before trusting the digest.
  const bool scalar_model = predictor.model().targets.empty();
  if ((evidence.version == 2) != scalar_model)
    return {false, "shape-mismatch", "evidence dimension shape does not match the model"};
  if (evidence.digest != "fnv1a64:" + hash_text(canonical_evidence(evidence))) return {false, "digest-mismatch", "evidence payload was changed"};
  const auto expected = predictor.predict(row, PredictOptions{true, std::nullopt});
  if (evidence.scores.size() != expected.scores.size())
    return {false, "dimension-mismatch", "declared dimension count differs from execution"};
  for (std::size_t dimension = 0; dimension < expected.scores.size(); ++dimension)
    if (!close(expected.scores[dimension], evidence.scores[dimension]))
      return {false, "score-mismatch", "declared total differs from execution at dimension " + std::to_string(dimension)};
  if (!scalar_model && evidence.targets != predictor.model().targets)
    return {false, "target-mismatch", "declared target names or order differ"};
  if (expected.trees.size() != evidence.trees.size()) return {false, "tree-count-mismatch", "tree contribution count differs"};
  for (std::size_t i = 0; i < expected.trees.size(); ++i) {
    const auto& a = expected.trees[i]; const auto& b = evidence.trees[i];
    if (a.tree != b.tree) return {false, "tree-mismatch", "tree identity differs at index " + std::to_string(i)};
    if (a.leaf_id != b.leaf_id) return {false, "tree-mismatch", "leaf outcome differs at index " + std::to_string(i)};
    if (a.contributions.size() != b.contributions.size())
      return {false, "tree-shape-mismatch", "contribution vector length differs at index " + std::to_string(i)};
    for (std::size_t dimension = 0; dimension < a.contributions.size(); ++dimension)
      if (!close(a.contributions[dimension], b.contributions[dimension]))
        return {false, "tree-mismatch", "tree contribution differs at index " + std::to_string(i)};
    if (a.path.size() != b.path.size()) return {false, "path-length-mismatch", "path length differs"};
    for (std::size_t j = 0; j < a.path.size(); ++j) {
      const auto& x = a.path[j]; const auto& y = b.path[j];
      if (x.node_id != y.node_id || x.feature_id != y.feature_id || x.present != y.present || x.went_left != y.went_left)
        return {false, "path-mismatch", "path decision differs at tree " + std::to_string(i)};
    }
  }
  return {true, "ok", "evidence matches independent execution of the compiled plan"};
}

void write_evidence(const PathEvidence& evidence, std::ostream& output) { output << canonical_evidence(evidence, true); }

}  // namespace treecaliper

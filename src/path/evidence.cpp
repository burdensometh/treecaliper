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

}  // namespace

std::string canonical_evidence(const PathEvidence& evidence, bool include_digest) {
  std::ostringstream out;
  out << "EVIDENCE " << evidence.version << '\n' << "ROW " << evidence.row_key << '\n'
      << "MODEL " << evidence.model_fingerprint << '\n' << "REVISION " << evidence.revision << '\n'
      << "SCORE " << std::setprecision(17) << evidence.score << '\n';
  for (const auto& tree : evidence.trees) {
    out << "TREE " << tree.tree << ' ' << tree.group << ' ' << tree.leaf_id << ' '
        << std::setprecision(17) << tree.leaf_value << ' ' << tree.weight << ' ' << tree.contribution << '\n';
    for (const auto& step : tree.path) {
      out << "STEP " << step.node_id << ' ' << step.feature_id << ' ' << to_string(step.split) << ' '
          << (step.present ? 1 : 0) << ' ' << std::setprecision(17) << step.numeric << ' '
          << step.category << ' ' << (step.went_left ? 'L' : 'R');
      // Label identity is evidence: a label and a raw code that resolve to the
      // same category are different inputs and must not share a digest.
      if (!step.category_label.empty()) out << " LABEL " << step.category_label;
      if (step.unknown) out << " UNKNOWN";
      out << '\n';
    }
  }
  if (include_digest) out << "DIGEST " << evidence.digest << '\n';
  return out.str();
}

PathEvidence make_evidence(const Prediction& prediction) {
  PathEvidence evidence;
  evidence.row_key = prediction.row_key; evidence.model_fingerprint = prediction.fingerprint;
  evidence.revision = prediction.revision; evidence.score = prediction.score; evidence.trees = prediction.trees;
  evidence.digest = "fnv1a64:" + hash_text(canonical_evidence(evidence));
  return evidence;
}

Verification verify_evidence(const Predictor& predictor, const SparseRow& row, const PathEvidence& evidence) {
  if (evidence.version != 2) return {false, "unsupported-version", "only evidence version 2 is accepted"};
  if (evidence.model_fingerprint != predictor.model().fingerprint) return {false, "model-mismatch", "evidence belongs to another model"};
  if (evidence.row_key != row.key()) return {false, "row-mismatch", "evidence row identity differs"};
  if (evidence.digest != "fnv1a64:" + hash_text(canonical_evidence(evidence))) return {false, "digest-mismatch", "evidence payload was changed"};
  const auto expected = predictor.predict(row, PredictOptions{true, std::nullopt});
  if (!close(expected.score, evidence.score)) return {false, "score-mismatch", "declared total differs from execution"};
  if (expected.trees.size() != evidence.trees.size()) return {false, "tree-count-mismatch", "tree contribution count differs"};
  for (std::size_t i = 0; i < expected.trees.size(); ++i) {
    const auto& a = expected.trees[i]; const auto& b = evidence.trees[i];
    if (a.tree != b.tree || a.leaf_id != b.leaf_id || !close(a.contribution, b.contribution))
      return {false, "tree-mismatch", "tree outcome differs at index " + std::to_string(i)};
    if (a.path.size() != b.path.size()) return {false, "path-length-mismatch", "path length differs"};
    for (std::size_t j = 0; j < a.path.size(); ++j) {
      const auto& x = a.path[j]; const auto& y = b.path[j];
      if (x.node_id != y.node_id || x.feature_id != y.feature_id || x.present != y.present || x.went_left != y.went_left)
        return {false, "path-mismatch", "path decision differs at tree " + std::to_string(i)};
      // A mismatch in categorical identity means the recorded route was
      // reached by a different kind of input (label vs code, or unknown vs
      // missing) even if the leaf happened to coincide.
      if (x.unknown != y.unknown || x.category_label != y.category_label)
        return {false, "identity-mismatch", "path input identity differs at tree " + std::to_string(i)};
    }
  }
  return {true, "ok", "evidence matches independent execution of the compiled plan"};
}

void write_evidence(const PathEvidence& evidence, std::ostream& output) { output << canonical_evidence(evidence, true); }

}  // namespace treecaliper

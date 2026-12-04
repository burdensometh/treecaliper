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

std::string to_string(AssuranceLevel level) {
  return level == AssuranceLevel::FullReplay ? "full-replay" : "structure-only";
}

std::string canonical_evidence(const PathEvidence& evidence, bool include_digest) {
  std::ostringstream out;
  out << "EVIDENCE " << evidence.version << '\n' << "ROW " << evidence.row_key << '\n'
      << "MODEL " << evidence.model_fingerprint << '\n' << "REVISION " << evidence.revision << '\n'
      << "SCORE " << std::setprecision(17) << evidence.score << '\n';
  for (const auto& tree : evidence.trees) {
    out << "TREE " << tree.tree << ' ' << tree.group << ' ' << tree.leaf_id << ' '
        << std::setprecision(17) << tree.leaf_value << ' ' << tree.weight << ' ' << tree.contribution << '\n';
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
    }
  }
  return {true, "ok", "evidence matches independent execution of the compiled plan"};
}

void write_evidence(const PathEvidence& evidence, std::ostream& output) { output << canonical_evidence(evidence, true); }

std::string canonical_predicate_evidence(const PredicateEvidence& evidence, bool include_digest) {
  std::ostringstream out;
  out << "PREDICATE-EVIDENCE " << evidence.version << '\n' << "ROW " << evidence.row_key << '\n'
      << "MODEL " << evidence.model_fingerprint << '\n' << "REVISION " << evidence.revision << '\n'
      << "SCORE " << std::setprecision(17) << evidence.score << '\n';
  for (const auto& tree : evidence.trees) {
    out << "TREE " << tree.tree << ' ' << tree.group << ' ' << tree.leaf_id << ' '
        << std::setprecision(17) << tree.leaf_value << ' ' << tree.weight << ' ' << tree.contribution << '\n';
    for (const auto& step : tree.path)
      out << "PSTEP " << step.node_id << ' ' << step.feature_id << ' ' << to_string(step.split) << ' '
          << (step.present ? 1 : 0) << ' ' << (step.outcome ? 1 : 0) << ' ' << (step.went_left ? 'L' : 'R') << '\n';
  }
  if (include_digest) out << "DIGEST " << evidence.digest << '\n';
  return out.str();
}

PredicateEvidence make_predicate_evidence(const Prediction& prediction) {
  PredicateEvidence evidence;
  evidence.row_key = prediction.row_key; evidence.model_fingerprint = prediction.fingerprint;
  evidence.revision = prediction.revision; evidence.score = prediction.score;
  for (const auto& tree : prediction.trees) {
    PredicateTree disclosed;
    disclosed.tree = tree.tree; disclosed.group = tree.group; disclosed.leaf_id = tree.leaf_id;
    disclosed.leaf_value = tree.leaf_value; disclosed.weight = tree.weight; disclosed.contribution = tree.contribution;
    for (const auto& step : tree.path) {
      PredicateStep minimal;
      minimal.node_id = step.node_id; minimal.feature_id = step.feature_id; minimal.split = step.split;
      minimal.present = step.present; minimal.went_left = step.went_left;
      // A present feature routes by its predicate outcome, so the recorded
      // direction is exactly the comparison or membership conclusion. An
      // absent feature evaluates no predicate and keeps outcome false, which
      // keeps missing distinct from an explicit zero.
      minimal.outcome = step.present && step.went_left;
      disclosed.path.push_back(minimal);
    }
    evidence.trees.push_back(std::move(disclosed));
  }
  evidence.digest = "fnv1a64:" + hash_text(canonical_predicate_evidence(evidence));
  return evidence;
}

Verification verify_predicate_evidence(const Predictor& predictor, const SparseRow& row,
                                       const PredicateEvidence& evidence) {
  constexpr AssuranceLevel level = AssuranceLevel::FullReplay;
  if (evidence.version != 2) return {false, "unsupported-version", "only evidence version 2 is accepted", level};
  if (evidence.model_fingerprint != predictor.model().fingerprint) return {false, "model-mismatch", "evidence belongs to another model", level};
  if (evidence.row_key != row.key()) return {false, "row-mismatch", "evidence row identity differs", level};
  if (evidence.digest != "fnv1a64:" + hash_text(canonical_predicate_evidence(evidence))) return {false, "digest-mismatch", "evidence payload was changed", level};
  const auto expected = make_predicate_evidence(predictor.predict(row, PredictOptions{true, std::nullopt}));
  if (!close(expected.score, evidence.score)) return {false, "score-mismatch", "declared total differs from execution", level};
  if (expected.trees.size() != evidence.trees.size()) return {false, "tree-count-mismatch", "tree contribution count differs", level};
  for (std::size_t i = 0; i < expected.trees.size(); ++i) {
    const auto& a = expected.trees[i]; const auto& b = evidence.trees[i];
    if (a.tree != b.tree || a.group != b.group || a.leaf_id != b.leaf_id || !close(a.leaf_value, b.leaf_value) ||
        !close(a.weight, b.weight) || !close(a.contribution, b.contribution))
      return {false, "tree-mismatch", "tree outcome differs at index " + std::to_string(i), level};
    if (a.path.size() != b.path.size()) return {false, "path-length-mismatch", "path length differs", level};
    for (std::size_t j = 0; j < a.path.size(); ++j) {
      const auto& x = a.path[j]; const auto& y = b.path[j];
      if (x.node_id != y.node_id || x.feature_id != y.feature_id || x.split != y.split || x.present != y.present ||
          x.outcome != y.outcome || x.went_left != y.went_left)
        return {false, "path-mismatch", "path decision differs at tree " + std::to_string(i), level};
    }
  }
  return {true, "ok", "predicate evidence matches independent execution of the compiled plan", level};
}

Verification verify_predicate_evidence_structure(const Predictor& predictor, const PredicateEvidence& evidence) {
  constexpr AssuranceLevel level = AssuranceLevel::StructureOnly;
  if (evidence.version != 2) return {false, "unsupported-version", "only evidence version 2 is accepted", level};
  if (evidence.model_fingerprint != predictor.model().fingerprint) return {false, "model-mismatch", "evidence belongs to another model", level};
  if (evidence.digest != "fnv1a64:" + hash_text(canonical_predicate_evidence(evidence))) return {false, "digest-mismatch", "evidence payload was changed", level};
  const auto& model = predictor.model();
  if (evidence.trees.size() != model.trees.size()) return {false, "tree-count-mismatch", "tree count differs from the model", level};
  double sum = model.base_score;
  double compensation = 0.0;
  for (std::size_t i = 0; i < evidence.trees.size(); ++i) {
    const auto& declared = evidence.trees[i];
    const auto& tree = model.trees[i];
    if (declared.tree != tree.name || declared.group != tree.group || !close(declared.weight, tree.weight))
      return {false, "tree-mismatch", "tree order or identity differs at index " + std::to_string(i), level};
    if (!close(declared.contribution, declared.leaf_value * declared.weight))
      return {false, "contribution-mismatch", "contribution is not leaf value times weight at tree " + std::to_string(i), level};
    std::uint32_t index = 0;
    for (const auto& step : declared.path) {
      const auto& node = tree.nodes.at(index);
      if (node.leaf) return {false, "path-mismatch", "path continues past a leaf in tree " + std::to_string(i), level};
      if (step.node_id != node.source_id || step.feature_id != node.feature_id || step.split != node.split)
        return {false, "node-order-mismatch", "step does not match the model node in tree " + std::to_string(i), level};
      if (step.present) {
        if (step.went_left != step.outcome)
          return {false, "predicate-inconsistent", "a present feature must route by its predicate outcome in tree " + std::to_string(i), level};
      } else {
        if (step.outcome)
          return {false, "predicate-inconsistent", "an absent feature cannot claim a predicate outcome in tree " + std::to_string(i), level};
        if (step.went_left != (node.missing == MissingDirection::Left))
          return {false, "missing-direction-mismatch", "an absent feature must follow the node missing direction in tree " + std::to_string(i), level};
      }
      index = step.went_left ? node.left : node.right;
    }
    const auto& leaf = tree.nodes.at(index);
    if (!leaf.leaf) return {false, "path-mismatch", "path does not reach a leaf in tree " + std::to_string(i), level};
    if (leaf.source_id != declared.leaf_id || !close(leaf.leaf_value, declared.leaf_value))
      return {false, "leaf-mismatch", "declared leaf differs from the model leaf in tree " + std::to_string(i), level};
    const double adjusted = declared.contribution - compensation;
    const double next = sum + adjusted;
    compensation = (next - sum) - adjusted;
    sum = next;
  }
  if (!close(sum, evidence.score)) return {false, "score-mismatch", "declared total differs from the contribution summary", level};
  return {true, "ok", "structure and score summary verified without the original row; predicate outcomes were not re-executed", level};
}

void write_predicate_evidence(const PredicateEvidence& evidence, std::ostream& output) { output << canonical_predicate_evidence(evidence, true); }

}  // namespace treecaliper

#pragma once
#include "treecaliper/inference.hpp"
#include <iosfwd>
#include <string>
#include <vector>

namespace treecaliper {

struct PathEvidence {
  std::uint32_t version{2};
  std::string row_key;
  std::string model_fingerprint;
  std::string revision;
  double score{};
  std::vector<TreeContribution> trees;
  std::string digest;
};

enum class AssuranceLevel { StructureOnly, FullReplay };
std::string to_string(AssuranceLevel level);

struct Verification {
  bool valid{false};
  std::string code;
  std::string detail;
  AssuranceLevel level{AssuranceLevel::FullReplay};
};

PathEvidence make_evidence(const Prediction& prediction);
std::string canonical_evidence(const PathEvidence& evidence, bool include_digest = false);
Verification verify_evidence(const Predictor& predictor, const SparseRow& row,
                             const PathEvidence& evidence);
void write_evidence(const PathEvidence& evidence, std::ostream& output);

// Predicate-level minimal disclosure. Each step records only feature existence,
// the predicate outcome (the <= comparison result or the set-membership
// conclusion) and the routing direction; raw feature values and category codes
// never appear. The document still binds the model fingerprint, row identity,
// node order, leaves and contributions into the digest.
struct PredicateStep {
  std::uint32_t node_id{};
  std::uint32_t feature_id{};
  SplitKind split{SplitKind::NumericLessEqual};
  bool present{false};     // feature existence; an explicit zero stays present
  bool outcome{false};     // predicate result when present; always false when absent
  bool went_left{false};   // routing actually taken
};

struct PredicateTree {
  std::string tree;
  std::string group;
  std::uint32_t leaf_id{};
  double leaf_value{};
  double weight{};
  double contribution{};
  std::vector<PredicateStep> path;
};

struct PredicateEvidence {
  std::uint32_t version{2};
  std::string row_key;
  std::string model_fingerprint;
  std::string revision;
  double score{};
  std::vector<PredicateTree> trees;
  std::string digest;
};

PredicateEvidence make_predicate_evidence(const Prediction& prediction);
std::string canonical_predicate_evidence(const PredicateEvidence& evidence, bool include_digest = false);
// Full replay: the verifier holds the original row and re-executes the plan.
Verification verify_predicate_evidence(const Predictor& predictor, const SparseRow& row,
                                       const PredicateEvidence& evidence);
// Structure-only: no row is needed. Checks integrity, tree and node order,
// routing rules and the score summary, but cannot re-execute predicate outcomes.
Verification verify_predicate_evidence_structure(const Predictor& predictor,
                                                 const PredicateEvidence& evidence);
void write_predicate_evidence(const PredicateEvidence& evidence, std::ostream& output);

}  // namespace treecaliper

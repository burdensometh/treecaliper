#pragma once
#include "treecaliper/inference.hpp"
#include <iosfwd>
#include <string>
#include <vector>

namespace treecaliper {

struct PathEvidence {
  // v3 evidence carries the per-dimension view; v2 evidence is the legacy
  // scalar encoding the runtime still accepts for backwards compatibility.
  std::uint32_t version{3};
  std::string row_key;
  std::string model_fingerprint;
  std::string revision;
  std::vector<std::string> targets;
  std::vector<double> base_scores;
  std::vector<double> scores;
  std::vector<TreeContribution> trees;
  std::string digest;
};

struct Verification {
  bool valid{false};
  std::string code;
  std::string detail;
};

PathEvidence make_evidence(const Prediction& prediction);
std::string canonical_evidence(const PathEvidence& evidence, bool include_digest = false);
Verification verify_evidence(const Predictor& predictor, const SparseRow& row,
                             const PathEvidence& evidence);
void write_evidence(const PathEvidence& evidence, std::ostream& output);

}  // namespace treecaliper


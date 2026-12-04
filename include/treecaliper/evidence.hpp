#pragma once
#include "treecaliper/inference.hpp"
#include <iosfwd>
#include <string>
#include <vector>

namespace treecaliper {

struct PathEvidence {
  // Version 2 carries an optional per-step categorical identity (stable label
  // plus an unknown flag). Older v2 payloads without those fields still parse
  // and verify unchanged.
  std::uint32_t version{2};
  std::string row_key;
  std::string model_fingerprint;
  std::string revision;
  double score{};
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


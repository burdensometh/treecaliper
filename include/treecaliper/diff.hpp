#pragma once
#include "treecaliper/feature.hpp"
#include "treecaliper/model.hpp"
#include <cstdint>
#include <iosfwd>
#include <optional>
#include <string>
#include <vector>

namespace treecaliper {

// A single unambiguous feature mapping across two dictionary generations.
struct FeatureBridge {
  std::uint32_t old_id{};
  std::uint32_t new_id{};
  std::string name;
  std::string old_kind;
  std::string new_kind;
};

// One aligned tree pair. renamed is false when the tree name is unchanged and
// true when the identity was recovered from an equal semantic signature.
struct TreeLink {
  std::string old_name;
  std::string new_name;
  std::string group;
  bool renamed{false};
  double old_leaf{};
  double new_leaf{};
  double old_weight{};
  double new_weight{};
  double old_contribution{};
  double new_contribution{};
  double delta{};
  bool included{true};
};

// A tree present on only one side.
struct TreeSide {
  std::string name;
  std::string group;
  double leaf{};
  double weight{};
  double contribution{};
  bool included{true};
};

// Weighted contribution totals for one group on one revision.
struct GroupTotal {
  std::string group;
  double old_contribution{};
  double new_contribution{};
  double delta{};
};

struct RevisionDiff {
  std::string old_revision;
  std::string new_revision;
  std::string old_fingerprint;
  std::string new_fingerprint;
  std::uint64_t old_dictionary_generation{};
  std::uint64_t new_dictionary_generation{};
  std::string row_key;
  std::string row_text;
  std::optional<std::string> group;
  std::vector<FeatureBridge> feature_bridges;
  std::vector<TreeLink> matched;
  std::vector<TreeLink> renamed;
  std::vector<TreeSide> added;
  std::vector<TreeSide> removed;
  std::size_t excluded_trees{};
  double old_base{};
  double new_base{};
  double base_delta{};
  double old_group_total{};
  double new_group_total{};
  double group_delta{};
  double old_score{};
  double new_score{};
  double score_delta{};
  std::vector<GroupTotal> groups;
  bool reconciled{false};
  std::string digest;
};

struct DiffVerification {
  bool valid{false};
  std::string code;
  std::string detail;
};

// Aligns the dictionaries and trees of two revisions, scores the same input
// row on both, and reconciles the score delta. Throws std::runtime_error when
// the alignment is not unambiguous or the input cannot be shared.
RevisionDiff build_revision_diff(const Ensemble& old_model, const Ensemble& new_model,
                                 std::string_view row_text, std::string row_key,
                                 const std::optional<std::string>& group = std::nullopt);

std::string canonical_diff_text(const RevisionDiff& diff, bool include_digest = false);
void write_diff(const RevisionDiff& diff, std::ostream& output);
RevisionDiff parse_diff(std::istream& input);
DiffVerification verify_diff(const Ensemble& old_model, const Ensemble& new_model,
                             const RevisionDiff& recorded, double tolerance = 1e-12);

}  // namespace treecaliper

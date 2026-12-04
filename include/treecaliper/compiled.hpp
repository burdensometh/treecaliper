#pragma once
#include "treecaliper/model.hpp"
#include <cstdint>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

namespace treecaliper {

// Conservative bounds on the contribution (weight * leaf_value) a tree can
// produce.  Stored doubles are rounded outwards so every achievable
// contribution satisfies min_contribution <= contribution <= max_contribution.
struct ContributionBounds {
  double min_contribution{};
  double max_contribution{};
};

struct CompiledNode {
  std::uint32_t source_id{};
  bool leaf{false};
  double leaf_value{};
  SplitKind split{SplitKind::NumericLessEqual};
  std::uint32_t feature_id{};
  double threshold{};
  std::vector<std::int32_t> categories;
  MissingDirection missing{MissingDirection::Left};
  std::uint32_t left{};
  std::uint32_t right{};
};

struct CompiledTree {
  std::string name;
  std::string group;
  double weight{1.0};
  std::vector<CompiledNode> nodes;
  // Conservative extrema of weight * leaf_value over every reachable leaf.
  // Computed once at compile time; negative weights swap which leaf is
  // minimal, so the scan must never assume a non-negative weight.
  double min_contribution{};
  double max_contribution{};
};

struct CompiledModel {
  std::string fingerprint;
  std::string revision;
  std::uint64_t dictionary_generation{};
  double base_score{};
  std::vector<CompiledTree> trees;
  FeatureDictionary dictionary;
  // Suffix bounds computed at compile time.  full_suffix_bounds[i] brackets
  // the total contribution of trees [i, n).  group_suffix_bounds[g][i]
  // brackets the same total restricted to trees whose group is g, so group
  // filtering is accounted for instead of charging skipped trees against
  // the remaining budget.  All bounds are rounded outwards, hence
  // conservative under floating point.
  std::vector<ContributionBounds> full_suffix_bounds;
  std::unordered_map<std::string, std::vector<ContributionBounds>> group_suffix_bounds;
};

class Compiler {
 public:
  CompiledModel compile(const Ensemble& model) const;
  static std::string semantic_fingerprint(const Ensemble& model);
};

}  // namespace treecaliper


#pragma once
#include "treecaliper/model.hpp"
#include <cstdint>
#include <string>
#include <vector>

namespace treecaliper {

struct CompiledNode {
  std::uint32_t source_id{};
  bool leaf{false};
  std::vector<double> leaf_values;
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
  std::vector<std::uint32_t> dimensions;
  double weight{1.0};
  std::vector<CompiledNode> nodes;
};

struct CompiledModel {
  std::string fingerprint;
  std::string revision;
  std::uint64_t dictionary_generation{};
  // One slot per declared target; a scalar model keeps a single slot.
  std::vector<std::string> targets;
  std::vector<double> base_scores;
  std::vector<CompiledTree> trees;
  FeatureDictionary dictionary;
  std::size_t dimensions() const noexcept { return targets.empty() ? 1 : targets.size(); }
};

class Compiler {
 public:
  CompiledModel compile(const Ensemble& model) const;
  static std::string semantic_fingerprint(const Ensemble& model);
};

}  // namespace treecaliper


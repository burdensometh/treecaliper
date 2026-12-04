#pragma once
#include "treecaliper/model.hpp"
#include <cstdint>
#include <string>
#include <vector>

namespace treecaliper {

struct CompiledNode {
  std::uint32_t source_id{};
  bool leaf{false};
  double leaf_value{};
  SplitKind split{SplitKind::NumericLessEqual};
  std::uint32_t feature_id{};
  double threshold{};
  std::vector<std::int32_t> categories;
  MissingDirection missing{MissingDirection::Left};
  MissingDirection unknown{MissingDirection::Right};
  std::uint32_t left{};
  std::uint32_t right{};
};

struct CompiledTree {
  std::string name;
  std::string group;
  double weight{1.0};
  std::vector<CompiledNode> nodes;
};

struct CompiledModel {
  std::string fingerprint;
  std::string revision;
  std::uint64_t dictionary_generation{};
  double base_score{};
  std::vector<CompiledTree> trees;
  FeatureDictionary dictionary;
};

class Compiler {
 public:
  CompiledModel compile(const Ensemble& model) const;
  static std::string semantic_fingerprint(const Ensemble& model);
};

}  // namespace treecaliper


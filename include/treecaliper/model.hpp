#pragma once
#include <cstdint>
#include <filesystem>
#include <iosfwd>
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace treecaliper {

enum class FeatureKind { Numeric, Categorical };
enum class SplitKind { NumericLessEqual, CategoryIn };
enum class MissingDirection { Left, Right };

struct FeatureSpec {
  std::uint32_t id{};
  std::string name;
  FeatureKind kind{FeatureKind::Numeric};
  std::vector<std::string> aliases;
  // Stable labels for each category code of a categorical feature. A code may
  // have at most one label and a label may stand for at most one code.
  std::map<std::int32_t, std::string> labels;
};

class FeatureDictionary {
 public:
  explicit FeatureDictionary(std::uint64_t generation = 1);
  void add(FeatureSpec spec);
  const FeatureSpec& by_id(std::uint32_t id) const;
  const FeatureSpec& by_name(std::string_view name) const;
  bool contains_id(std::uint32_t id) const noexcept;
  // Resolve a stable categorical label to its dictionary code for one feature.
  // Returns nullopt when the label is not declared for that feature.
  std::optional<std::int32_t> find_label(std::uint32_t id, std::string_view label) const;
  // Resolve a categorical code back to its declared label, if any.
  const std::string* find_code_label(std::uint32_t id, std::int32_t code) const noexcept;
  // Labels declared for one feature, empty for numeric or label-less features.
  const std::map<std::int32_t, std::string>& labels(std::uint32_t id) const;
  std::uint64_t generation() const noexcept { return generation_; }
  const std::vector<FeatureSpec>& entries() const noexcept { return entries_; }
  void validate() const;
 private:
  std::uint64_t generation_;
  std::vector<FeatureSpec> entries_;
  std::unordered_map<std::uint32_t, std::size_t> ids_;
  std::unordered_map<std::string, std::size_t> names_;
};

struct Node {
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
  // Direction taken when a categorical value carries a label that the feature
  // dictionary does not declare. This is deliberately separate from `missing`.
  MissingDirection unknown{MissingDirection::Right};
};

struct Tree {
  std::string name;
  std::string group;
  double weight{1.0};
  std::vector<Node> nodes;
};

struct Ensemble {
  std::uint32_t format_version{2};
  std::string revision{"unversioned"};
  double base_score{};
  FeatureDictionary dictionary;
  std::vector<Tree> trees;
  void validate() const;
};

Ensemble parse_model(std::istream& input);
Ensemble load_model(const std::filesystem::path& path);
void write_model(const Ensemble& model, std::ostream& output);
void save_model(const Ensemble& model, const std::filesystem::path& path);
std::string canonical_model_text(const Ensemble& model);

std::string to_string(FeatureKind kind);
std::string to_string(SplitKind kind);
std::string to_string(MissingDirection direction);

}  // namespace treecaliper


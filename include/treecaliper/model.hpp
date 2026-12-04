#pragma once
#include <cstdint>
#include <filesystem>
#include <iosfwd>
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
};

class FeatureDictionary {
 public:
  explicit FeatureDictionary(std::uint64_t generation = 1);
  void add(FeatureSpec spec);
  const FeatureSpec& by_id(std::uint32_t id) const;
  const FeatureSpec& by_name(std::string_view name) const;
  bool contains_id(std::uint32_t id) const noexcept;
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
  // A leaf carries exactly one value per vector dimension; scalar models keep
  // a single value so the legacy format round-trips unchanged.
  std::vector<double> leaf_values;
  SplitKind split{SplitKind::NumericLessEqual};
  std::uint32_t feature_id{};
  double threshold{};
  std::vector<std::int32_t> categories;
  MissingDirection missing{MissingDirection::Left};
  std::uint32_t left{};
  std::uint32_t right{};
};

struct Tree {
  std::string name;
  std::string group;
  // A tree may contribute to only a subset of the declared dimensions.
  std::vector<std::uint32_t> dimensions;
  double weight{1.0};
  std::vector<Node> nodes;
};

struct Ensemble {
  std::uint32_t format_version{2};
  std::string revision{"unversioned"};
  // Declared dimension names in canonical output order. Empty means the
  // implicit single dimension of a scalar (v1/v2) model.
  std::vector<std::string> targets;
  // One base score per declared target; empty means a single implicit target.
  std::vector<double> base_scores;
  FeatureDictionary dictionary;
  std::vector<Tree> trees;
  void validate() const;
  // Resolved dimension count: targets.size(), or 1 for a scalar model.
  std::size_t dimensions() const noexcept { return targets.empty() ? 1 : targets.size(); }
  // Resolved base value for a dimension; a scalar model with no BASE line
  // keeps the legacy implicit zero.
  double base_value(std::size_t dimension) const {
    if (base_scores.empty()) {
      if (dimension != 0) throw std::out_of_range("base vector is empty");
      return 0.0;
    }
    return base_scores.at(dimension);
  }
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


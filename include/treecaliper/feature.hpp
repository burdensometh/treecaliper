#pragma once
#include "treecaliper/model.hpp"
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace treecaliper {

struct FeatureValue {
  FeatureKind kind{FeatureKind::Numeric};
  double numeric{};
  std::int32_t category{};
  // The stable label the caller submitted, empty when a raw integer code was
  // submitted. Unknown labels are still present values; they are only routed
  // differently because their identity cannot be resolved to a code.
  std::string category_label;
  bool unknown_category{false};
  static FeatureValue number(double value);
  static FeatureValue categorical(std::int32_t value);
  static FeatureValue labeled(std::int32_t code, std::string label);
  static FeatureValue unknown_label(std::string label);
};

class SparseRow {
 public:
  explicit SparseRow(std::string key = {});
  const std::string& key() const noexcept { return key_; }
  void set_numeric(std::uint32_t id, double value);
  // Submit a raw legacy category code. Its identity is the code itself.
  void set_category(std::uint32_t id, std::int32_t value);
  // Submit a category resolved from a stable label; the label is retained for
  // path evidence so identity survives a model round trip.
  void set_labeled_category(std::uint32_t id, std::int32_t value, std::string label);
  // Submit a label the dictionary does not declare. The value is present but
  // must be routed by the node's unknown direction.
  void set_unknown_category(std::uint32_t id, std::string label);
  bool present(std::uint32_t id) const noexcept;
  const FeatureValue* find(std::uint32_t id) const noexcept;
  std::size_t size() const noexcept { return values_.size(); }
  const std::unordered_map<std::uint32_t, FeatureValue>& values() const noexcept { return values_; }
 private:
  std::string key_;
  std::unordered_map<std::uint32_t, FeatureValue> values_;
};

SparseRow parse_row(std::string_view text, const FeatureDictionary& dictionary,
                    std::string key = {});
SparseRow remap_row(const SparseRow& row, const FeatureDictionary& source,
                    const FeatureDictionary& target);
std::string canonical_row(const SparseRow& row);

}  // namespace treecaliper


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
  static FeatureValue number(double value);
  static FeatureValue categorical(std::int32_t value);
};

class SparseRow {
 public:
  explicit SparseRow(std::string key = {});
  const std::string& key() const noexcept { return key_; }
  void set_numeric(std::uint32_t id, double value);
  void set_category(std::uint32_t id, std::int32_t value);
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


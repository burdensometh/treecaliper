#include "treecaliper/feature.hpp"
#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <sstream>
#include <stdexcept>

namespace treecaliper {

FeatureValue FeatureValue::number(double value) {
  if (!std::isfinite(value)) throw std::invalid_argument("numeric feature must be finite");
  return FeatureValue{FeatureKind::Numeric, value, 0};
}
FeatureValue FeatureValue::categorical(std::int32_t value) { return FeatureValue{FeatureKind::Categorical, 0.0, value}; }

SparseRow::SparseRow(std::string key) : key_(std::move(key)) {}
void SparseRow::set_numeric(std::uint32_t id, double value) { values_[id] = FeatureValue::number(value); }
void SparseRow::set_category(std::uint32_t id, std::int32_t value) { values_[id] = FeatureValue::categorical(value); }
bool SparseRow::present(std::uint32_t id) const noexcept { return values_.contains(id); }
const FeatureValue* SparseRow::find(std::uint32_t id) const noexcept { auto it = values_.find(id); return it == values_.end() ? nullptr : &it->second; }

SparseRow parse_row(std::string_view text, const FeatureDictionary& dictionary, std::string key) {
  SparseRow row(std::move(key));
  std::istringstream input{std::string(text)};
  for (std::string item; input >> item;) {
    const auto equal = item.find('=');
    if (equal == std::string::npos || equal == 0 || equal + 1 == item.size()) throw std::invalid_argument("row token must be name=value");
    const auto& feature = dictionary.by_name(item.substr(0, equal));
    const auto value = item.substr(equal + 1);
    if (value == "?" || value == "MISSING") continue;
    if (row.present(feature.id)) throw std::invalid_argument("duplicate feature in row: " + feature.name);
    if (feature.kind == FeatureKind::Numeric) {
      // strtod keeps the smallest subnormals exact instead of raising ERANGE
      // the way std::stod does on glibc; validity is judged from the result.
      errno = 0;
      const char* begin = value.c_str();
      char* end = nullptr;
      const double parsed = std::strtod(begin, &end);
      if (end == begin || end != begin + value.size() || !std::isfinite(parsed))
        throw std::invalid_argument("invalid numeric feature " + feature.name);
      row.set_numeric(feature.id, parsed);
    } else {
      std::size_t used{}; const long parsed = std::stol(value, &used);
      if (used != value.size() || parsed < INT32_MIN || parsed > INT32_MAX) throw std::invalid_argument("invalid categorical feature " + feature.name);
      row.set_category(feature.id, static_cast<std::int32_t>(parsed));
    }
  }
  return row;
}

SparseRow remap_row(const SparseRow& row, const FeatureDictionary& source, const FeatureDictionary& target) {
  SparseRow result(row.key());
  for (const auto& [source_id, value] : row.values()) {
    const auto& source_spec = source.by_id(source_id);
    const auto& target_spec = target.by_name(source_spec.name);
    if (source_spec.kind != target_spec.kind || value.kind != source_spec.kind) throw std::invalid_argument("feature kind changed during remap: " + source_spec.name);
    if (value.kind == FeatureKind::Numeric) result.set_numeric(target_spec.id, value.numeric);
    else result.set_category(target_spec.id, value.category);
  }
  return result;
}

std::string canonical_row(const SparseRow& row) {
  std::vector<std::uint32_t> ids;
  for (const auto& [id, _] : row.values()) ids.push_back(id);
  std::sort(ids.begin(), ids.end());
  std::ostringstream out; out << row.key();
  for (const auto id : ids) {
    const auto* value = row.find(id); out << '|' << id << ':' << (value->kind == FeatureKind::Numeric ? 'N' : 'C') << ':';
    if (value->kind == FeatureKind::Numeric) out << std::setprecision(17) << value->numeric; else out << value->category;
  }
  return out.str();
}

}  // namespace treecaliper

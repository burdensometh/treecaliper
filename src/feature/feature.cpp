#include "treecaliper/feature.hpp"
#include <algorithm>
#include <cmath>
#include <iomanip>
#include <sstream>
#include <stdexcept>

namespace treecaliper {

FeatureValue FeatureValue::number(double value) {
  if (!std::isfinite(value)) throw std::invalid_argument("numeric feature must be finite");
  return FeatureValue{FeatureKind::Numeric, value, 0, {}, false};
}
FeatureValue FeatureValue::categorical(std::int32_t value) { return FeatureValue{FeatureKind::Categorical, 0.0, value, {}, false}; }
FeatureValue FeatureValue::labeled(std::int32_t code, std::string label) { return FeatureValue{FeatureKind::Categorical, 0.0, code, std::move(label), false}; }
FeatureValue FeatureValue::unknown_label(std::string label) { return FeatureValue{FeatureKind::Categorical, 0.0, 0, std::move(label), true}; }

SparseRow::SparseRow(std::string key) : key_(std::move(key)) {}
void SparseRow::set_numeric(std::uint32_t id, double value) { values_[id] = FeatureValue::number(value); }
void SparseRow::set_category(std::uint32_t id, std::int32_t value) { values_[id] = FeatureValue::categorical(value); }
void SparseRow::set_labeled_category(std::uint32_t id, std::int32_t value, std::string label) { values_[id] = FeatureValue::labeled(value, std::move(label)); }
void SparseRow::set_unknown_category(std::uint32_t id, std::string label) { values_[id] = FeatureValue::unknown_label(std::move(label)); }
bool SparseRow::present(std::uint32_t id) const noexcept { return values_.contains(id); }
const FeatureValue* SparseRow::find(std::uint32_t id) const noexcept { auto it = values_.find(id); return it == values_.end() ? nullptr : &it->second; }

namespace {

// A row token is a legacy integer code when it is a complete signed decimal
// integer. Everything else is a stable categorical label. Codes are never
// resolved through the label table so old callers keep their exact routing.
bool integer_token(const std::string& value, long& parsed) {
  if (value.empty()) return false;
  std::size_t used{};
  try { parsed = std::stol(value, &used); } catch (...) { return false; }
  return used == value.size();
}

}  // namespace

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
      std::size_t used{}; const double parsed = std::stod(value, &used);
      if (used != value.size() || !std::isfinite(parsed)) throw std::invalid_argument("invalid numeric feature " + feature.name);
      row.set_numeric(feature.id, parsed);
    } else {
      long parsed{};
      if (integer_token(value, parsed)) {
        if (parsed < INT32_MIN || parsed > INT32_MAX) throw std::invalid_argument("invalid categorical feature " + feature.name);
        row.set_category(feature.id, static_cast<std::int32_t>(parsed));
      } else if (const auto code = dictionary.find_label(feature.id, value)) {
        row.set_labeled_category(feature.id, *code, value);
      } else {
        // The value is present but its label has no declared identity. It must
        // stay distinct from an absent value so unknown routing can differ.
        row.set_unknown_category(feature.id, value);
      }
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
    if (value.kind == FeatureKind::Numeric) {
      result.set_numeric(target_spec.id, value.numeric);
    } else if (value.unknown_category) {
      result.set_unknown_category(target_spec.id, value.category_label);
    } else if (!value.category_label.empty()) {
      // Re-resolve the stable label against the target dictionary; a code is
      // meaningless across dictionary generations.
      if (const auto code = target.find_label(target_spec.id, value.category_label))
        result.set_labeled_category(target_spec.id, *code, value.category_label);
      else
        result.set_unknown_category(target_spec.id, value.category_label);
    } else {
      result.set_category(target_spec.id, value.category);
    }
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
    if (value->kind == FeatureKind::Numeric) out << std::setprecision(17) << value->numeric;
    else if (value->unknown_category) out << '?' << value->category_label;
    else if (!value->category_label.empty()) out << value->category << '#' << value->category_label;
    else out << value->category;
  }
  return out.str();
}

}  // namespace treecaliper

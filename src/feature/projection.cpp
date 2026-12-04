#include "treecaliper/projection.hpp"
#include <algorithm>
#include <iomanip>
#include <sstream>
#include <stdexcept>

namespace treecaliper {
namespace {

std::string fnv1a_hex(std::string_view text) {
  std::uint64_t hash = 1469598103934665603ULL;
  for (const unsigned char byte : text) { hash ^= byte; hash *= 1099511628211ULL; }
  std::ostringstream out;
  out << std::hex << std::setfill('0') << std::setw(16) << hash;
  return out.str();
}

std::string make_layout_token(std::uint64_t generation,
                              const std::vector<std::uint32_t>& ids,
                              const std::vector<FeatureKind>& kinds) {
  std::ostringstream payload;
  payload << "generation=" << generation << ";slots=" << ids.size() << ';';
  for (std::size_t slot = 0; slot < ids.size(); ++slot) {
    if (slot) payload << ',';
    payload << ids[slot] << ':' << (kinds[slot] == FeatureKind::Numeric ? 'N' : 'C');
  }
  return "layout-fnv1a64:" + fnv1a_hex(payload.str());
}

}  // namespace

FeatureProjection FeatureProjection::build(const FeatureDictionary& dictionary,
                                           std::uint64_t used_generation,
                                           const std::vector<std::uint32_t>& used_feature_ids) {
  if (used_generation != dictionary.generation())
    throw std::invalid_argument("projection generation " + std::to_string(used_generation) +
                                " does not match dictionary generation " +
                                std::to_string(dictionary.generation()));
  FeatureProjection projection;
  projection.dictionary_generation_ = used_generation;
  projection.feature_ids_ = used_feature_ids;
  std::sort(projection.feature_ids_.begin(), projection.feature_ids_.end());
  projection.feature_ids_.erase(
      std::unique(projection.feature_ids_.begin(), projection.feature_ids_.end()),
      projection.feature_ids_.end());
  projection.kinds_.reserve(projection.feature_ids_.size());
  for (const auto id : projection.feature_ids_) {
    const auto& spec = dictionary.by_id(id);  // throws on unknown id
    projection.kinds_.push_back(spec.kind);
  }
  projection.layout_token_ =
      make_layout_token(projection.dictionary_generation_, projection.feature_ids_, projection.kinds_);
  return projection;
}

FeatureProjection FeatureProjection::build(const Ensemble& model) {
  std::vector<std::uint32_t> used;
  for (const auto& tree : model.trees)
    for (const auto& node : tree.nodes)
      if (!node.leaf) used.push_back(node.feature_id);
  return build(model.dictionary, model.dictionary.generation(), used);
}

std::uint32_t FeatureProjection::feature_id(std::uint32_t slot) const {
  if (slot >= feature_ids_.size()) throw std::out_of_range("projection slot out of range");
  return feature_ids_[slot];
}

FeatureKind FeatureProjection::kind(std::uint32_t slot) const {
  if (slot >= kinds_.size()) throw std::out_of_range("projection slot out of range");
  return kinds_[slot];
}

std::uint32_t FeatureProjection::slot_for(std::uint32_t feature_id) const noexcept {
  const auto it = std::lower_bound(feature_ids_.begin(), feature_ids_.end(), feature_id);
  if (it == feature_ids_.end() || *it != feature_id) return kInvalidSlot;
  return static_cast<std::uint32_t>(it - feature_ids_.begin());
}

std::size_t ProjectedRow::present_count() const noexcept {
  return static_cast<std::size_t>(std::count(present.begin(), present.end(), static_cast<unsigned char>(1)));
}

ProjectedRow project_row(const SparseRow& row, const FeatureDictionary& dictionary,
                         const FeatureProjection& projection) {
  if (dictionary.generation() != projection.dictionary_generation())
    throw std::invalid_argument("dictionary generation " + std::to_string(dictionary.generation()) +
                                " does not match projection generation " +
                                std::to_string(projection.dictionary_generation()));
  ProjectedRow result;
  result.row_key = row.key();
  result.layout_token = projection.layout_token();
  result.dictionary_generation = projection.dictionary_generation();
  const auto slots = projection.slot_count();
  result.present.assign(slots, 0);
  result.kinds.resize(slots);
  result.numeric.assign(slots, 0.0);
  result.category.assign(slots, 0);
  for (std::uint32_t slot = 0; slot < slots; ++slot)
    result.kinds[slot] = static_cast<unsigned char>(projection.kind(slot));

  for (const auto& [id, value] : row.values()) {
    const auto& spec = dictionary.by_id(id);  // unknown id is rejected
    if (value.kind != spec.kind)
      throw std::invalid_argument("row value kind disagrees with dictionary for feature " + spec.name);
    const auto slot = projection.slot_for(id);
    if (slot == kInvalidSlot) continue;  // declared feature unused by this plan
    result.present[slot] = 1;
    if (value.kind == FeatureKind::Numeric)
      result.numeric[slot] = value.numeric;
    else
      result.category[slot] = value.category;
  }
  return result;
}

bool matches_layout(const ProjectedRow& row, const FeatureProjection& projection) noexcept {
  return row.dictionary_generation == projection.dictionary_generation() &&
         row.layout_token == projection.layout_token() &&
         row.slot_count() == projection.slot_count();
}

void require_layout(const ProjectedRow& row, const FeatureProjection& projection) {
  if (row.dictionary_generation != projection.dictionary_generation())
    throw std::invalid_argument("projected row dictionary generation " +
                                std::to_string(row.dictionary_generation) +
                                " does not match compiled projection generation " +
                                std::to_string(projection.dictionary_generation()));
  if (row.layout_token != projection.layout_token() || row.slot_count() != projection.slot_count())
    throw std::invalid_argument("projected row layout token does not match compiled projection; "
                                "the row was converted for a different feature layout");
}

}  // namespace treecaliper

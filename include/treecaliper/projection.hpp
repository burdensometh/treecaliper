#pragma once
#include "treecaliper/feature.hpp"
#include "treecaliper/model.hpp"
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace treecaliper {

// Slot value meaning "this compiled node never reads a feature (leaf nodes)".
inline constexpr std::uint32_t kInvalidSlot = 0xffffffffu;

// A compile-time, dense layout covering only the features that tree splits
// actually reference. Slot indices are stable for a given projection because
// feature ids are de-duplicated and sorted. The layout token is a content
// address over the dictionary generation and the ordered (id, kind) sequence,
// so projections with identical content share a token and any difference in
// generation, feature set or ordering produces a different one.
class FeatureProjection {
 public:
  // Builds a projection for `used_feature_ids`, validating every id against
  // `dictionary` and requiring `used_generation` to match its generation.
  static FeatureProjection build(const FeatureDictionary& dictionary,
                                 std::uint64_t used_generation,
                                 const std::vector<std::uint32_t>& used_feature_ids);
  // Convenience overload: collects every split feature id of `model`.
  static FeatureProjection build(const Ensemble& model);

  std::size_t slot_count() const noexcept { return feature_ids_.size(); }
  std::uint64_t dictionary_generation() const noexcept { return dictionary_generation_; }
  const std::string& layout_token() const noexcept { return layout_token_; }

  std::uint32_t feature_id(std::uint32_t slot) const;
  FeatureKind kind(std::uint32_t slot) const;
  // Returns the dense slot of `feature_id` or kInvalidSlot when the compiled
  // plan never splits on that feature.
  std::uint32_t slot_for(std::uint32_t feature_id) const noexcept;

  // Placeholder state; real projections are always produced by build(). An
  // ensemble whose trees contain only leaves legitimately builds an empty
  // (zero-slot) projection with a non-zero generation and a real token.
  FeatureProjection() = default;

 private:
  std::uint64_t dictionary_generation_{};
  std::vector<std::uint32_t> feature_ids_;
  std::vector<FeatureKind> kinds_;
  std::string layout_token_;
};

// A row converted exactly once against one FeatureProjection. Feature values
// are indexed by dense slot instead of hashed by global id. Absent features
// keep present[slot] == 0, which stays distinct from an explicit zero where
// present[slot] == 1 and numeric[slot] == 0.0.
struct ProjectedRow {
  std::string row_key;
  std::string layout_token;
  std::uint64_t dictionary_generation{};
  std::vector<unsigned char> present;
  std::vector<unsigned char> kinds;  // static_cast<FeatureKind>
  std::vector<double> numeric;
  std::vector<std::int32_t> category;

  const std::string& key() const noexcept { return row_key; }
  std::size_t slot_count() const noexcept { return present.size(); }
  std::size_t present_count() const noexcept;
  // Hot-path accessors are inlined so tree traversal pays only the direct
  // indexed load, not a cross-translation-unit call plus repeated checks.
  bool has(std::uint32_t slot) const noexcept {
    return slot < present.size() && present[slot] != 0;
  }
  FeatureKind kind(std::uint32_t slot) const noexcept {
    return static_cast<FeatureKind>(kinds[slot]);
  }
  double numeric_value(std::uint32_t slot) const noexcept { return numeric[slot]; }
  std::int32_t category_value(std::uint32_t slot) const noexcept { return category[slot]; }
};

// Converts a sparse row into the dense projection in a single pass. Features
// absent from the projection (declared in the dictionary but unused by the
// compiled plan) are dropped, while missing entries are simply never marked
// present. Throws when the dictionary generation differs, an id is unknown,
// or a value's kind disagrees with the dictionary specification.
ProjectedRow project_row(const SparseRow& row, const FeatureDictionary& dictionary,
                         const FeatureProjection& projection);

bool matches_layout(const ProjectedRow& row, const FeatureProjection& projection) noexcept;
// Throws std::invalid_argument with a precise message on generation or layout
// mismatch; this is the guard that stops a row projected for one model being
// replayed against another model's slot layout.
void require_layout(const ProjectedRow& row, const FeatureProjection& projection);

}  // namespace treecaliper

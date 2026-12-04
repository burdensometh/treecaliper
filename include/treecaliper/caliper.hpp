#pragma once
#include "treecaliper/compiled.hpp"
#include "treecaliper/feature.hpp"
#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace treecaliper {

// A FeatureDomain describes every legal completion of one feature.
//
// Missingness and explicit values are kept separate: a domain can allow a
// missing feature, a set of present values, or both. Numeric present values
// are described by a (possibly open, possibly unbounded) interval; categorical
// present values by an explicit finite set of category codes.
class FeatureDomain {
 public:
  FeatureDomain() = default;

  static FeatureDomain fixed(const FeatureValue& value);
  static FeatureDomain missing_only();
  static FeatureDomain numeric_interval(double low, bool low_inclusive,
                                        double high, bool high_inclusive,
                                        bool allow_missing);
  static FeatureDomain categorical_set(std::vector<std::int32_t> values,
                                       bool allow_missing);

  bool allows_missing() const noexcept { return allow_missing_; }
  bool allows_present() const noexcept { return present_; }
  bool is_numeric() const noexcept { return numeric_; }
  bool is_categorical() const noexcept { return !numeric_; }

  double low() const noexcept { return low_; }
  double high() const noexcept { return high_; }
  bool low_inclusive() const noexcept { return low_inclusive_; }
  bool high_inclusive() const noexcept { return high_inclusive_; }
  const std::vector<std::int32_t>& categories() const noexcept { return categories_; }

 private:
  bool numeric_{true};
  bool present_{false};
  bool allow_missing_{false};
  double low_{0.0};
  bool low_inclusive_{true};
  double high_{0.0};
  bool high_inclusive_{true};
  std::vector<std::int32_t> categories_;
};

// A partial row: every mentioned feature carries an explicit domain. Features
// never mentioned are treated as fixed missing, matching sparse row semantics.
class PartialRow {
 public:
  explicit PartialRow(std::string key = {});
  const std::string& key() const noexcept { return key_; }
  void set_domain(std::uint32_t id, FeatureDomain domain);
  const FeatureDomain* find(std::uint32_t id) const noexcept;
  const std::vector<std::pair<std::uint32_t, FeatureDomain>>& entries() const noexcept {
    return entries_;
  }

 private:
  std::string key_;
  std::vector<std::pair<std::uint32_t, FeatureDomain>> entries_;
};

// Row grammar (whitespace separated name=domain tokens):
//   name=v              fixed present value (name=0 stays an explicit zero)
//   name=? | name=MISSING
//                       fixed missing
//   name=[a,b]          closed numeric interval; ( [ ] ) bracket combinations
//   name=(a,b]?         interval plus an additional missing option
//   name={1,2,3}        categorical set; a trailing ? adds the missing option
//   name=v?             fixed value or missing
// Interval endpoints accept inf/-inf. NaN, empty sets and inverted intervals
// are rejected, as are shape/kind mismatches against the dictionary.
PartialRow parse_partial_row(std::string_view text, const FeatureDictionary& dictionary,
                             std::string key = {});

// Renders a concrete completion as name=value tokens (missing features omitted).
std::string render_witness(const SparseRow& row, const FeatureDictionary& dictionary);

struct BoundWitness {
  SparseRow row;
  std::string canonical;
  double score{};
  bool verified{false};
  std::vector<std::uint32_t> leaf_ids;
};

struct BoundExtreme {
  // True when the extreme has been proven equal to the true optimum over all
  // legal completions. When false, value holds the best sample found so far
  // (if any) and the envelope on BoundResult carries the sound outer bound.
  bool exact{false};
  bool has_witness{false};
  double value{};
  std::optional<BoundWitness> witness;
};

enum class ClassProof { ExactEnumeration, Envelope, Inconclusive };

struct ClassificationResult {
  bool determined{false};
  int label{0};  // 1 iff score > threshold, otherwise 0
  ClassProof proof{ClassProof::Inconclusive};
  std::vector<int> observed_labels;
};

struct BoundResult {
  std::string row_key;
  std::string revision;
  std::string fingerprint;
  double base_score{};
  std::size_t tree_count{};

  bool exact{false};
  std::uint64_t budget{};
  std::uint64_t nodes_visited{};
  std::uint64_t completions_visited{};
  bool cutoff{false};

  // Sound outer envelope: always covers every achievable total score. Equal
  // to the proven extremes whenever exact is true.
  double outer_low{};
  double outer_high{};
  BoundExtreme low;
  BoundExtreme high;

  ClassificationResult classification;
};

struct CaliperOptions {
  // Maximum number of branch decisions explored. Exact bounds are returned when
  // the whole completion space fits; otherwise the result stays conservative.
  std::uint64_t budget{200000};
  double class_threshold{0.0};
  std::optional<std::string> group;
};

// Accumulated per-feature condition along a root-to-leaf path. A leaf accepts
// the feature when it is missing (only when every split on the path routed
// missing this way) OR when it is present and satisfies the present conjunct.
// The two routes are kept distinct so missingness is never conflated with an
// explicit value. Exposed for the analyzer implementation; callers normally
// consume BoundResult instead.
struct CaliperPathConstraint {
  std::uint32_t feature_id{};
  // Starts true for the empty path: a missing value survives a root-to-leaf
  // route only when every split on it routes missing this way, so each split
  // AND-combines its own routing decision into it.
  bool missing_route{true};
  bool numeric{true};
  double low = -std::numeric_limits<double>::infinity();
  bool low_inclusive{true};
  double high = std::numeric_limits<double>::infinity();
  bool high_inclusive{true};
  // Mirrors State::in_universe for the categorical present conjunct.
  bool in_universe{true};
  std::vector<std::int32_t> in;
  std::vector<std::int32_t> out;
};

struct CaliperLeafProfile {
  std::uint32_t leaf_id{};
  double leaf_value{};
  double contribution{};
  std::vector<CaliperPathConstraint> constraints;
};

class Caliper {
 public:
  explicit Caliper(CompiledModel model);
  const CompiledModel& model() const noexcept { return model_; }
  BoundResult analyze(const PartialRow& row, const CaliperOptions& options = {}) const;

 private:
  using PathConstraint = CaliperPathConstraint;
  using LeafProfile = CaliperLeafProfile;
  void build_profiles(const CompiledTree& tree, std::uint32_t index,
                      std::vector<PathConstraint> path,
                      std::vector<LeafProfile>& profiles) const;
  CompiledModel model_;
  std::vector<std::vector<LeafProfile>> profiles_;
};

std::string to_string(ClassProof proof);

}  // namespace treecaliper

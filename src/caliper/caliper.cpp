#include "treecaliper/caliper.hpp"
#include "treecaliper/inference.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <functional>
#include <iomanip>
#include <limits>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>

namespace treecaliper {
namespace {

// ---------------------------------------------------------------------------
// Abstract value state for one feature, shared across every tree.
//
// Missingness and presence are independent flags: a state can keep both routes
// open (missing_ok && present_ok), exactly one, or neither (infeasible).
// ---------------------------------------------------------------------------
struct State {
  bool missing_ok{false};
  bool present_ok{false};
  bool numeric{true};
  double low = -std::numeric_limits<double>::infinity();
  bool low_inc{true};
  double high = std::numeric_limits<double>::infinity();
  bool high_inc{true};
  // Categorical present values. in_universe distinguishes "no membership
  // constraint, the whole int32 universe minus `out`" (true) from "the finite
  // allowed set `in` minus `out`" (false). An empty vector alone is ambiguous,
  // so the flag is required to keep domain restrictions from being dropped.
  bool in_universe{true};
  std::vector<std::int32_t> in;   // finite membership set (in_universe == false)
  std::vector<std::int32_t> out;  // categorical exclusion union
};

bool numeric_feasible(const State& s) {
  if (!s.present_ok) return false;
  if (!std::isfinite(s.low) || !std::isfinite(s.high)) return true;
  if (s.low < s.high) return true;
  if (s.low > s.high) return false;
  return s.low_inc && s.high_inc;
}

bool categorical_feasible(const State& s) {
  if (!s.present_ok) return false;
  if (s.in_universe) return true;  // exclusions only; the universe is unbounded
  if (s.in.empty()) return false;  // membership intersection was exhausted
  return std::any_of(s.in.begin(), s.in.end(), [&](std::int32_t value) {
    return !std::binary_search(s.out.begin(), s.out.end(), value);
  });
}

bool state_feasible(const State& s) {
  if (!s.missing_ok && !s.present_ok) return false;
  return s.numeric ? numeric_feasible(s) : categorical_feasible(s);
}

void tighten_upper(State& s, double threshold) {
  if (threshold < s.high || (threshold == s.high && !s.high_inc)) {
    s.high = threshold;
    s.high_inc = true;  // numeric <= splits are inclusive
  }
}

void tighten_lower(State& s, double threshold) {
  if (threshold > s.low || (threshold == s.low && s.low_inc)) {
    s.low = threshold;
    s.low_inc = false;  // numeric > splits are exclusive
  }
}

void intersect_in(std::vector<std::int32_t>& target,
                  const std::vector<std::int32_t>& other) {
  std::vector<std::int32_t> merged;
  std::set_intersection(target.begin(), target.end(), other.begin(), other.end(),
                        std::back_inserter(merged));
  target.swap(merged);
}

void union_out(std::vector<std::int32_t>& target,
               const std::vector<std::int32_t>& other) {
  std::vector<std::int32_t> merged;
  std::set_union(target.begin(), target.end(), other.begin(), other.end(),
                 std::back_inserter(merged));
  target.swap(merged);
}

State state_from_domain(const FeatureDomain& domain) {
  State s;
  s.missing_ok = domain.allows_missing();
  s.present_ok = domain.allows_present();
  s.numeric = domain.is_numeric();
  if (s.present_ok && s.numeric) {
    s.low = domain.low();
    s.low_inc = domain.low_inclusive();
    s.high = domain.high();
    s.high_inc = domain.high_inclusive();
  }
  if (s.present_ok && !s.numeric) {
    s.in = domain.categories();
    s.in_universe = false;  // the query domain is a finite allowed set
  }
  return s;
}

// Apply one leaf-level per-feature condition, which is a disjunction:
//   missing (only when the whole path routes missing) OR present conjunct.
// Returns nullopt when neither route survives the current state.
std::optional<State> apply_leaf_condition(State state,
                                          const CaliperPathConstraint& c) {
  const bool missing_route = state.missing_ok && c.missing_route;
  std::optional<State> present;
  if (state.present_ok) {
    State candidate = state;
    candidate.missing_ok = false;
    if (c.numeric) {
      tighten_lower(candidate, c.low);
      tighten_upper(candidate, c.high);
    } else {
      if (!c.in_universe) {
        if (candidate.in_universe) {
          candidate.in = c.in;
          candidate.in_universe = false;
        } else {
          intersect_in(candidate.in, c.in);
        }
      }
      if (!c.out.empty()) union_out(candidate.out, c.out);
    }
    if (state_feasible(candidate)) present = candidate;
  }
  State result;
  result.numeric = state.numeric;
  result.missing_ok = missing_route;
  result.present_ok = present.has_value();
  if (present) {
    result.low = present->low;
    result.low_inc = present->low_inc;
    result.high = present->high;
    result.high_inc = present->high_inc;
    result.in_universe = present->in_universe;
    result.in = present->in;
    result.out = present->out;
  }
  if (!result.missing_ok && !result.present_ok) return std::nullopt;
  return result;
}

double pick_numeric(const State& s) {
  if (std::isfinite(s.low) && s.low_inc) return s.low;
  if (std::isfinite(s.high) && s.high_inc) return s.high;
  if (std::isfinite(s.low)) {
    const double delta =
        std::max(1.0, std::abs(s.low)) * std::numeric_limits<double>::epsilon();
    const double candidate = s.low + delta;
    if (!std::isfinite(s.high) || candidate < s.high ||
        (candidate == s.high && s.high_inc))
      return candidate;
  }
  if (std::isfinite(s.high)) {
    const double delta =
        std::max(1.0, std::abs(s.high)) * std::numeric_limits<double>::epsilon();
    return s.high - delta;
  }
  return 0.0;
}

std::int32_t pick_category(const State& s) {
  // Finite allowed set: stay inside it.
  if (!s.in_universe) {
    for (const auto value : s.in)
      if (!std::binary_search(s.out.begin(), s.out.end(), value)) return value;
    throw std::logic_error("no concrete categorical value satisfies the state");
  }
  // Unbounded universe with only exclusions: choose any code outside `out`.
  std::int32_t candidate = s.out.empty() ? 0 : s.out.front() - 1;
  while (std::binary_search(s.out.begin(), s.out.end(), candidate)) --candidate;
  return candidate;
}

bool close_enough(double a, double b) {
  return std::abs(a - b) <= 1e-12 * std::max({1.0, std::abs(a), std::abs(b)});
}

double parse_endpoint(const std::string& token) {
  if (token == "inf" || token == "infinity")
    return std::numeric_limits<double>::infinity();
  if (token == "-inf" || token == "-infinity")
    return -std::numeric_limits<double>::infinity();
  std::size_t used = 0;
  double value;
  try {
    value = std::stod(token, &used);
  } catch (...) {
    throw std::invalid_argument("invalid interval endpoint " + token);
  }
  if (used != token.size() || std::isnan(value))
    throw std::invalid_argument("invalid interval endpoint " + token);
  return value;
}

}  // namespace

// ---------------------------------------------------------------------------
// FeatureDomain
// ---------------------------------------------------------------------------
FeatureDomain FeatureDomain::fixed(const FeatureValue& value) {
  FeatureDomain domain;
  domain.numeric_ = value.kind == FeatureKind::Numeric;
  domain.present_ = true;
  domain.allow_missing_ = false;
  if (domain.numeric_) {
    domain.low_ = domain.high_ = value.numeric;
    domain.low_inclusive_ = domain.high_inclusive_ = true;
  } else {
    domain.categories_ = {value.category};
  }
  return domain;
}

FeatureDomain FeatureDomain::missing_only() {
  FeatureDomain domain;
  domain.present_ = false;
  domain.allow_missing_ = true;
  return domain;
}

FeatureDomain FeatureDomain::numeric_interval(double low, bool low_inclusive,
                                              double high, bool high_inclusive,
                                              bool allow_missing) {
  if (std::isnan(low) || std::isnan(high))
    throw std::invalid_argument("numeric interval endpoints must not be NaN");
  if (low > high || (low == high && (!low_inclusive || !high_inclusive)))
    throw std::invalid_argument("numeric interval is empty");
  FeatureDomain domain;
  domain.numeric_ = true;
  domain.present_ = true;
  domain.allow_missing_ = allow_missing;
  domain.low_ = low;
  domain.low_inclusive_ = low_inclusive;
  domain.high_ = high;
  domain.high_inclusive_ = high_inclusive;
  return domain;
}

FeatureDomain FeatureDomain::categorical_set(std::vector<std::int32_t> values,
                                             bool allow_missing) {
  if (values.empty()) throw std::invalid_argument("categorical set is empty");
  std::sort(values.begin(), values.end());
  values.erase(std::unique(values.begin(), values.end()), values.end());
  FeatureDomain domain;
  domain.numeric_ = false;
  domain.present_ = true;
  domain.allow_missing_ = allow_missing;
  domain.categories_ = std::move(values);
  return domain;
}

// ---------------------------------------------------------------------------
// PartialRow
// ---------------------------------------------------------------------------
PartialRow::PartialRow(std::string key) : key_(std::move(key)) {}

void PartialRow::set_domain(std::uint32_t id, FeatureDomain domain) {
  for (const auto& [existing, _] : entries_)
    if (existing == id)
      throw std::invalid_argument("duplicate feature id in partial row");
  entries_.emplace_back(id, std::move(domain));
}

const FeatureDomain* PartialRow::find(std::uint32_t id) const noexcept {
  for (const auto& [existing, domain] : entries_)
    if (existing == id) return &domain;
  return nullptr;
}

PartialRow parse_partial_row(std::string_view text, const FeatureDictionary& dictionary,
                             std::string key) {
  PartialRow row(std::move(key));
  std::istringstream input{std::string(text)};
  for (std::string item; input >> item;) {
    if (item.rfind("--", 0) == 0)
      throw std::invalid_argument(
          "option " + item + " must appear before the model path");
    const auto equal = item.find('=');
    if (equal == std::string::npos || equal == 0 || equal + 1 == item.size())
      throw std::invalid_argument("partial row token must be name=domain");
    const auto& feature = dictionary.by_name(item.substr(0, equal));
    std::string spec = item.substr(equal + 1);

    bool allow_missing = false;
    if (spec.size() > 1 && spec.back() == '?') {
      allow_missing = true;
      spec.pop_back();
    }
    if (spec.empty())
      throw std::invalid_argument("empty feature domain for " + feature.name);

    FeatureDomain domain;
    if (!allow_missing && (spec == "?" || spec == "MISSING")) {
      domain = FeatureDomain::missing_only();
    } else if (spec.front() == '[' || spec.front() == '(') {
      if (feature.kind != FeatureKind::Numeric)
        throw std::invalid_argument("interval domain requires numeric feature " + feature.name);
      if (spec.size() < 2 || (spec.back() != ']' && spec.back() != ')'))
        throw std::invalid_argument("malformed interval domain for " + feature.name);
      const bool low_inclusive = spec.front() == '[';
      const bool high_inclusive = spec.back() == ']';
      const auto comma = spec.find(',');
      if (comma == std::string::npos)
        throw std::invalid_argument("malformed interval domain for " + feature.name);
      const auto low = parse_endpoint(spec.substr(1, comma - 1));
      const auto high =
          parse_endpoint(spec.substr(comma + 1, spec.size() - comma - 2));
      domain = FeatureDomain::numeric_interval(low, low_inclusive, high, high_inclusive,
                                               allow_missing);
    } else if (spec.front() == '{') {
      if (feature.kind != FeatureKind::Categorical)
        throw std::invalid_argument("set domain requires categorical feature " + feature.name);
      if (spec.back() != '}')
        throw std::invalid_argument("malformed categorical domain for " + feature.name);
      std::vector<std::int32_t> values;
      std::istringstream elements(spec.substr(1, spec.size() - 2));
      for (std::string element; std::getline(elements, element, ',');) {
        if (element.empty())
          throw std::invalid_argument("empty category in domain for " + feature.name);
        std::size_t used = 0;
        long parsed;
        try {
          parsed = std::stol(element, &used);
        } catch (...) {
          throw std::invalid_argument("invalid category " + element);
        }
        if (used != element.size() || parsed < INT32_MIN || parsed > INT32_MAX)
          throw std::invalid_argument("invalid category " + element);
        values.push_back(static_cast<std::int32_t>(parsed));
      }
      domain = FeatureDomain::categorical_set(std::move(values), allow_missing);
    } else if (feature.kind == FeatureKind::Numeric) {
      std::size_t used = 0;
      double parsed;
      try {
        parsed = std::stod(spec, &used);
      } catch (...) {
        throw std::invalid_argument("invalid numeric feature " + feature.name);
      }
      if (used != spec.size() || !std::isfinite(parsed))
        throw std::invalid_argument("invalid numeric feature " + feature.name);
      domain = allow_missing
                   ? FeatureDomain::numeric_interval(parsed, true, parsed, true, true)
                   : FeatureDomain::fixed(FeatureValue::number(parsed));
    } else {
      std::size_t used = 0;
      long parsed;
      try {
        parsed = std::stol(spec, &used);
      } catch (...) {
        throw std::invalid_argument("invalid categorical feature " + feature.name);
      }
      if (used != spec.size() || parsed < INT32_MIN || parsed > INT32_MAX)
        throw std::invalid_argument("invalid categorical feature " + feature.name);
      const auto value = static_cast<std::int32_t>(parsed);
      domain = allow_missing ? FeatureDomain::categorical_set({value}, true)
                             : FeatureDomain::fixed(FeatureValue::categorical(value));
    }
    row.set_domain(feature.id, std::move(domain));
  }
  return row;
}

std::string render_witness(const SparseRow& row, const FeatureDictionary& dictionary) {
  std::ostringstream out;
  bool first = true;
  for (const auto& spec : dictionary.entries()) {
    const auto* value = row.find(spec.id);
    if (!value) continue;
    if (!first) out << ' ';
    first = false;
    out << spec.name << '=';
    if (value->kind == FeatureKind::Numeric)
      out << std::setprecision(17) << value->numeric;
    else
      out << value->category;
  }
  return out.str();
}

// ---------------------------------------------------------------------------
// Symbolic leaf profiles
// ---------------------------------------------------------------------------
void Caliper::build_profiles(const CompiledTree& tree, std::uint32_t index,
                             std::vector<PathConstraint> path,
                             std::vector<LeafProfile>& profiles) const {
  const auto& node = tree.nodes[index];
  if (node.leaf) {
    profiles.push_back(
        LeafProfile{node.source_id, node.leaf_value, node.leaf_value * tree.weight,
                    std::move(path)});
    return;
  }

  const auto position_of = [&](std::uint32_t feature_id) {
    for (std::size_t i = 0; i < path.size(); ++i)
      if (path[i].feature_id == feature_id) return i;
    return path.size();
  };

  const auto descend = [&](std::uint32_t child, bool went_left) {
    auto next = path;
    const auto position = position_of(node.feature_id);
    if (position == next.size()) {
      PathConstraint fresh;
      fresh.feature_id = node.feature_id;
      fresh.numeric = node.split == SplitKind::NumericLessEqual;
      next.push_back(std::move(fresh));
    }
    auto& c = next[position_of(node.feature_id)];
    const bool routes_missing =
        went_left ? node.missing == MissingDirection::Left
                  : node.missing == MissingDirection::Right;
    // A branch always imposes the ordinary present-value split condition.
    // When the branch also routes missing values, the missing route stays open
    // in addition; otherwise the missing route is closed.
    if (node.split == SplitKind::NumericLessEqual) {
      if (went_left) {
        if (node.threshold < c.high ||
            (node.threshold == c.high && !c.high_inclusive)) {
          c.high = node.threshold;
          c.high_inclusive = true;  // numeric <= splits are inclusive
        }
      } else {
        if (node.threshold > c.low ||
            (node.threshold == c.low && c.low_inclusive)) {
          c.low = node.threshold;
          c.low_inclusive = false;  // numeric > splits are exclusive
        }
      }
    } else {
      if (went_left) {
        if (c.in_universe) {
          c.in = node.categories;
          c.in_universe = false;  // first membership constraint bounds the universe
        } else {
          intersect_in(c.in, node.categories);
        }
      } else {
        union_out(c.out, node.categories);
      }
    }
    // The missing route reaches this leaf only when EVERY split on the path
    // routes missing values this way, so the flag accumulates by conjunction
    // (a freshly created constraint starts with missing_route=true).
    c.missing_route = c.missing_route && routes_missing;
    build_profiles(tree, child, std::move(next), profiles);
  };

  descend(node.left, true);
  descend(node.right, false);
}

// ---------------------------------------------------------------------------
// Caliper
// ---------------------------------------------------------------------------
Caliper::Caliper(CompiledModel model) : model_(std::move(model)) {
  profiles_.reserve(model_.trees.size());
  for (const auto& tree : model_.trees) {
    std::vector<LeafProfile> profiles;
    build_profiles(tree, 0, {}, profiles);
    profiles_.push_back(std::move(profiles));
  }
}

BoundResult Caliper::analyze(const PartialRow& row, const CaliperOptions& options) const {
  const auto& dictionary = model_.dictionary;
  const auto& features = dictionary.entries();
  const std::size_t feature_count = features.size();

  std::map<std::uint32_t, std::size_t> feature_position;
  for (std::size_t i = 0; i < feature_count; ++i)
    feature_position.emplace(features[i].id, i);

  std::vector<State> initial(feature_count);
  for (const auto& spec : features) {
    auto& state = initial[feature_position.at(spec.id)];
    state.numeric = spec.kind == FeatureKind::Numeric;
    state.missing_ok = true;  // unmentioned features are fixed missing
    state.present_ok = false;
    if (const auto* domain = row.find(spec.id)) state = state_from_domain(*domain);
  }
  for (const auto& [id, _] : row.entries())
    if (!feature_position.contains(id))
      throw std::invalid_argument("partial row references unknown feature id");

  struct TreeWork {
    std::size_t tree_index;
    std::vector<std::size_t> feasible;
    double min_contribution{};
    double max_contribution{};
  };
  std::vector<TreeWork> work;

  for (std::size_t t = 0; t < model_.trees.size(); ++t) {
    const auto& tree = model_.trees[t];
    if (options.group && tree.group != *options.group) continue;
    TreeWork item;
    item.tree_index = t;
    bool have = false;
    for (std::size_t p = 0; p < profiles_[t].size(); ++p) {
      auto current = initial;
      bool ok = true;
      for (const auto& constraint : profiles_[t][p].constraints) {
        const auto position = feature_position.at(constraint.feature_id);
        auto updated = apply_leaf_condition(current[position], constraint);
        if (!updated) {
          ok = false;
          break;
        }
        current[position] = *updated;
      }
      if (!ok) continue;
      item.feasible.push_back(p);
      const double contribution = profiles_[t][p].contribution;
      if (!have) {
        item.min_contribution = item.max_contribution = contribution;
        have = true;
      } else {
        item.min_contribution = std::min(item.min_contribution, contribution);
        item.max_contribution = std::max(item.max_contribution, contribution);
      }
    }
    if (!have)
      throw std::invalid_argument("partial row admits no completion (tree " + tree.name +
                                  " has no reachable leaf)");
    work.push_back(std::move(item));
  }
  if (work.empty())
    throw std::invalid_argument("no trees match the requested group");

  // Sound outer envelope from per-tree independent relaxations. Feature
  // coupling can only shrink the achievable set, never expand it.
  long double outer_low = static_cast<long double>(model_.base_score);
  long double outer_high = outer_low;
  for (const auto& item : work) {
    outer_low += item.min_contribution;
    outer_high += item.max_contribution;
  }

  std::sort(work.begin(), work.end(), [](const TreeWork& a, const TreeWork& b) {
    return a.feasible.size() < b.feasible.size();
  });

  std::vector<long double> suffix_min(work.size() + 1, 0.0L);
  std::vector<long double> suffix_max(work.size() + 1, 0.0L);
  for (std::size_t i = work.size(); i-- > 0;) {
    suffix_min[i] = suffix_min[i + 1] + work[i].min_contribution;
    suffix_max[i] = suffix_max[i + 1] + work[i].max_contribution;
  }

  std::uint64_t remaining = options.budget;
  std::uint64_t nodes_visited = 0;
  std::uint64_t completions = 0;
  bool cutoff = false;

  struct Best {
    long double score{};
    bool have{false};
    std::vector<State> state;
    std::vector<std::size_t> leaves;
  };
  Best best_low;
  Best best_high;
  const long double base = static_cast<long double>(model_.base_score);

  std::function<void(std::size_t, long double, std::vector<State>&, std::vector<std::size_t>&)>
      dfs = [&](std::size_t depth, long double accumulated, std::vector<State>& states,
                std::vector<std::size_t>& chosen) {
        if (cutoff) return;
        if (depth == work.size()) {
          ++completions;
          if (!best_low.have || accumulated < best_low.score) {
            best_low.score = accumulated;
            best_low.have = true;
            best_low.state = states;
            best_low.leaves = chosen;
          }
          if (!best_high.have || accumulated > best_high.score) {
            best_high.score = accumulated;
            best_high.have = true;
            best_high.state = states;
            best_high.leaves = chosen;
          }
          return;
        }
        // Branch-and-bound using the per-tree relaxation: prune a prefix when
        // it cannot improve either incumbent.
        const bool cannot_improve_low =
            best_low.have && accumulated + suffix_min[depth] >= best_low.score;
        const bool cannot_improve_high =
            best_high.have && accumulated + suffix_max[depth] <= best_high.score;
        if (cannot_improve_low && cannot_improve_high) return;

        const auto& item = work[depth];
        for (const auto profile_index : item.feasible) {
          if (remaining == 0) {
            cutoff = true;
            return;
          }
          --remaining;
          ++nodes_visited;
          const auto& profile = profiles_[item.tree_index][profile_index];
          auto candidate_states = states;
          bool ok = true;
          for (const auto& constraint : profile.constraints) {
            const auto position = feature_position.at(constraint.feature_id);
            auto updated = apply_leaf_condition(candidate_states[position], constraint);
            if (!updated) {
              ok = false;
              break;
            }
            candidate_states[position] = *updated;
          }
          if (!ok) continue;
          chosen.push_back(profile_index);
          dfs(depth + 1,
              accumulated + static_cast<long double>(profile.contribution),
              candidate_states, chosen);
          chosen.pop_back();
          if (cutoff) return;
        }
      };

  std::vector<State> states = initial;
  std::vector<std::size_t> chosen;
  dfs(0, base, states, chosen);

  auto materialize = [&](const Best& best) -> BoundWitness {
    SparseRow witness(row.key());
    for (std::size_t i = 0; i < feature_count; ++i) {
      const auto& spec = features[i];
      const auto& s = best.state[i];
      if (!s.present_ok) continue;  // completion keeps the feature missing
      if (s.numeric)
        witness.set_numeric(spec.id, pick_numeric(s));
      else
        witness.set_category(spec.id, pick_category(s));
    }
    BoundWitness result;
    result.row = witness;
    result.canonical = canonical_row(witness);
    result.score = static_cast<double>(best.score);
    result.leaf_ids.reserve(best.leaves.size());
    for (std::size_t i = 0; i < best.leaves.size(); ++i) {
      const auto tree_index = work[i].tree_index;
      result.leaf_ids.push_back(profiles_[tree_index][best.leaves[i]].leaf_id);
    }
    // Replay through the compiled plan to verify the witness independently.
    Predictor predictor(model_);
    const auto replayed = predictor.predict(witness, PredictOptions{false, options.group});
    std::map<std::string, std::uint32_t> expected_leaf_by_tree;
    for (std::size_t i = 0; i < best.leaves.size(); ++i) {
      const auto& tree = model_.trees[work[i].tree_index];
      expected_leaf_by_tree.emplace(
          tree.name, profiles_[work[i].tree_index][best.leaves[i]].leaf_id);
    }
    bool verified = replayed.trees.size() == expected_leaf_by_tree.size() &&
                    close_enough(replayed.score, result.score);
    if (verified) {
      for (const auto& contribution : replayed.trees) {
        const auto found = expected_leaf_by_tree.find(contribution.tree);
        if (found == expected_leaf_by_tree.end() ||
            found->second != contribution.leaf_id)
          verified = false;
      }
    }
    result.verified = verified;
    return result;
  };

  BoundResult result;
  result.row_key = row.key();
  result.revision = model_.revision;
  result.fingerprint = model_.fingerprint;
  result.base_score = model_.base_score;
  result.tree_count = work.size();
  result.budget = options.budget;
  result.nodes_visited = nodes_visited;
  result.completions_visited = completions;
  result.cutoff = cutoff;
  result.exact = !cutoff && best_low.have && best_high.have;
  result.outer_low = static_cast<double>(outer_low);
  result.outer_high = static_cast<double>(outer_high);

  auto make_extreme = [&](const Best& best, bool is_low) {
    BoundExtreme extreme;
    extreme.exact = result.exact;
    extreme.has_witness = best.have;
    if (best.have) {
      extreme.value = static_cast<double>(best.score);
      extreme.witness = materialize(best);
      const long double value = best.score;
      const long double bound = is_low ? outer_low : outer_high;
      const long double slack = 1e-12L * std::max(1.0L, std::fabs(bound));
      if ((is_low && value < bound - slack) || (!is_low && value > bound + slack))
        throw std::logic_error("caliper envelope does not cover observed extreme");
    } else {
      extreme.value = static_cast<double>(is_low ? outer_low : outer_high);
    }
    return extreme;
  };
  result.low = make_extreme(best_low, true);
  result.high = make_extreme(best_high, false);

  std::vector<int> observed;
  if (best_low.have) {
    const int low_label = best_low.score > options.class_threshold ? 1 : 0;
    const int high_label = best_high.score > options.class_threshold ? 1 : 0;
    observed.push_back(low_label);
    if (high_label != low_label) observed.push_back(high_label);
  }
  result.classification.observed_labels = observed;
  if (result.exact) {
    result.classification.proof = ClassProof::ExactEnumeration;
    if (observed.size() == 1) {
      result.classification.determined = true;
      result.classification.label = observed.front();
    }
  } else {
    const int envelope_low_label = outer_low > options.class_threshold ? 1 : 0;
    const int envelope_high_label = outer_high > options.class_threshold ? 1 : 0;
    if (envelope_low_label == envelope_high_label) {
      result.classification.determined = true;
      result.classification.label = envelope_low_label;
      result.classification.proof = ClassProof::Envelope;
    } else {
      result.classification.proof = ClassProof::Inconclusive;
    }
  }

  return result;
}

std::string to_string(ClassProof proof) {
  switch (proof) {
    case ClassProof::ExactEnumeration:
      return "exact-enumeration";
    case ClassProof::Envelope:
      return "envelope";
    case ClassProof::Inconclusive:
      return "inconclusive";
  }
  return "unknown";
}

}  // namespace treecaliper

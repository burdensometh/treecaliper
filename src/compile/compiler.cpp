#include "treecaliper/compiled.hpp"
#include "treecaliper/bounds.hpp"
#include <algorithm>
#include <cstdint>
#include <iomanip>
#include <limits>
#include <set>
#include <sstream>
#include <stdexcept>

namespace treecaliper {
namespace {

void visit(const Tree& tree, std::uint32_t index, std::vector<unsigned char>& state) {
  if (index >= tree.nodes.size()) throw std::invalid_argument("tree child is out of bounds");
  if (state[index] == 1) throw std::invalid_argument("tree contains a cycle at node " + std::to_string(index));
  if (state[index] == 2) return;
  state[index] = 1;
  const auto& node = tree.nodes[index];
  if (!node.leaf) { visit(tree, node.left, state); visit(tree, node.right, state); }
  state[index] = 2;
}

std::string fnv1a(std::string_view text) {
  std::uint64_t hash = 1469598103934665603ULL;
  for (const unsigned char byte : text) { hash ^= byte; hash *= 1099511628211ULL; }
  std::ostringstream out; out << std::hex << std::setfill('0') << std::setw(16) << hash;
  return out.str();
}

// Scan every leaf and bound weight * leaf_value.  A negative weight turns
// large leaf values into small contributions, so the min/max must be taken
// over the products themselves (never over leaf_value alone).  The result is
// accumulated in long double and rounded outwards when stored as double,
// which keeps the stored interval a superset of every achievable product.
ContributionBounds leaf_extrema(const CompiledTree& tree) {
  bool found = false;
  long double low = 0.0L;
  long double high = 0.0L;
  const long double weight = static_cast<long double>(tree.weight);
  for (const auto& node : tree.nodes) {
    if (!node.leaf) continue;
    const long double contribution = weight * static_cast<long double>(node.leaf_value);
    if (!found) { low = high = contribution; found = true; }
    else { low = std::min(low, contribution); high = std::max(high, contribution); }
  }
  if (!found) throw std::logic_error("tree " + tree.name + " has no leaf to bound");
  return {nextafter(static_cast<double>(low), -std::numeric_limits<double>::infinity()),
          nextafter(static_cast<double>(high), std::numeric_limits<double>::infinity())};
}

}  // namespace

CompiledModel Compiler::compile(const Ensemble& model) const {
  model.validate();
  CompiledModel result;
  result.fingerprint = semantic_fingerprint(model);
  result.revision = model.revision;
  result.dictionary_generation = model.dictionary.generation();
  result.base_score = model.base_score;
  result.dictionary = model.dictionary;
  result.trees.reserve(model.trees.size());
  for (const auto& tree : model.trees) {
    std::vector<unsigned char> state(tree.nodes.size());
    visit(tree, 0, state);
    if (std::any_of(state.begin(), state.end(), [](unsigned char value) { return value == 0; }))
      throw std::invalid_argument("tree " + tree.name + " has unreachable nodes");
    CompiledTree compiled{tree.name, tree.group, tree.weight, {}, 0.0, 0.0};
    compiled.nodes.reserve(tree.nodes.size());
    for (const auto& node : tree.nodes) {
      CompiledNode target{node.source_id, node.leaf, node.leaf_value, node.split,
                          node.feature_id, node.threshold, node.categories,
                          node.missing, node.left, node.right};
      if (target.split == SplitKind::CategoryIn) {
        std::sort(target.categories.begin(), target.categories.end());
        target.categories.erase(std::unique(target.categories.begin(), target.categories.end()), target.categories.end());
      }
      compiled.nodes.push_back(std::move(target));
    }
    // Conservative per-tree bounds, derived solely from validated structure.
    const auto bounds = leaf_extrema(compiled);
    compiled.min_contribution = bounds.min_contribution;
    compiled.max_contribution = bounds.max_contribution;
    result.trees.push_back(std::move(compiled));
  }
  // Suffix bounds for the full ensemble and once per group, so runtime
  // filtering never charges a skipped (wrong-group) tree to the budget.
  result.full_suffix_bounds = build_suffix_bounds(result.trees, std::nullopt);
  std::set<std::string> groups;
  for (const auto& tree : result.trees) groups.insert(tree.group);
  for (const auto& group : groups)
    result.group_suffix_bounds.emplace(group, build_suffix_bounds(result.trees, std::optional<std::string>(group)));
  return result;
}

std::string Compiler::semantic_fingerprint(const Ensemble& model) {
  return "fnv1a64:" + fnv1a(canonical_model_text(model));
}

}  // namespace treecaliper

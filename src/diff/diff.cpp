#include "treecaliper/diff.hpp"
#include "treecaliper/compiled.hpp"
#include "treecaliper/inference.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <ostream>
#include <set>
#include <sstream>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>

namespace treecaliper {
namespace {

constexpr double kTolerance = 1e-12;

bool close(double left, double right) {
  return std::abs(left - right) <= kTolerance * std::max({1.0, std::abs(left), std::abs(right)});
}

std::string fnv1a(std::string_view text) {
  std::uint64_t hash = 1469598103934665603ULL;
  for (const unsigned char byte : text) { hash ^= byte; hash *= 1099511628211ULL; }
  std::ostringstream out; out << std::hex << std::setfill('0') << std::setw(16) << hash;
  return out.str();
}

std::string number(double value) {
  std::ostringstream out; out << std::setprecision(17) << value; return out.str();
}

std::vector<std::string> tokens(const std::string& line) {
  std::istringstream in(line);
  std::vector<std::string> result;
  for (std::string word; in >> word;) result.push_back(std::move(word));
  return result;
}

std::uint32_t parse_u32(const std::string& value, const std::string& context) {
  std::size_t used = 0;
  unsigned long result = 0;
  try { result = std::stoul(value, &used); }
  catch (...) { throw std::runtime_error("diff record " + context + ": invalid integer " + value); }
  if (used != value.size() || result > 0xffffffffUL)
    throw std::runtime_error("diff record " + context + ": integer out of range");
  return static_cast<std::uint32_t>(result);
}

double parse_double(const std::string& value, const std::string& context) {
  std::size_t used = 0;
  double result = 0;
  try { result = std::stod(value, &used); }
  catch (...) { throw std::runtime_error("diff record " + context + ": invalid number " + value); }
  if (used != value.size() || !std::isfinite(result))
    throw std::runtime_error("diff record " + context + ": non-finite or malformed number");
  return result;
}

struct DictionaryAlignment {
  std::vector<FeatureBridge> bridges;
  std::unordered_map<std::uint32_t, std::uint32_t> id_map;
};

// Every old feature must resolve through every one of its names to exactly one
// new feature of the same kind. A name that splits across targets, a missing
// target, a kind change or two old features sharing one target all refuse.
DictionaryAlignment align_dictionaries(const FeatureDictionary& old_dict,
                                       const FeatureDictionary& new_dict) {
  DictionaryAlignment alignment;
  std::unordered_map<std::uint32_t, std::string> claimed_new_ids;
  for (const auto& spec : old_dict.entries()) {
    std::optional<std::uint32_t> target;
    const auto consider = [&](std::string_view name) {
      if (!new_dict.contains_name(name))
        throw std::runtime_error("refuse comparison: feature " + spec.name + " has no matching name in the new dictionary");
      const auto& candidate = new_dict.by_name(name);
      if (target && *target != candidate.id)
        throw std::runtime_error("refuse comparison: feature " + spec.name + " maps ambiguously across dictionary names");
      target = candidate.id;
    };
    consider(spec.name);
    for (const auto& alias : spec.aliases) consider(alias);
    if (!target) throw std::runtime_error("refuse comparison: feature " + spec.name + " cannot be aligned");
    const auto& new_spec = new_dict.by_id(*target);
    if (spec.kind != new_spec.kind)
      throw std::runtime_error("refuse comparison: feature " + spec.name + " changed kind between revisions");
    if (const auto owner = claimed_new_ids.find(*target); owner != claimed_new_ids.end())
      throw std::runtime_error("refuse comparison: features " + owner->second + " and " + spec.name
                               + " collapse onto new id " + std::to_string(*target));
    claimed_new_ids.emplace(*target, spec.name);
    alignment.id_map[spec.id] = *target;
    alignment.bridges.push_back(FeatureBridge{spec.id, *target, spec.name,
                                              to_string(spec.kind), to_string(new_spec.kind)});
  }
  std::sort(alignment.bridges.begin(), alignment.bridges.end(),
            [](const FeatureBridge& left, const FeatureBridge& right) { return left.old_id < right.old_id; });
  return alignment;
}

// Structural signature covering identity under renumbering: group, weight and
// every node rendered with canonical feature names. Old-side feature ids are
// translated through the bridge before naming.
std::string tree_signature(const Tree& tree, const FeatureDictionary& new_dict,
                           const std::unordered_map<std::uint32_t, std::uint32_t>* id_map) {
  std::ostringstream out;
  out << "GROUP " << tree.group << '\n' << "WEIGHT " << number(tree.weight) << '\n';
  for (const auto& node : tree.nodes) {
    if (node.leaf) { out << "LEAF " << node.source_id << ' ' << number(node.leaf_value) << '\n'; continue; }
    std::uint32_t feature_id = node.feature_id;
    if (id_map) {
      const auto mapped = id_map->find(feature_id);
      if (mapped == id_map->end())
        throw std::runtime_error("refuse comparison: tree " + tree.name + " uses a feature absent from the new dictionary");
      feature_id = mapped->second;
    }
    out << "NODE " << node.source_id << ' ' << to_string(node.split) << ' '
        << new_dict.by_id(feature_id).name << ' ';
    if (node.split == SplitKind::NumericLessEqual) out << number(node.threshold);
    else {
      auto categories = node.categories;
      std::sort(categories.begin(), categories.end());
      categories.erase(std::unique(categories.begin(), categories.end()), categories.end());
      for (std::size_t i = 0; i < categories.size(); ++i) { if (i) out << ','; out << categories[i]; }
    }
    out << ' ' << to_string(node.missing) << ' ' << node.left << ' ' << node.right << '\n';
  }
  return out.str();
}

struct TreeIdentity {
  std::vector<TreeLink> matched;
  std::vector<TreeLink> renamed;
  std::vector<TreeSide> added;
  std::vector<TreeSide> removed;
};

// Same name is the primary identity, but a same-name pair is only a match when
// its semantic signatures are equal; otherwise it is reported as remove plus
// add. Remaining trees are paired only when an old and new tree share a unique
// semantic signature, and any non-unique signature makes the alignment
// ambiguous and the comparison is refused.
TreeIdentity align_tree_identities(
    const Ensemble& old_model, const Ensemble& new_model,
    const std::unordered_map<std::uint32_t, std::uint32_t>& id_map) {
  TreeIdentity identity;
  std::unordered_map<std::string, const Tree*> old_by_name;
  std::unordered_map<std::string, const Tree*> new_by_name;
  for (const auto& tree : old_model.trees) old_by_name.emplace(tree.name, &tree);
  for (const auto& tree : new_model.trees) new_by_name.emplace(tree.name, &tree);

  std::vector<const Tree*> old_left;
  std::vector<const Tree*> new_left;
  std::unordered_set<const Tree*> old_named;
  std::unordered_set<const Tree*> new_named;
  for (const auto& tree : old_model.trees) {
    const auto found = new_by_name.find(tree.name);
    if (found == new_by_name.end()) { old_left.push_back(&tree); continue; }
    old_named.insert(&tree);
    new_named.insert(found->second);
    const auto old_signature = tree_signature(tree, new_model.dictionary, &id_map);
    const auto new_signature = tree_signature(*found->second, new_model.dictionary, nullptr);
    if (old_signature == new_signature) {
      identity.matched.push_back(TreeLink{tree.name, tree.name, tree.group, false,
                                          0, 0, tree.weight, found->second->weight});
    } else {
      old_left.push_back(&tree);
      new_left.push_back(found->second);
    }
  }
  for (const auto& tree : new_model.trees)
    if (!old_by_name.contains(tree.name)) new_left.push_back(&tree);

  std::unordered_map<std::string, std::vector<const Tree*>> old_signatures;
  std::unordered_map<std::string, std::vector<const Tree*>> new_signatures;
  for (const auto* tree : old_left)
    old_signatures[tree_signature(*tree, new_model.dictionary, &id_map)].push_back(tree);
  for (const auto* tree : new_left)
    new_signatures[tree_signature(*tree, new_model.dictionary, nullptr)].push_back(tree);

  std::unordered_set<const Tree*> old_consumed;
  std::unordered_set<const Tree*> new_consumed;
  for (auto& [signature, old_trees] : old_signatures) {
    const auto new_found = new_signatures.find(signature);
    if (new_found == new_signatures.end()) continue;
    auto& new_trees = new_found->second;
    if (old_trees.size() != 1 || new_trees.size() != 1)
      throw std::runtime_error("refuse comparison: tree alignment is not unambiguous (signature shared by " +
                               std::to_string(old_trees.size()) + " old and " +
                               std::to_string(new_trees.size()) + " new trees)");
    const Tree* old_tree = old_trees.front();
    const Tree* new_tree = new_trees.front();
    // Same-name trees whose signatures differ were already downgraded; they
    // stay as remove plus add rather than being silently renamed.
    if (old_named.contains(old_tree) || new_named.contains(new_tree)) continue;
    identity.renamed.push_back(TreeLink{old_tree->name, new_tree->name, old_tree->group, true,
                                        0, 0, old_tree->weight, new_tree->weight});
    old_consumed.insert(old_tree);
    new_consumed.insert(new_tree);
  }
  for (const auto* tree : old_left)
    if (!old_consumed.contains(tree))
      identity.removed.push_back(TreeSide{tree->name, tree->group, 0, tree->weight});
  for (const auto* tree : new_left)
    if (!new_consumed.contains(tree))
      identity.added.push_back(TreeSide{tree->name, tree->group, 0, tree->weight});

  const auto link_by_name = [](const TreeLink& left, const TreeLink& right) {
    return left.old_name < right.old_name;
  };
  const auto side_by_name = [](const TreeSide& left, const TreeSide& right) {
    return left.name < right.name;
  };
  std::sort(identity.matched.begin(), identity.matched.end(), link_by_name);
  std::sort(identity.renamed.begin(), identity.renamed.end(), link_by_name);
  std::sort(identity.added.begin(), identity.added.end(), side_by_name);
  std::sort(identity.removed.begin(), identity.removed.end(), side_by_name);
  return identity;
}

const TreeContribution* find_contribution(const std::vector<TreeContribution>& contributions,
                                          const std::string& name) {
  const auto found = std::find_if(contributions.begin(), contributions.end(),
                                  [&](const TreeContribution& item) { return item.tree == name; });
  return found == contributions.end() ? nullptr : &*found;
}

}  // namespace

RevisionDiff build_revision_diff(const Ensemble& old_model, const Ensemble& new_model,
                                 std::string_view row_text, std::string row_key,
                                 const std::optional<std::string>& group) {
  const auto alignment = align_dictionaries(old_model.dictionary, new_model.dictionary);

  // One input, parsed independently against each dictionary. The old-side row
  // is then remapped onto new ids; any divergence means the input is not shared.
  auto old_row = parse_row(std::string(row_text), old_model.dictionary, row_key);
  auto new_row = parse_row(std::string(row_text), new_model.dictionary, row_key);
  auto remapped = remap_row(old_row, old_model.dictionary, new_model.dictionary);
  if (canonical_row(remapped) != canonical_row(new_row))
    throw std::runtime_error("refuse comparison: the same input does not resolve to the same values in both dictionaries");

  auto identity = align_tree_identities(old_model, new_model, alignment.id_map);

  Predictor old_predictor(Compiler{}.compile(old_model));
  Predictor new_predictor(Compiler{}.compile(new_model));
  const PredictOptions options{true, group};
  const auto old_prediction = old_predictor.predict(old_row, options);
  const auto new_prediction = new_predictor.predict(new_row, options);

  RevisionDiff diff;
  diff.old_revision = old_model.revision;
  diff.new_revision = new_model.revision;
  diff.old_fingerprint = old_prediction.fingerprint;
  diff.new_fingerprint = new_prediction.fingerprint;
  diff.old_dictionary_generation = old_model.dictionary.generation();
  diff.new_dictionary_generation = new_model.dictionary.generation();
  diff.row_key = std::move(row_key);
  diff.row_text = std::string(row_text);
  diff.group = group;
  diff.feature_bridges = alignment.bridges;
  diff.old_base = old_model.base_score;
  diff.new_base = new_model.base_score;
  diff.old_score = old_prediction.score;
  diff.new_score = new_prediction.score;

  const auto included = [&](const std::string& tree_group) { return !group || tree_group == *group; };

  for (auto& link : identity.matched) {
    const auto* old_item = find_contribution(old_prediction.trees, link.old_name);
    const auto* new_item = find_contribution(new_prediction.trees, link.new_name);
    link.included = included(link.group);
    if (old_item && new_item) {
      link.old_leaf = old_item->leaf_value;
      link.new_leaf = new_item->leaf_value;
      link.old_contribution = old_item->contribution;
      link.new_contribution = new_item->contribution;
      link.delta = new_item->contribution - old_item->contribution;
    }
    diff.matched.push_back(link);
  }
  for (auto& link : identity.renamed) {
    const auto* old_item = find_contribution(old_prediction.trees, link.old_name);
    const auto* new_item = find_contribution(new_prediction.trees, link.new_name);
    link.included = included(link.group);
    if (old_item && new_item) {
      link.old_leaf = old_item->leaf_value;
      link.new_leaf = new_item->leaf_value;
      link.old_contribution = old_item->contribution;
      link.new_contribution = new_item->contribution;
      link.delta = new_item->contribution - old_item->contribution;
    }
    diff.renamed.push_back(link);
  }
  for (const auto& side : identity.added) {
    TreeSide entry = side;
    entry.included = included(entry.group);
    if (const auto* item = find_contribution(new_prediction.trees, entry.name)) {
      entry.leaf = item->leaf_value;
      entry.contribution = item->contribution;
    }
    diff.added.push_back(entry);
  }
  for (const auto& side : identity.removed) {
    TreeSide entry = side;
    entry.included = included(entry.group);
    if (const auto* item = find_contribution(old_prediction.trees, entry.name)) {
      entry.leaf = item->leaf_value;
      entry.contribution = item->contribution;
    }
    diff.removed.push_back(entry);
  }

  diff.excluded_trees = old_model.trees.size() + new_model.trees.size();
  for (const auto& link : diff.matched) {
    diff.excluded_trees -= 2;
    if (link.included) ++diff.excluded_trees;
  }
  for (const auto& link : diff.renamed) {
    diff.excluded_trees -= 2;
    if (link.included) ++diff.excluded_trees;
  }
  for (const auto& side : diff.added) diff.excluded_trees -= side.included ? 1 : 0;
  for (const auto& side : diff.removed) diff.excluded_trees -= side.included ? 1 : 0;

  std::unordered_map<std::string, GroupTotal> grouped;
  const auto accumulate = [&](const std::string& name, double old_value, double new_value) {
    auto& total = grouped[name];
    if (total.group.empty()) total.group = name;
    total.old_contribution += old_value;
    total.new_contribution += new_value;
  };
  for (const auto& link : diff.matched)
    if (link.included) accumulate(link.group, link.old_contribution, link.new_contribution);
  for (const auto& link : diff.renamed)
    if (link.included) accumulate(link.group, link.old_contribution, link.new_contribution);
  for (const auto& side : diff.added)
    if (side.included) accumulate(side.group, 0.0, side.contribution);
  for (const auto& side : diff.removed)
    if (side.included) accumulate(side.group, side.contribution, 0.0);
  diff.groups.reserve(grouped.size());
  for (auto& [name, total] : grouped) {
    total.delta = total.new_contribution - total.old_contribution;
    diff.groups.push_back(total);
  }
  std::sort(diff.groups.begin(), diff.groups.end(),
            [](const GroupTotal& left, const GroupTotal& right) { return left.group < right.group; });
  for (const auto& item : diff.groups) {
    diff.old_group_total += item.old_contribution;
    diff.new_group_total += item.new_contribution;
    diff.group_delta += item.delta;
  }

  diff.base_delta = diff.new_base - diff.old_base;
  diff.score_delta = diff.new_score - diff.old_score;
  bool reconciled = true;
  reconciled &= close(diff.old_base + diff.old_group_total, diff.old_score);
  reconciled &= close(diff.new_base + diff.new_group_total, diff.new_score);
  reconciled &= close(diff.base_delta + diff.group_delta, diff.score_delta);
  for (const auto& item : diff.groups)
    reconciled &= close(item.old_contribution + item.delta, item.new_contribution);
  for (const auto& link : diff.matched)
    if (link.included) reconciled &= close(link.old_contribution + link.delta, link.new_contribution);
  for (const auto& link : diff.renamed)
    if (link.included) reconciled &= close(link.old_contribution + link.delta, link.new_contribution);
  diff.reconciled = reconciled;
  diff.digest = "fnv1a64:" + fnv1a(canonical_diff_text(diff));
  return diff;
}

std::string canonical_diff_text(const RevisionDiff& diff, bool include_digest) {
  std::ostringstream out;
  out << "REVDIFF 1\n";
  out << "ROW " << diff.row_key << ' ' << diff.row_text << '\n';
  out << "OLD " << diff.old_revision << ' ' << diff.old_fingerprint << ' '
      << diff.old_dictionary_generation << '\n';
  out << "NEW " << diff.new_revision << ' ' << diff.new_fingerprint << ' '
      << diff.new_dictionary_generation << '\n';
  if (diff.group) out << "GROUP_FILTER " << *diff.group << '\n';
  else out << "GROUP_FILTER NONE\n";
  for (const auto& bridge : diff.feature_bridges)
    out << "FEATURE " << bridge.old_id << ' ' << bridge.new_id << ' ' << bridge.name << ' '
        << bridge.old_kind << ' ' << bridge.new_kind << '\n';
  for (const auto& link : diff.matched)
    out << "MATCH " << link.old_name << ' ' << link.new_name << ' ' << link.group << ' '
        << (link.included ? 1 : 0) << ' ' << number(link.old_leaf) << ' ' << number(link.new_leaf)
        << ' ' << number(link.old_weight) << ' ' << number(link.new_weight) << ' '
        << number(link.old_contribution) << ' ' << number(link.new_contribution) << ' '
        << number(link.delta) << '\n';
  for (const auto& link : diff.renamed)
    out << "RENAME " << link.old_name << ' ' << link.new_name << ' ' << link.group << ' '
        << (link.included ? 1 : 0) << ' ' << number(link.old_leaf) << ' ' << number(link.new_leaf)
        << ' ' << number(link.old_weight) << ' ' << number(link.new_weight) << ' '
        << number(link.old_contribution) << ' ' << number(link.new_contribution) << ' '
        << number(link.delta) << '\n';
  for (const auto& side : diff.added)
    out << "ADDED " << side.name << ' ' << side.group << ' ' << (side.included ? 1 : 0) << ' '
        << number(side.leaf) << ' ' << number(side.weight) << ' ' << number(side.contribution) << '\n';
  for (const auto& side : diff.removed)
    out << "REMOVED " << side.name << ' ' << side.group << ' ' << (side.included ? 1 : 0) << ' '
        << number(side.leaf) << ' ' << number(side.weight) << ' ' << number(side.contribution) << '\n';
  out << "EXCLUDED_TREES " << diff.excluded_trees << '\n';
  out << "BASE " << number(diff.old_base) << ' ' << number(diff.new_base) << ' '
      << number(diff.base_delta) << '\n';
  for (const auto& item : diff.groups)
    out << "GROUP " << item.group << ' ' << number(item.old_contribution) << ' '
        << number(item.new_contribution) << ' ' << number(item.delta) << '\n';
  out << "GROUP_TOTAL " << number(diff.old_group_total) << ' ' << number(diff.new_group_total)
      << ' ' << number(diff.group_delta) << '\n';
  out << "SCORE " << number(diff.old_score) << ' ' << number(diff.new_score) << ' '
      << number(diff.score_delta) << '\n';
  out << "RECONCILED " << (diff.reconciled ? 1 : 0) << '\n';
  if (include_digest) out << "DIGEST " << diff.digest << '\n';
  return out.str();
}

void write_diff(const RevisionDiff& diff, std::ostream& output) {
  output << canonical_diff_text(diff, true);
}

RevisionDiff parse_diff(std::istream& input) {
  RevisionDiff diff;
  bool header = false;
  for (std::string line; std::getline(input, line);) {
    const auto first = line.find_first_not_of(" \t\r");
    if (first == std::string::npos || line[first] == '#') continue;
    const auto parts = tokens(line);
    const auto& op = parts.front();
    if (op == "REVDIFF") {
      if (parts.size() != 2 || parts[1] != "1") throw std::runtime_error("unsupported diff record version");
      header = true;
    } else if (!header) {
      throw std::runtime_error("diff record missing REVDIFF header");
    } else if (op == "ROW") {
      if (parts.size() < 2) throw std::runtime_error("diff record ROW is malformed");
      diff.row_key = parts[1];
      std::ostringstream row;
      for (std::size_t i = 2; i < parts.size(); ++i) { if (i != 2) row << ' '; row << parts[i]; }
      diff.row_text = row.str();
    } else if (op == "OLD" && parts.size() == 4) {
      diff.old_revision = parts[1]; diff.old_fingerprint = parts[2];
      diff.old_dictionary_generation = std::stoull(parts[3]);
    } else if (op == "NEW" && parts.size() == 4) {
      diff.new_revision = parts[1]; diff.new_fingerprint = parts[2];
      diff.new_dictionary_generation = std::stoull(parts[3]);
    } else if (op == "GROUP_FILTER" && parts.size() == 2) {
      if (parts[1] != "NONE") diff.group = parts[1];
    } else if (op == "FEATURE" && parts.size() == 6) {
      diff.feature_bridges.push_back(FeatureBridge{parse_u32(parts[1], "FEATURE"),
                                                   parse_u32(parts[2], "FEATURE"),
                                                   parts[3], parts[4], parts[5]});
    } else if ((op == "MATCH" || op == "RENAME") && parts.size() == 12) {
      TreeLink link;
      link.old_name = parts[1]; link.new_name = parts[2]; link.group = parts[3];
      link.renamed = op == "RENAME"; link.included = parts[4] == "1";
      link.old_leaf = parse_double(parts[5], op); link.new_leaf = parse_double(parts[6], op);
      link.old_weight = parse_double(parts[7], op); link.new_weight = parse_double(parts[8], op);
      link.old_contribution = parse_double(parts[9], op);
      link.new_contribution = parse_double(parts[10], op);
      link.delta = parse_double(parts[11], op);
      (op == "MATCH" ? diff.matched : diff.renamed).push_back(std::move(link));
    } else if ((op == "ADDED" || op == "REMOVED") && parts.size() == 7) {
      TreeSide side;
      side.name = parts[1]; side.group = parts[2]; side.included = parts[3] == "1";
      side.leaf = parse_double(parts[4], op); side.weight = parse_double(parts[5], op);
      side.contribution = parse_double(parts[6], op);
      (op == "ADDED" ? diff.added : diff.removed).push_back(std::move(side));
    } else if (op == "EXCLUDED_TREES" && parts.size() == 2) {
      diff.excluded_trees = parse_u32(parts[1], "EXCLUDED_TREES");
    } else if (op == "BASE" && parts.size() == 4) {
      diff.old_base = parse_double(parts[1], "BASE");
      diff.new_base = parse_double(parts[2], "BASE");
      diff.base_delta = parse_double(parts[3], "BASE");
    } else if (op == "GROUP" && parts.size() == 5) {
      GroupTotal total;
      total.group = parts[1];
      total.old_contribution = parse_double(parts[2], "GROUP");
      total.new_contribution = parse_double(parts[3], "GROUP");
      total.delta = parse_double(parts[4], "GROUP");
      diff.groups.push_back(std::move(total));
    } else if (op == "GROUP_TOTAL" && parts.size() == 4) {
      diff.old_group_total = parse_double(parts[1], "GROUP_TOTAL");
      diff.new_group_total = parse_double(parts[2], "GROUP_TOTAL");
      diff.group_delta = parse_double(parts[3], "GROUP_TOTAL");
    } else if (op == "SCORE" && parts.size() == 4) {
      diff.old_score = parse_double(parts[1], "SCORE");
      diff.new_score = parse_double(parts[2], "SCORE");
      diff.score_delta = parse_double(parts[3], "SCORE");
    } else if (op == "RECONCILED" && parts.size() == 2) {
      diff.reconciled = parts[1] == "1";
    } else if (op == "DIGEST" && parts.size() == 2) {
      diff.digest = parts[1];
    } else {
      throw std::runtime_error("diff record has an unrecognized or malformed statement: " + line);
    }
  }
  if (!header) throw std::runtime_error("diff record is empty");
  if (diff.digest.empty()) throw std::runtime_error("diff record has no digest");
  return diff;
}

DiffVerification verify_diff(const Ensemble& old_model, const Ensemble& new_model,
                             const RevisionDiff& recorded, double tolerance) {
  const auto fail = [](const std::string& code, const std::string& detail) {
    return DiffVerification{false, code, detail};
  };
  if (recorded.digest != "fnv1a64:" + fnv1a(canonical_diff_text(recorded)))
    return fail("digest-mismatch", "diff record was changed after it was written");
  const auto old_fingerprint = Compiler::semantic_fingerprint(old_model);
  const auto new_fingerprint = Compiler::semantic_fingerprint(new_model);
  if (recorded.old_fingerprint != old_fingerprint || recorded.old_revision != old_model.revision)
    return fail("old-model-mismatch", "recorded old revision is not the model supplied for replay");
  if (recorded.new_fingerprint != new_fingerprint || recorded.new_revision != new_model.revision)
    return fail("new-model-mismatch", "recorded new revision is not the model supplied for replay");
  RevisionDiff replayed;
  try {
    replayed = build_revision_diff(old_model, new_model, recorded.row_text,
                                   recorded.row_key, recorded.group);
  } catch (const std::exception& error) {
    return fail("replay-refused", error.what());
  }
  const auto nearly = [&](double left, double right) {
    return std::abs(left - right) <= tolerance * std::max({1.0, std::abs(left), std::abs(right)});
  };
  const auto check_links = [&](const std::vector<TreeLink>& expected,
                               const std::vector<TreeLink>& actual) {
    if (expected.size() != actual.size()) return false;
    for (std::size_t i = 0; i < expected.size(); ++i) {
      const auto& a = expected[i];
      const auto& b = actual[i];
      if (a.old_name != b.old_name || a.new_name != b.new_name || a.group != b.group ||
          a.renamed != b.renamed || a.included != b.included) return false;
      if (!nearly(a.old_contribution, b.old_contribution) ||
          !nearly(a.new_contribution, b.new_contribution) || !nearly(a.delta, b.delta)) return false;
    }
    return true;
  };
  const auto check_sides = [&](const std::vector<TreeSide>& expected,
                               const std::vector<TreeSide>& actual) {
    if (expected.size() != actual.size()) return false;
    for (std::size_t i = 0; i < expected.size(); ++i) {
      const auto& a = expected[i];
      const auto& b = actual[i];
      if (a.name != b.name || a.group != b.group || a.included != b.included) return false;
      if (!nearly(a.contribution, b.contribution)) return false;
    }
    return true;
  };
  if (recorded.feature_bridges.size() != replayed.feature_bridges.size())
    return fail("rebuild-mismatch", "feature bridge count changed on replay");
  for (std::size_t i = 0; i < recorded.feature_bridges.size(); ++i)
    if (recorded.feature_bridges[i].old_id != replayed.feature_bridges[i].old_id ||
        recorded.feature_bridges[i].new_id != replayed.feature_bridges[i].new_id ||
        recorded.feature_bridges[i].name != replayed.feature_bridges[i].name)
      return fail("rebuild-mismatch", "feature alignment changed on replay");
  if (!check_links(recorded.matched, replayed.matched) ||
      !check_links(recorded.renamed, replayed.renamed) ||
      !check_sides(recorded.added, replayed.added) ||
      !check_sides(recorded.removed, replayed.removed))
    return fail("rebuild-mismatch", "tree alignment or contributions changed on replay");
  if (recorded.groups.size() != replayed.groups.size())
    return fail("rebuild-mismatch", "group totals changed on replay");
  for (std::size_t i = 0; i < recorded.groups.size(); ++i) {
    if (recorded.groups[i].group != replayed.groups[i].group)
      return fail("rebuild-mismatch", "group ordering changed on replay");
    if (!nearly(recorded.groups[i].delta, replayed.groups[i].delta))
      return fail("rebuild-mismatch", "group delta changed on replay");
  }
  if (!nearly(recorded.score_delta, replayed.score_delta) ||
      !nearly(recorded.base_delta, replayed.base_delta) ||
      !nearly(recorded.group_delta, replayed.group_delta))
    return fail("rebuild-mismatch", "reconciled totals changed on replay");
  if (!recorded.reconciled || !replayed.reconciled)
    return fail("reconciliation-mismatch", "score delta does not decompose into base and group totals");
  return DiffVerification{true, "ok", "recorded diff replays against the original two revisions"};
}

}  // namespace treecaliper

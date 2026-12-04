#pragma once
#include "treecaliper/compiled.hpp"
#include <cmath>
#include <limits>
#include <optional>
#include <vector>

namespace treecaliper {

// Shift bounds by an accumulated prefix sum, again rounding outwards so the
// resulting interval keeps containing every achievable total.
inline ContributionBounds shift_bounds(const ContributionBounds& bounds, long double prefix) {
  long double low = static_cast<long double>(bounds.min_contribution) + prefix;
  long double high = static_cast<long double>(bounds.max_contribution) + prefix;
  const double stored_low = nextafter(static_cast<double>(low), -std::numeric_limits<double>::infinity());
  const double stored_high = nextafter(static_cast<double>(high), std::numeric_limits<double>::infinity());
  return {stored_low, stored_high};
}

// Build suffix bounds: entry i bounds the sum of contributions of trees
// [i, n) that belong to the requested group (or all trees when no group is
// given).  Entry n is the zero interval.  Each suffix sum is accumulated in
// long double and rounded outwards when stored, which keeps the guarantee
// conservative even when the sum overflows the long double working range.
inline std::vector<ContributionBounds>
build_suffix_bounds(const std::vector<CompiledTree>& trees, const std::optional<std::string>& group) {
  std::vector<ContributionBounds> suffix(trees.size() + 1);
  long double low = 0.0L;
  long double high = 0.0L;
  for (std::size_t i = trees.size(); i-- > 0;) {
    const bool included = !group || trees[i].group == *group;
    if (included) {
      low += static_cast<long double>(trees[i].min_contribution);
      high += static_cast<long double>(trees[i].max_contribution);
    }
    suffix[i] = {nextafter(static_cast<double>(low), -std::numeric_limits<double>::infinity()),
                 nextafter(static_cast<double>(high), std::numeric_limits<double>::infinity())};
  }
  return suffix;
}

}  // namespace treecaliper

#pragma once

// Exact rank selection for distances from one member of a sorted population.
// The distances split into two nondecreasing sequences: anchor, anchor-1, ...,
// 0 and anchor+1, ..., n-1. Partition their conceptual merge instead of
// materializing and selecting all n distances. No averaging or approximation.
#if defined(__CUDACC__)
#define GLASS_DISTANCE_RANK_INLINE __host__ __device__ __forceinline__
#else
#define GLASS_DISTANCE_RANK_INLINE inline
#endif

namespace glass_wbpp_rejection {
template<class Distance>
GLASS_DISTANCE_RANK_INLINE double sorted_distance_rank(
    int count, int anchor, int rank, const Distance& distance) {
  const int left_count = anchor + 1, right_count = count - left_count;
  const int wanted = rank + 1;
  int low = wanted > right_count ? wanted - right_count : 0;
  int high = wanted < left_count ? wanted : left_count;
  while (low <= high) {
    const int left = low + (high - low) / 2;
    const int right = wanted - left;
    if (left && right < right_count &&
        distance(anchor - left + 1) > distance(anchor + right + 1)) {
      high = left - 1;
    } else if (right && left < left_count &&
               distance(anchor + right) > distance(anchor - left)) {
      low = left + 1;
    } else {
      if (!left) return distance(anchor + right);
      if (!right) return distance(anchor - left + 1);
      const double a = distance(anchor - left + 1);
      const double b = distance(anchor + right);
      return a > b ? a : b;
    }
  }
  // Unreachable for a sorted finite population and a valid rank.
  return 0;
}
}  // namespace glass_wbpp_rejection

#undef GLASS_DISTANCE_RANK_INLINE

#ifndef ATMSIM_CONTAINER_H
#define ATMSIM_CONTAINER_H

template<typename V, typename T>
bool containerIncludes (const V& search_range, const T& query) {
    return std::find(search_range.begin(), search_range.end(), query) != search_range.end();
}

#endif

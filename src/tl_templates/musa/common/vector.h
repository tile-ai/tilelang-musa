/*!
 * \file tl_templates/musa/common/vector.h
 * \brief Bit-preserving construction and lane access for vector storage.
 */

#pragma once

#include "intrin.h"

namespace tl {

using int64x8 = long long __attribute__((ext_vector_type(8)));
using uint64x8 = unsigned long long __attribute__((ext_vector_type(8)));

using int32x16 = int __attribute__((ext_vector_type(16)));
using int32x32 = int __attribute__((ext_vector_type(32)));

// Match scalar bool Buffer storage without compiler bool vectors, which
// may be bit-packed. Narrow SDK predicates keep their existing ushort ABI.
template <int Lanes> struct predicate_vector { unsigned char lanes[Lanes]; };

// Storage can be an SDK aggregate or compiler vector. Fixed-size bit copies
// preserve low-precision NaN payloads and avoid pointer aliasing and signed
// shifts. Lane indices are compile-time constants emitted by codegen.
template <typename Element, typename Storage>
TL_DEVICE Element vector_get(const Storage &value, int lane) {
  Element result;
  __builtin_memcpy(&result,
                   reinterpret_cast<const unsigned char *>(&value) +
                       lane * sizeof(Element),
                   sizeof(Element));
  return result;
}

template <typename Element, typename Storage>
TL_DEVICE void vector_set(Storage &value, int lane, Element element) {
  __builtin_memcpy(reinterpret_cast<unsigned char *>(&value) +
                       lane * sizeof(Element),
                   &element, sizeof(Element));
}

template <typename Storage, typename Element, typename... Args>
TL_DEVICE Storage make_vector(Args... values) {
  static_assert(sizeof(Storage) == sizeof(Element) * sizeof...(Args));
  Element elements[] = {static_cast<Element>(values)...};
  Storage result;
  __builtin_memcpy(&result, elements, sizeof(result));
  return result;
}

} // namespace tl

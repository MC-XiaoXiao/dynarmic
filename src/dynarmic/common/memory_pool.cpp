/* This file is part of the dynarmic project.
 * Copyright (c) 2016 MerryMage
 * SPDX-License-Identifier: 0BSD
 */

#include "dynarmic/common/memory_pool.h"

#include <cstdlib>
#include <utility>

namespace Dynarmic::Common {

Pool::Pool(size_t object_size, size_t initial_pool_size)
        : object_size(object_size), slab_size(initial_pool_size) {
    AllocateNewSlab();
}

Pool::~Pool() {
    std::free(current_slab);

    for (char* slab : slabs) {
        std::free(slab);
    }
}

Pool::Pool(Pool&& other) noexcept
        : object_size{other.object_size}, slab_size{other.slab_size},
          current_slab{std::exchange(other.current_slab, nullptr)},
          current_ptr{std::exchange(other.current_ptr, nullptr)},
          remaining{std::exchange(other.remaining, 0)}, slabs{std::move(other.slabs)} {}

Pool& Pool::operator=(Pool&& other) noexcept {
    using std::swap;
    swap(object_size, other.object_size);
    swap(slab_size, other.slab_size);
    swap(current_slab, other.current_slab);
    swap(current_ptr, other.current_ptr);
    swap(remaining, other.remaining);
    swap(slabs, other.slabs);
    return *this;
}

void* Pool::Alloc() {
    if (remaining == 0) {
        slabs.push_back(current_slab);
        AllocateNewSlab();
    }

    void* ret = static_cast<void*>(current_ptr);
    current_ptr += object_size;
    remaining--;

    return ret;
}

void Pool::AllocateNewSlab() {
    current_slab = static_cast<char*>(std::malloc(object_size * slab_size));
    current_ptr = current_slab;
    remaining = slab_size;
}

}  // namespace Dynarmic::Common

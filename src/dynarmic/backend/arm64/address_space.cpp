/* This file is part of the dynarmic project.
 * Copyright (c) 2022 MerryMage
 * SPDX-License-Identifier: 0BSD
 */

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstring>
#include <functional>

#include <mcl/bit_cast.hpp>

#include "dynarmic/backend/arm64/a64_address_space.h"
#include "dynarmic/backend/arm64/a64_jitstate.h"
#include "dynarmic/backend/arm64/abi.h"
#include "dynarmic/backend/arm64/devirtualize.h"
#include "dynarmic/backend/arm64/emit_arm64.h"
#include "dynarmic/backend/arm64/reg_alloc.h"
#include "dynarmic/backend/arm64/stack_layout.h"
#include "dynarmic/common/cast_util.h"
#include "dynarmic/common/fp/fpcr.h"
#include "dynarmic/common/llvm_disassemble.h"
#include "dynarmic/interface/exclusive_monitor.h"

namespace Dynarmic::Backend::Arm64 {

static u32 EncodeBlockBranch(CodePtr patch, CodePtr target) {
    u32 instruction;
    oaknut::CodeGenerator branch{&instruction, reinterpret_cast<u32*>(patch)};
    branch.B(static_cast<const void*>(target));
    return instruction;
}

AddressSpace::AddressSpace(size_t code_cache_size)
        : code_cache_size(code_cache_size)
        , mem(code_cache_size)
        , code(mem.ptr(), mem.ptr())
        , fastmem_manager(exception_handler) {
    // Mixed descriptor bits keep this large metadata index compact without
    // clustering aligned guest addresses in the power-of-two bucket table.
    block_descriptors.max_load_factor(0.8f);
    ASSERT_MSG(code_cache_size <= 128 * 1024 * 1024, "code_cache_size > 128 MiB not currently supported");

    exception_handler.Register(mem, code_cache_size);
    exception_handler.SetFastmemCallback([this](u64 host_pc) {
        return FastmemCallback(host_pc);
    });
}

AddressSpace::~AddressSpace() = default;

CodePtr AddressSpace::Get(IR::LocationDescriptor descriptor) const {
    if (const auto iter = block_descriptors.find(descriptor); iter != block_descriptors.end()) {
        return DecodeEntry(iter->second.entry_offset);
    }
    return nullptr;
}

u32 AddressSpace::EncodeEntry(CodePtr entry) const {
    // Emit places scratch output into mem before publication. A32 tiered
    // trampolines use code.xptr(), which also points into this allocation.
    const auto offset = reinterpret_cast<size_t>(entry) - reinterpret_cast<size_t>(mem.ptr());
    ASSERT(offset < code_cache_size);
    return static_cast<u32>(offset);
}

CodePtr AddressSpace::DecodeEntry(u32 offset) const {
    return offset == invalid_block_reference ? nullptr : reinterpret_cast<CodePtr>(mem.ptr()) + offset;
}

const AddressSpace::CodeIndex* AddressSpace::FindCodeIndex(CodePtr address) const {
    if (code_segments.empty())
        return &code_indexes.front();
    const auto segment = code_segment_index(address);
    return segment ? &code_indexes[*segment] : nullptr;
}

std::optional<IR::LocationDescriptor> AddressSpace::ReverseGetLocation(CodePtr host_pc) {
    if (const auto* block = ReverseGetBlock(host_pc))
        return block->location;
    return std::nullopt;
}

CodePtr AddressSpace::ReverseGetEntryPoint(CodePtr host_pc) {
    const auto* block = ReverseGetBlock(host_pc);
    return block ? block->info.entry_point : nullptr;
}

const AddressSpace::CodeIndex::Block* AddressSpace::ReverseGetBlock(CodePtr host_pc) const {
    const auto* index = FindCodeIndex(host_pc);
    if (index) {
        if (!code_segments.empty()) {
            const auto segment = *code_segment_index(host_pc);
            const auto offset = static_cast<size_t>(host_pc - code_segments[segment].begin);
            const auto chunk = offset / ColdCodeLayout::chunk_bytes;
            if (chunk < index->cold_owners.size()) {
                const auto& owners = index->cold_owners[chunk];
                const auto within = static_cast<u32>(offset % ColdCodeLayout::chunk_bytes);
                const auto found = std::lower_bound(owners.begin(), owners.end(), within,
                    [](const auto& owner, u32 value) { return owner.offset > value; });
                if (found != owners.end()) {
                    const auto& block = index->blocks[found->block_index];
                    if (within - found->offset < block.info.size - block.info.hot_size)
                        return &block;
                }
            }
        }
        const auto it = std::upper_bound(index->blocks.begin(), index->blocks.end(), host_pc,
            [](CodePtr address, const auto& block) { return std::less<CodePtr>{}(address, block.info.entry_point); });
        if (it != index->blocks.begin())
            return &*std::prev(it);
    }
    return nullptr;
}

CodePtr AddressSpace::GetOrEmit(IR::LocationDescriptor descriptor) {
    if (CodePtr block_entry = Get(descriptor)) {
        return block_entry;
    }

    EnsureEmissionSpace();
    const auto translation_started = std::chrono::steady_clock::now();
    IR::Block ir_block = GenerateIR(descriptor);
    const CachedBlockInfo& block_info = Emit(ir_block).cached_info;
    const auto translation_nanoseconds = static_cast<u64>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now() - translation_started).count());
    // Notify only once native code is linked, synchronized and indexed. The
    // optimized IR remains alive for clients of the existing portable codec.
    CodeTranslationCompleted(ir_block, translation_nanoseconds);
    return block_info.entry_point;
}

CodePtr AddressSpace::GetOrEmit(IR::LocationDescriptor descriptor, StackLayout& stack) {
    const auto generation = cache_generation;
    const auto entry_point = GetOrEmit(descriptor);
    if (generation != cache_generation) {
        // A demand miss can recycle code while Run is still on the stack.
        // Return predictions contain raw code pointers into that recycled
        // mapping; send them through dispatch before using the new code.
        for (auto& entry : stack.rsb) {
            entry.code_ptr = mcl::bit_cast<u64>(prelude_info.return_to_dispatcher);
        }
    }
    return entry_point;
}

void AddressSpace::InvalidateBasicBlocks(const tsl::robin_set<IR::LocationDescriptor>& descriptors) {
    // A range request can cover data or code that was never translated.
    // Keep dispatch predictions and executable permissions in that case.
    if (descriptors.empty()) {
        return;
    }
    if (fast_dispatch_cache) {
        fast_dispatch_cache->Clear();
    }
    UnprotectCodeMemory();

    for (const auto& descriptor : descriptors) {
        const auto iter = block_descriptors.find(descriptor);
        if (iter == block_descriptors.end() || iter->second.entry_offset == invalid_block_reference) {
            continue;
        }

        // Unlink before removal because InvalidateBasicBlocks can be called within a fastmem callback,
        // and the currently executing block may have references to itself which need to be unlinked.
        RelinkReferences(iter->second.head, nullptr);
        iter.value().entry_offset = invalid_block_reference;
        if (iter->second.head == invalid_block_reference)
            block_descriptors.erase(iter);
    }

    ProtectCodeMemory();
}

void AddressSpace::ClearCache() {
    ++cache_generation;
    if (fast_dispatch_cache) {
        fast_dispatch_cache->Clear();
    }
    block_descriptors.clear();
    for (auto& index : code_indexes)
        index = {};
    reset_code_segments();
    std::vector<BlockReference>{}.swap(block_references);
    free_block_reference = invalid_block_reference;
    code.set_offset(prelude_info.end_of_prelude);
    if (!code_segments.empty())
        ResetColdCodeLayout();
}

void AddressSpace::EnableSegmentedCache() {
    code.align(16);
    prelude_info.end_of_prelude = code.offset();
    initialize_code_segments(code.xptr<CodePtr>(), GetRemainingSize());
    code_indexes.resize(code_segments.size());
    emission_buffer = std::make_unique_for_overwrite<u32[]>(code_cache_size / sizeof(u32));
    ResetColdCodeLayout();
}

void AddressSpace::ResetColdCodeLayout() {
    const auto& segment = code_segments[current_segment];
    cold_code.Reset(segment.begin, segment.end);
}

void AddressSpace::PlaceBlock(EmittedBlockInfo& info, const void* canonical_code) {
    if (code_segments.empty()) {
        info.entry_point = code.xptr<CodePtr>();
        std::memcpy(info.entry_point, canonical_code, info.size);
        code.set_offset(code.offset() + static_cast<std::ptrdiff_t>(info.size));
        return;
    }
    // Keep large canonical images contiguous; splitting uses imm19 branches.
    const auto hot_size = info.size + sizeof(u32) > ColdCodeLayout::chunk_bytes
        ? info.size : (info.hot_size ? info.hot_size : info.size);
    const auto cold_size = info.size - hot_size;
    const auto placement = cold_code.Allocate(hot_size, cold_size);
    info.entry_point = placement.hot;
    info.hot_size = static_cast<u32>(hot_size);
    info.cold_offset = cold_size ? static_cast<u32>(placement.cold - placement.hot) : 0;
    const auto* bytes = static_cast<const std::byte*>(canonical_code);
    std::memcpy(placement.hot, bytes, hot_size);
    if (cold_size)
        std::memcpy(placement.cold, bytes + hot_size, cold_size);
    code.set_xptr(reinterpret_cast<u32*>(placement.hot + hot_size));
}

void AddressSpace::RetireCodeIndex(
        std::size_t segment, const tsl::robin_set<IR::LocationDescriptor>& locations) {
    ++cache_generation;
    if (fast_dispatch_cache)
        fast_dispatch_cache->Clear();
    const auto& retired = code_segments[segment];
    // Remove sources before destroying their immutable relocation buffers.
    // Incoming references from surviving segments remain available for relinking.
    for (auto it = block_descriptors.begin(); it != block_descriptors.end();) {
        auto* link = &it.value().head;
        while (*link != invalid_block_reference) {
            auto& source = block_references[*link];
            if (source.entry_point >= retired.begin && source.entry_point < retired.end) {
                const auto index = *link;
                *link = source.next;
                source.next = free_block_reference;
                free_block_reference = index;
            } else {
                link = &source.next;
            }
        }
        if (it->second.head == invalid_block_reference && it->second.entry_offset == invalid_block_reference)
            it = block_descriptors.erase(it);
        else
            ++it;
    }
    for (auto location : locations) {
        const auto iter = block_descriptors.find(location);
        if (iter == block_descriptors.end())
            continue;
        RelinkReferences(iter->second.head, nullptr);
        iter.value().entry_offset = invalid_block_reference;
        if (iter->second.head == invalid_block_reference)
            block_descriptors.erase(iter);
    }
    code_indexes[segment] = {};
}

void AddressSpace::DumpDisassembly() const {
    const auto dump = [](u32* begin, u32* end) {
        for (auto* ptr = begin; ptr < end; ++ptr)
            std::printf("%s", Common::DisassembleAArch64(*ptr, mcl::bit_cast<u64>(ptr)).c_str());
    };
    if (code_segments.empty()) {
        dump(mem.ptr(), code.xptr<u32*>());
    } else {
        dump(mem.ptr(), mem.ptr() + prelude_info.end_of_prelude / sizeof(u32));
        for (const auto& segment : code_segments)
            dump(reinterpret_cast<u32*>(segment.begin),
                 reinterpret_cast<u32*>(segment.begin + segment.used_bytes));
    }
}

size_t AddressSpace::GetCodeCacheUsed() const {
    return code_segments.empty() ? static_cast<size_t>(code.offset())
                                : prelude_info.end_of_prelude + live_allocated_code_bytes;
}

size_t AddressSpace::GetRemainingSize() {
    return code_segments.empty() ? code_cache_size - static_cast<size_t>(code.offset())
                                : cold_code.Remaining();
}

void AddressSpace::EnsureEmissionSpace() {
    if (GetRemainingSize() < 1024 * 1024) {
        ClearCache();
    }
}

AddressSpace::BlockPublication AddressSpace::Emit(IR::Block& block) {
    if (!reg_alloc_storage)
        reg_alloc_storage = std::make_unique<RegAllocStorage>();
    EnsureEmissionSpace();

    UnprotectCodeMemory();

    oaknut::CodeGenerator scratch{emission_buffer.get(), emission_buffer.get()};
    auto& emitter = code_segments.empty() ? code : scratch;
    EmittedBlockInfo block_info = EmitArm64(emitter, block, GetEmitConfig(), fastmem_manager,
                                           *reg_alloc_storage,
                                           std::move(emission_relocations));
    CaptureEmittedBlock(block, block_info);
    if (!code_segments.empty())
        PlaceBlock(block_info, block_info.entry_point);
    const auto publication = PublishBlock(block.Location(), std::move(block_info));
    RegisterNewBasicBlock(block, publication.cached_info);
    return publication;
}

AddressSpace::BlockPublication AddressSpace::PublishBlock(IR::LocationDescriptor location, EmittedBlockInfo block_info,
                                                        std::span<const Relocation> fixed_relocations) {
    auto& index = code_indexes[current_segment];
    // Grow before installing incoming references. These owners move without
    // moving the map buffers, while ordinals remain stable across growth.
    auto extra_index = CachedBlockInfo::no_extra;
    if (!block_info.block_relocations.empty() || !block_info.fastmem_patch_info.empty()) {
        ASSERT(index.extras.size() < CachedBlockInfo::no_extra);
        extra_index = static_cast<u32>(index.extras.size());
        index.extras.emplace_back();
    }
    const CodePtr published_entry = PublishEntry(location, block_info.entry_point);
    block_descriptors[location].entry_offset = EncodeEntry(published_entry);
    auto& blocks = index.blocks;
    ASSERT(blocks.empty() ||
           std::less<CodePtr>{}(blocks.back().info.entry_point, block_info.entry_point));
    Link(block_info, fixed_relocations.empty() ? std::span<const Relocation>{block_info.relocations} : fixed_relocations);
    // Prelude callback targets are fixed after initial linking. Retain only
    // block links and fastmem sites, which are needed for later patching.
    RecycleEmissionRelocations(block_info.relocations);
    // The cache owns relocation metadata. Move it once instead of copying
    // its per-block containers into the index and back to the dispatcher.
    // Appending keeps cold-owner ordinals stable across vector growth.
    if (extra_index != CachedBlockInfo::no_extra) {
        auto& extra = index.extras[extra_index];
        extra.block_relocations = std::move(block_info.block_relocations);
        extra.fastmem_patch_info = std::move(block_info.fastmem_patch_info);
    }
    blocks.push_back({location, CachedBlockInfo{std::move(block_info), extra_index}});
    const CachedBlockInfo& cached_info = blocks.back().info;
    if (cached_info.cold_offset) {
        const auto offset = static_cast<size_t>(cached_info.CodeAddress(cached_info.hot_size) -
                                              code_segments[current_segment].begin);
        const auto chunk = offset / ColdCodeLayout::chunk_bytes;
        index.cold_owners.resize(std::max(index.cold_owners.size(), chunk + 1));
        index.cold_owners[chunk].push_back({static_cast<u32>(offset % ColdCodeLayout::chunk_bytes),
            static_cast<u32>(blocks.size() - 1)});
    }

    if (!defer_block_linking)
        RelinkForDescriptor(location, published_entry);

    const auto hot_size = cached_info.cold_offset ? cached_info.hot_size : cached_info.size;
    if (cached_info.cold_offset) {
        // Both fragments are new and remain unpublished until the complete
        // maintenance sequence returns, including tiered entry publication.
        mem.invalidate_pair(reinterpret_cast<u32*>(cached_info.entry_point), hot_size,
                            reinterpret_cast<u32*>(cached_info.CodeAddress(cached_info.hot_size)),
                            cached_info.size - cached_info.hot_size);
    } else {
        mem.invalidate(reinterpret_cast<u32*>(cached_info.entry_point), hot_size);
    }
    FinishEntryPublication(location, cached_info.entry_point);
    if (!code_segments.empty()) {
        cold_code.CommitHot(code.xptr<CodePtr>());
        update_active_segment_usage(cold_code.UsedEnd());
        touch_code_segment(cached_info.entry_point);
    }
    ProtectCodeMemory();

    return {cached_info, published_entry};
}

void AddressSpace::RecycleEmissionRelocations(std::vector<Relocation>& relocations) {
    // Fixed offsets are temporary. Reuse one workspace instead of retaining
    // capacity in each published block; templates already own their copy.
    relocations.clear();
    if (relocations.capacity() > emission_relocations.capacity())
        emission_relocations.swap(relocations);
    std::vector<Relocation>{}.swap(relocations);
}

void AddressSpace::Link(const EmittedBlockInfo& block_info, std::span<const Relocation> fixed_relocations) {
    using namespace oaknut;
    using namespace oaknut::util;

    // All prelude relocations have the same encoding apart from B versus BL.
    // Resolve their destinations through one immutable table instead of a
    // separate encoder branch for every callback on each template import.
    static constexpr auto prelude_targets = [] {
        std::array<void* PreludeInfo::*, static_cast<size_t>(LinkTarget::BlockConditionalBranch)> targets{};
        targets[static_cast<size_t>(LinkTarget::ReturnToDispatcher)] = &PreludeInfo::return_to_dispatcher;
        targets[static_cast<size_t>(LinkTarget::ReturnFromRunCode)] = &PreludeInfo::return_from_run_code;
        targets[static_cast<size_t>(LinkTarget::ReadMemory8)] = &PreludeInfo::read_memory_8;
        targets[static_cast<size_t>(LinkTarget::ReadMemory16)] = &PreludeInfo::read_memory_16;
        targets[static_cast<size_t>(LinkTarget::ReadMemory32)] = &PreludeInfo::read_memory_32;
        targets[static_cast<size_t>(LinkTarget::ReadMemory64)] = &PreludeInfo::read_memory_64;
        targets[static_cast<size_t>(LinkTarget::ReadMemory128)] = &PreludeInfo::read_memory_128;
        targets[static_cast<size_t>(LinkTarget::WrappedReadMemory8)] = &PreludeInfo::wrapped_read_memory_8;
        targets[static_cast<size_t>(LinkTarget::WrappedReadMemory16)] = &PreludeInfo::wrapped_read_memory_16;
        targets[static_cast<size_t>(LinkTarget::WrappedReadMemory32)] = &PreludeInfo::wrapped_read_memory_32;
        targets[static_cast<size_t>(LinkTarget::WrappedReadMemory64)] = &PreludeInfo::wrapped_read_memory_64;
        targets[static_cast<size_t>(LinkTarget::WrappedReadMemory128)] = &PreludeInfo::wrapped_read_memory_128;
        targets[static_cast<size_t>(LinkTarget::ExclusiveReadMemory8)] = &PreludeInfo::exclusive_read_memory_8;
        targets[static_cast<size_t>(LinkTarget::ExclusiveReadMemory16)] = &PreludeInfo::exclusive_read_memory_16;
        targets[static_cast<size_t>(LinkTarget::ExclusiveReadMemory32)] = &PreludeInfo::exclusive_read_memory_32;
        targets[static_cast<size_t>(LinkTarget::ExclusiveReadMemory64)] = &PreludeInfo::exclusive_read_memory_64;
        targets[static_cast<size_t>(LinkTarget::ExclusiveReadMemory128)] = &PreludeInfo::exclusive_read_memory_128;
        targets[static_cast<size_t>(LinkTarget::WriteMemory8)] = &PreludeInfo::write_memory_8;
        targets[static_cast<size_t>(LinkTarget::WriteMemory16)] = &PreludeInfo::write_memory_16;
        targets[static_cast<size_t>(LinkTarget::WriteMemory32)] = &PreludeInfo::write_memory_32;
        targets[static_cast<size_t>(LinkTarget::WriteMemory64)] = &PreludeInfo::write_memory_64;
        targets[static_cast<size_t>(LinkTarget::WriteMemory128)] = &PreludeInfo::write_memory_128;
        targets[static_cast<size_t>(LinkTarget::SwapMemory8)] = &PreludeInfo::swap_memory_8;
        targets[static_cast<size_t>(LinkTarget::SwapMemory32)] = &PreludeInfo::swap_memory_32;
        targets[static_cast<size_t>(LinkTarget::WrappedWriteMemory8)] = &PreludeInfo::wrapped_write_memory_8;
        targets[static_cast<size_t>(LinkTarget::WrappedWriteMemory16)] = &PreludeInfo::wrapped_write_memory_16;
        targets[static_cast<size_t>(LinkTarget::WrappedWriteMemory32)] = &PreludeInfo::wrapped_write_memory_32;
        targets[static_cast<size_t>(LinkTarget::WrappedWriteMemory64)] = &PreludeInfo::wrapped_write_memory_64;
        targets[static_cast<size_t>(LinkTarget::WrappedWriteMemory128)] = &PreludeInfo::wrapped_write_memory_128;
        targets[static_cast<size_t>(LinkTarget::ExclusiveWriteMemory8)] = &PreludeInfo::exclusive_write_memory_8;
        targets[static_cast<size_t>(LinkTarget::ExclusiveWriteMemory16)] = &PreludeInfo::exclusive_write_memory_16;
        targets[static_cast<size_t>(LinkTarget::ExclusiveWriteMemory32)] = &PreludeInfo::exclusive_write_memory_32;
        targets[static_cast<size_t>(LinkTarget::ExclusiveWriteMemory64)] = &PreludeInfo::exclusive_write_memory_64;
        targets[static_cast<size_t>(LinkTarget::ExclusiveWriteMemory128)] = &PreludeInfo::exclusive_write_memory_128;
        targets[static_cast<size_t>(LinkTarget::CallSVC)] = &PreludeInfo::call_svc;
        targets[static_cast<size_t>(LinkTarget::ExceptionRaised)] = &PreludeInfo::exception_raised;
        targets[static_cast<size_t>(LinkTarget::InstructionSynchronizationBarrierRaised)] = &PreludeInfo::isb_raised;
        targets[static_cast<size_t>(LinkTarget::InstructionCacheOperationRaised)] = &PreludeInfo::ic_raised;
        targets[static_cast<size_t>(LinkTarget::DataCacheOperationRaised)] = &PreludeInfo::dc_raised;
        targets[static_cast<size_t>(LinkTarget::GetCNTPCT)] = &PreludeInfo::get_cntpct;
        targets[static_cast<size_t>(LinkTarget::AddTicks)] = &PreludeInfo::add_ticks;
        targets[static_cast<size_t>(LinkTarget::GetTicksRemaining)] = &PreludeInfo::get_ticks_remaining;
        return targets;
    }();
    static_assert(std::all_of(prelude_targets.begin(), prelude_targets.end(), [](auto member) { return member != nullptr; }));
    CodeGenerator c{mem.ptr(), mem.ptr()};
    for (auto [ptr_offset, target, block_offset] : fixed_relocations) {
        c.set_xptr(reinterpret_cast<u32*>(block_info.CodeAddress(ptr_offset)));
        const auto target_index = static_cast<size_t>(target);
        if (target_index < prelude_targets.size()) {
            const auto destination = prelude_info.*prelude_targets[target_index];
            if (target_index <= static_cast<size_t>(LinkTarget::ReturnFromRunCode))
                c.B(destination);
            else
                c.BL(destination);
            continue;
        }
        switch (target) {
        case LinkTarget::BlockConditionalBranch: {
            const auto displacement = block_info.CodeAddress(block_offset) - block_info.CodeAddress(ptr_offset);
            const auto word = *c.wptr<u32*>();
            c.dw((word & 0xff00001fU) | ((static_cast<u32>(displacement / 4) & 0x7ffffU) << 5));
            break;
        }
        case LinkTarget::BlockBranch:
            c.B(static_cast<const void*>(block_info.CodeAddress(block_offset)));
            break;
        default:
            ASSERT_FALSE("Invalid relocation target");
        }
    }

    for (const auto& [target_descriptor, sites] : block_info.BlockRelocations()) {
        const std::span list{sites.data(), sites.size()};
        auto& target = block_descriptors.try_emplace(target_descriptor).first.value();
        auto& head = target.head;
        if (free_block_reference == invalid_block_reference) {
            const auto index = static_cast<u32>(block_references.size());
            block_references.push_back({block_info.entry_point, list, head});
            head = index;
        } else {
            const auto index = free_block_reference;
            free_block_reference = block_references[index].next;
            block_references[index] = {block_info.entry_point, list, head};
            head = index;
        }
        LinkBlockLinks(block_info.entry_point, DecodeEntry(target.entry_offset), list);
    }
}

template<bool Synchronize>
void AddressSpace::LinkBlockLinks(const CodePtr entry_point, const CodePtr target_ptr, std::span<const BlockRelocation> block_relocations_list) {
    using namespace oaknut;
    using namespace oaknut::util;

    CodePtr modified_begin = block_relocations_list.empty() ? entry_point : entry_point + block_relocations_list.front().code_offset;
    CodePtr modified_end = modified_begin;
    bool modified = false;
    for (auto [ptr_offset, type] : block_relocations_list) {
        CodeGenerator c{mem.ptr(), mem.ptr()};
        c.set_xptr(reinterpret_cast<u32*>(entry_point + ptr_offset));

        switch (type) {
        case BlockRelocationType::Branch:
            if constexpr (Synchronize) {
                auto* word = reinterpret_cast<u32*>(entry_point + ptr_offset);
                const auto instruction = target_ptr ? EncodeBlockBranch(entry_point + ptr_offset, target_ptr) : 0xd503201fU;
                // Incoming source blocks have already been synchronized. The
                // active-executor pass may have published this exact B before
                // the quiescent pass gets here; do not republish it.
                if (std::atomic_ref<u32>{*word}.load(std::memory_order_relaxed) == instruction)
                    continue;
                c.dw(instruction);
                break;
            }
            if (target_ptr) {
                c.B((void*)target_ptr);
            } else {
                c.NOP();
            }
            break;
        case BlockRelocationType::MoveToScratch1:
            if (target_ptr) {
                c.ADRL(Xscratch1, (void*)target_ptr);
            } else {
                c.ADRL(Xscratch1, prelude_info.return_to_dispatcher);
            }
            break;
        default:
            ASSERT_FALSE("Invalid BlockRelocationType");
        }
        if constexpr (Synchronize) {
            modified = true;
            const auto begin = entry_point + ptr_offset;
            const auto end = c.xptr<CodePtr>();
            modified_begin = std::min(modified_begin, begin);
            modified_end = std::max(modified_end, end);
        }
    }
    if constexpr (Synchronize) {
        if (!modified)
            return;
        // Relinking changes only these instructions. Keep Oaknut's complete
        // cache-maintenance sequence, including multi-instruction ADRL sites.
        mem.invalidate(reinterpret_cast<u32*>(modified_begin), static_cast<size_t>(modified_end - modified_begin));
    }
}

bool AddressSpace::RelinkBranchesForDescriptor(IR::LocationDescriptor target_descriptor) {
#if !defined(DYNARMIC_ENABLE_NO_EXECUTE_SUPPORT) && !defined(__APPLE__) && !defined(__OpenBSD__)
    // The target's cache maintenance has completed before this publication.
    // AArch64 permits concurrent NOP/B replacement: an executor may take
    // either the correct dispatcher fallback or the synchronized new target.
    // ADRL is a multi-instruction update and still requires quiescence.
    const auto target = block_descriptors.find(target_descriptor);
    if (target == block_descriptors.end() || target->second.entry_offset == invalid_block_reference)
        return false;
    const auto target_ptr = DecodeEntry(target->second.entry_offset);
    bool deferred_address_links = false;
    for (auto index = target->second.head; index != invalid_block_reference; index = block_references[index].next) {
        const auto& reference = block_references[index];
        for (const auto [offset, type] : reference.relocations) {
            if (type != BlockRelocationType::Branch) {
                deferred_address_links = true;
                continue;
            }
            const auto patch = reference.entry_point + offset;
            const auto instruction = EncodeBlockBranch(patch, target_ptr);
            if (std::atomic_ref<u32>{*reinterpret_cast<u32*>(patch)}.load(std::memory_order_relaxed) != instruction)
                PublishBranch(patch, target_ptr);
        }
    }
    // Sources linked after this pass see the already published target in Get().
    return deferred_address_links;
#else
    // Mappings that change executable permissions retain deferred linking.
    (void)target_descriptor;
    return true;
#endif
}

void AddressSpace::PublishBranch(CodePtr patch, CodePtr target) {
    auto* word = reinterpret_cast<u32*>(patch);
    const auto instruction = EncodeBlockBranch(patch, target);
    static_assert(std::atomic_ref<u32>::is_always_lock_free);
    static_assert(std::atomic_ref<u32>::required_alignment <= alignof(u32));
    // Reuse AArch64's permitted concurrent B replacement, as for block links.
    std::atomic_ref<u32>{*word}.store(instruction, std::memory_order_release);
    mem.invalidate(word, sizeof(u32));
}

void AddressSpace::RelinkForDescriptor(IR::LocationDescriptor target_descriptor, CodePtr target_ptr) {
    const auto target = block_descriptors.find(target_descriptor);
    if (target != block_descriptors.end())
        RelinkReferences(target->second.head, target_ptr);
}

void AddressSpace::RelinkForDescriptor(IR::LocationDescriptor target_descriptor) {
    const auto target = block_descriptors.find(target_descriptor);
    if (target != block_descriptors.end())
        RelinkReferences(target->second.head, DecodeEntry(target->second.entry_offset));
}

void AddressSpace::RelinkReferences(u32 head, CodePtr target_ptr) {
    for (auto index = head; index != invalid_block_reference; index = block_references[index].next) {
        const auto& reference = block_references[index];
        LinkBlockLinks<true>(reference.entry_point, target_ptr, reference.relocations);
    }
}

FakeCall AddressSpace::FastmemCallback(u64 host_pc) {
    {
        const auto host_ptr = mcl::bit_cast<CodePtr>(host_pc);

        const auto* block = ReverseGetBlock(host_ptr);
        if (!block) {
            goto fail;
        }

        const auto& info = block->info;
        if (info.extra_index == CachedBlockInfo::no_extra) {
            goto fail;
        }
        const auto& patch_info = FindCodeIndex(host_ptr)->extras[info.extra_index].fastmem_patch_info;
        const auto patch_entry = patch_info.find(host_ptr - info.entry_point);
        if (patch_entry == patch_info.end()) {
            goto fail;
        }

        const auto fc = patch_entry->second.fc;

        if (patch_entry->second.recompile) {
            const auto marker = patch_entry->second.marker;
            fastmem_manager.MarkDoNotFastmem(marker);
            InvalidateBasicBlocks({std::get<0>(marker)});
        }

        return fc;
    }

fail:
    fmt::print("dynarmic: Segfault happened within JITted code at host_pc = {:016x}\n", host_pc);
    fmt::print("Segfault wasn't at a fastmem patch location!\n");
    ASSERT_FALSE("segfault");
}

}  // namespace Dynarmic::Backend::Arm64

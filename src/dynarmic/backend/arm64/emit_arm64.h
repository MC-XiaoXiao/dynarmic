/* This file is part of the dynarmic project.
 * Copyright (c) 2022 MerryMage
 * SPDX-License-Identifier: 0BSD
 */

#pragma once

#include <array>
#include <cstddef>
#include <memory>
#include <vector>

#include <boost/container/flat_map.hpp>
#include <boost/container/small_vector.hpp>
#include <mcl/stdint.hpp>

#include "dynarmic/backend/arm64/fastmem.h"
#include "dynarmic/interface/A32/coprocessor.h"
#include "dynarmic/interface/optimization_flags.h"
#include "dynarmic/ir/location_descriptor.h"

namespace oaknut {
struct CodeGenerator;
struct Label;
}  // namespace oaknut

namespace Dynarmic::FP {
class FPCR;
}  // namespace Dynarmic::FP

namespace Dynarmic::IR {
class Block;
class Inst;
enum class Cond;
enum class Opcode;
}  // namespace Dynarmic::IR

namespace Dynarmic::Backend::Arm64 {

struct EmitContext;
struct RegAllocStorage;

using CodePtr = std::byte*;

enum class LinkTarget {
    ReturnToDispatcher,
    ReturnFromRunCode,
    ReadMemory8,
    ReadMemory16,
    ReadMemory32,
    ReadMemory64,
    ReadMemory128,
    WrappedReadMemory8,
    WrappedReadMemory16,
    WrappedReadMemory32,
    WrappedReadMemory64,
    WrappedReadMemory128,
    ExclusiveReadMemory8,
    ExclusiveReadMemory16,
    ExclusiveReadMemory32,
    ExclusiveReadMemory64,
    ExclusiveReadMemory128,
    WriteMemory8,
    WriteMemory16,
    WriteMemory32,
    WriteMemory64,
    WriteMemory128,
    SwapMemory8,
    SwapMemory32,
    WrappedWriteMemory8,
    WrappedWriteMemory16,
    WrappedWriteMemory32,
    WrappedWriteMemory64,
    WrappedWriteMemory128,
    ExclusiveWriteMemory8,
    ExclusiveWriteMemory16,
    ExclusiveWriteMemory32,
    ExclusiveWriteMemory64,
    ExclusiveWriteMemory128,
    CallSVC,
    ExceptionRaised,
    InstructionSynchronizationBarrierRaised,
    InstructionCacheOperationRaised,
    DataCacheOperationRaised,
    GetCNTPCT,
    AddTicks,
    GetTicksRemaining,
    BlockConditionalBranch,
    BlockBranch,
};

struct Relocation {
    u32 code_offset;
    LinkTarget target;
    u32 block_offset{};
};

enum class BlockRelocationType {
    Branch,
    MoveToScratch1,
};

struct BlockRelocation {
    u32 code_offset;
    BlockRelocationType type;
};

struct BlockCodeLayout {
    CodePtr entry_point;
    size_t size;
    u32 hot_size{};
    u32 cold_offset{};
    CodePtr CodeAddress(std::ptrdiff_t offset) const {
        return entry_point + (cold_offset && offset >= hot_size
            ? cold_offset + offset - hot_size : offset);
    }
};

struct EmittedBlockInfo : BlockCodeLayout {
    std::vector<Relocation> relocations;
    // Each block has few link targets and fastmem sites. Flat maps avoid
    // embedding two hash-table control structures in every cached block.
    boost::container::flat_map<IR::LocationDescriptor, boost::container::small_vector<BlockRelocation, 1>> block_relocations;
    using BlockRelocationMap = decltype(block_relocations);
    // Emission builds a local map; imports share immutable metadata while
    // retaining their own independently patched executable bytes.
    std::shared_ptr<const BlockRelocationMap> shared_block_relocations;
    const BlockRelocationMap& BlockRelocations() const {
        return shared_block_relocations ? *shared_block_relocations : block_relocations;
    }
    boost::container::flat_map<std::ptrdiff_t, FastmemPatchInfo> fastmem_patch_info;
};

// Published code no longer needs the emitter's fixed-relocation workspace.
// Native templates already own their immutable block links; keep the uncommon
// mutable maps out of the append-only reverse index.
struct CachedBlockInfo : BlockCodeLayout {
    struct Extra {
        EmittedBlockInfo::BlockRelocationMap block_relocations;
        decltype(EmittedBlockInfo::fastmem_patch_info) fastmem_patch_info;
    };
    std::shared_ptr<const EmittedBlockInfo::BlockRelocationMap> shared_block_relocations;
    static constexpr u32 no_extra = ~u32{};
    u32 extra_index;

    CachedBlockInfo(EmittedBlockInfo&& info, u32 extra_index_)
        : BlockCodeLayout{info}, shared_block_relocations{std::move(info.shared_block_relocations)},
          extra_index{extra_index_} {}
};

struct EmitConfig {
    OptimizationFlag optimizations;
    bool HasOptimization(OptimizationFlag f) const { return (f & optimizations) != no_optimizations; }

    bool hook_isb;

    // System registers
    u64 cntfreq_el0;
    u32 ctr_el0;
    u32 dczid_el0;
    const u64* tpidrro_el0;
    u64* tpidr_el0;

    // Memory
    bool check_halt_on_memory_access;

    // Page table
    u64 page_table_pointer;
    u64 read_page_table_pointer;
    u64 page_table_link_pointer{};
    u64 read_page_table_link_pointer{};
    bool read_page_table_in_register{};
    bool page_table_links_are_bound{};
    size_t page_table_address_space_bits;
    int page_table_pointer_mask_bits;
    bool silently_mirror_page_table;
    bool absolute_offset_page_table;
    u8 detect_misaligned_access_via_page_table;
    bool only_detect_misalignment_via_page_table_on_page_boundary;

    // Fastmem
    std::optional<u64> fastmem_pointer;
    bool recompile_on_fastmem_failure;
    size_t fastmem_address_space_bits;
    bool silently_mirror_fastmem;

    // Timing
    bool wall_clock_cntpct;
    bool enable_cycle_counting;

    // Endianness
    bool always_little_endian;

    // Frontend specific callbacks
    FP::FPCR (*descriptor_to_fpcr)(const IR::LocationDescriptor& descriptor);
    oaknut::Label (*emit_cond)(oaknut::CodeGenerator& code, EmitContext& ctx, IR::Cond cond);
    void (*emit_condition_failed_terminal)(oaknut::CodeGenerator& code, EmitContext& ctx);
    void (*emit_terminal)(oaknut::CodeGenerator& code, EmitContext& ctx);
    void (*emit_check_memory_abort)(oaknut::CodeGenerator& code, EmitContext& ctx, IR::Inst* inst, oaknut::Label& end);

    // State offsets
    size_t state_nzcv_offset;
    size_t state_fpsr_offset;
    size_t state_exclusive_state_offset;

    // A32 specific
    std::array<std::shared_ptr<A32::Coprocessor>, 16> coprocessors{};
    bool coprocessor_user_arg_linked = false;
    bool shared_native_code = false;
    bool a32_sp_in_register = false;

    // Debugging
    bool very_verbose_debugging_output;
};

EmittedBlockInfo EmitArm64(oaknut::CodeGenerator& code, IR::Block& block, const EmitConfig& emit_conf, FastmemManager& fastmem_manager,
                          RegAllocStorage& reg_alloc_storage,
                          std::vector<Relocation> relocations = {});

template<IR::Opcode op>
void EmitIR(oaknut::CodeGenerator& code, EmitContext& ctx, IR::Inst* inst);
void EmitRelocation(oaknut::CodeGenerator& code, EmitContext& ctx, LinkTarget link_target);
void EmitReloadCachedRegisters(oaknut::CodeGenerator& code, const EmitContext& ctx);
void BindColdLabel(oaknut::CodeGenerator& code, EmitContext& ctx, oaknut::Label& label);
void RecordBlockBranch(oaknut::CodeGenerator& code, EmitContext& ctx,
                       const oaknut::Label& target, LinkTarget type);
void EmitA32ReloadStackPointer(oaknut::CodeGenerator& code);
void EmitBlockLinkRelocation(oaknut::CodeGenerator& code, EmitContext& ctx, const IR::LocationDescriptor& descriptor, BlockRelocationType type);
oaknut::Label EmitA32Cond(oaknut::CodeGenerator& code, EmitContext& ctx, IR::Cond cond);
oaknut::Label EmitA64Cond(oaknut::CodeGenerator& code, EmitContext& ctx, IR::Cond cond);
void EmitA32Terminal(oaknut::CodeGenerator& code, EmitContext& ctx);
void EmitA64Terminal(oaknut::CodeGenerator& code, EmitContext& ctx);
void EmitA32ConditionFailedTerminal(oaknut::CodeGenerator& code, EmitContext& ctx);
void EmitA64ConditionFailedTerminal(oaknut::CodeGenerator& code, EmitContext& ctx);
void EmitA32CheckMemoryAbort(oaknut::CodeGenerator& code, EmitContext& ctx, IR::Inst* inst, oaknut::Label& end);
void EmitA64CheckMemoryAbort(oaknut::CodeGenerator& code, EmitContext& ctx, IR::Inst* inst, oaknut::Label& end);

}  // namespace Dynarmic::Backend::Arm64

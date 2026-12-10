/* This file is part of the dynarmic project.
 * Copyright (c) 2022 MerryMage
 * SPDX-License-Identifier: 0BSD
 */

#include "dynarmic/backend/arm64/a32_address_space.h"

#include <algorithm>
#include <atomic>
#include <cstring>
#include <utility>
#include <mcl/scope_exit.hpp>

#include "dynarmic/backend/arm64/a32_jitstate.h"
#include "dynarmic/backend/arm64/a32_native_code_template.h"
#include "dynarmic/backend/arm64/a32_ir_translator.h"
#include "dynarmic/backend/arm64/a32_memory_execution_scope.h"
#include "dynarmic/backend/arm64/abi.h"
#include "dynarmic/backend/arm64/devirtualize.h"
#include "dynarmic/backend/arm64/emit_arm64.h"
#include "dynarmic/backend/arm64/reg_alloc.h"
#include "dynarmic/backend/arm64/stack_layout.h"
#include "dynarmic/common/cast_util.h"
#include "dynarmic/common/fp/fpcr.h"
#include "dynarmic/frontend/A32/a32_location_descriptor.h"
#include "dynarmic/frontend/A32/translate/a32_translate.h"
#include "dynarmic/interface/A32/config.h"
#include "dynarmic/interface/exclusive_monitor.h"
#include "dynarmic/ir/opt/passes.h"

namespace Dynarmic::Backend::Arm64 {

// Keep the existing devirtualized function target, but obtain its compatible
// this pointer from the active executor when runtime links are configured.
static void EmitCallbackArgument(oaknut::CodeGenerator& code, const DevirtualizedCall& info,
                                 u64 original_this, bool linked, oaknut::Label& l_this) {
    using namespace oaknut::util;
    if (!linked) {
        code.LDR(X0, l_this);
        return;
    }
    code.LDR(X0, Xstate, offsetof(A32JitState, callbacks_link));
    code.LDAR(X0, X0);
    if (const auto adjustment = info.this_ptr - original_this) {
        code.MOV(Xscratch0, adjustment);
        code.ADD(X0, X0, Xscratch0);
    }
}

static void EmitRuntimeConfigArgument(oaknut::CodeGenerator& code, const A32::UserConfig& conf,
                                      oaknut::Label& l_this) {
    using namespace oaknut::util;
    if (conf.runtime_config_link) {
        code.LDR(X0, Xstate, offsetof(A32JitState, runtime_config_link));
        code.LDAR(X0, X0);
    } else {
        code.LDR(X0, l_this);
    }
}

template<auto mfp, typename T>
static void* EmitCallTrampoline(oaknut::CodeGenerator& code, T* this_, bool linked) {
    using namespace oaknut::util;

    const auto info = Devirtualize<mfp>(this_);

    oaknut::Label l_addr, l_this;

    void* target = code.xptr<void*>();
    EmitCallbackArgument(code, info, mcl::bit_cast<u64>(this_), linked, l_this);
    code.LDR(Xscratch0, l_addr);
    code.BR(Xscratch0);

    code.align(8);
    if (!linked) {
        code.l(l_this);
        code.dx(info.this_ptr);
    }
    code.l(l_addr);
    code.dx(info.fn_ptr);

    return target;
}

template<auto mfp, typename T>
static void* EmitWrappedReadCallTrampoline(oaknut::CodeGenerator& code, T* this_, bool linked) {
    using namespace oaknut::util;

    const auto info = Devirtualize<mfp>(this_);

    oaknut::Label l_addr, l_this;

    constexpr u64 save_regs = ABI_CALLER_SAVE & ~ToRegList(Xscratch0);

    void* target = code.xptr<void*>();
    ABI_PushRegisters(code, save_regs, 0);
    code.MOV(X1, Xscratch0);
    EmitCallbackArgument(code, info, mcl::bit_cast<u64>(this_), linked, l_this);
    code.LDR(Xscratch0, l_addr);
    code.BLR(Xscratch0);
    code.MOV(Xscratch0, X0);
    ABI_PopRegisters(code, save_regs, 0);
    code.RET();

    code.align(8);
    if (!linked) {
        code.l(l_this);
        code.dx(info.this_ptr);
    }
    code.l(l_addr);
    code.dx(info.fn_ptr);

    return target;
}

template<auto callback, typename T>
static void* EmitExclusiveReadCallTrampoline(oaknut::CodeGenerator& code, const A32::UserConfig& conf) {
    using namespace oaknut::util;

    oaknut::Label l_addr, l_this;

    auto fn = [](const A32::UserConfig& conf, A32::VAddr vaddr) -> T {
        const A32MemoryExecutionPause pause{conf};
        auto* const callbacks = GetA32RuntimeCallbacks(conf);
        callbacks->MemoryReadExclusive(vaddr, sizeof(T));
        return conf.global_monitor->ReadAndMark<T>(conf.processor_id, vaddr, [&]() -> T {
            return (callbacks->*callback)(vaddr);
        });
    };

    void* target = code.xptr<void*>();
    EmitRuntimeConfigArgument(code, conf, l_this);
    code.LDR(Xscratch0, l_addr);
    code.BR(Xscratch0);

    code.align(8);
    if (!conf.runtime_config_link) {
        code.l(l_this);
        code.dx(mcl::bit_cast<u64>(&conf));
    }
    code.l(l_addr);
    code.dx(mcl::bit_cast<u64>(Common::FptrCast(fn)));

    return target;
}

template<auto mfp, typename T>
static void* EmitWrappedWriteCallTrampoline(oaknut::CodeGenerator& code, T* this_, bool linked) {
    using namespace oaknut::util;

    const auto info = Devirtualize<mfp>(this_);

    oaknut::Label l_addr, l_this;

    constexpr u64 save_regs = ABI_CALLER_SAVE;

    void* target = code.xptr<void*>();
    ABI_PushRegisters(code, save_regs, 0);
    code.MOV(X1, Xscratch0);
    code.MOV(X2, Xscratch1);
    EmitCallbackArgument(code, info, mcl::bit_cast<u64>(this_), linked, l_this);
    code.LDR(Xscratch0, l_addr);
    code.BLR(Xscratch0);
    ABI_PopRegisters(code, save_regs, 0);
    code.RET();

    code.align(8);
    if (!linked) {
        code.l(l_this);
        code.dx(info.this_ptr);
    }
    code.l(l_addr);
    code.dx(info.fn_ptr);

    return target;
}

template<auto callback, typename T>
static void* EmitExclusiveWriteCallTrampoline(oaknut::CodeGenerator& code, const A32::UserConfig& conf) {
    using namespace oaknut::util;

    oaknut::Label l_addr, l_this;

    auto fn = [](const A32::UserConfig& conf, A32::VAddr vaddr, T value) -> u32 {
        const A32MemoryExecutionPause pause{conf};
        auto* const callbacks = GetA32RuntimeCallbacks(conf);
        return conf.global_monitor->DoExclusiveOperation<T>(conf.processor_id, vaddr,
                                                            [&](T expected) -> bool {
                                                                return (callbacks->*callback)(vaddr, value, expected);
                                                            })
                 ? 0
                 : 1;
    };

    void* target = code.xptr<void*>();
    EmitRuntimeConfigArgument(code, conf, l_this);
    code.LDR(Xscratch0, l_addr);
    code.BR(Xscratch0);

    code.align(8);
    if (!conf.runtime_config_link) {
        code.l(l_this);
        code.dx(mcl::bit_cast<u64>(&conf));
    }
    code.l(l_addr);
    code.dx(mcl::bit_cast<u64>(Common::FptrCast(fn)));

    return target;
}

static void EmitMemoryBases(oaknut::CodeGenerator& code, const A32::UserConfig& conf) {
    const auto load_table = [&](oaknut::XReg reg, const void* table, const std::atomic<u64>* link, size_t state_offset) {
        if (link) {
            code.LDR(Xscratch0, Xstate, state_offset);
            code.LDAR(reg, Xscratch0);
        } else if (table) {
            code.MOV(reg, mcl::bit_cast<u64>(table));
        }
    };
    load_table(Xpagetable, conf.page_table, conf.page_table_link, offsetof(A32JitState, page_table_link));
    if (conf.fastmem_pointer) {
        code.MOV(Xfastmem, *conf.fastmem_pointer);
    } else {
        load_table(Xreadpagetable, conf.read_page_table, conf.read_page_table_link, offsetof(A32JitState, read_page_table_link));
    }
}

A32AddressSpace::A32AddressSpace(const A32::UserConfig& conf, const void* (*lookup)(void*), void* lookup_arg, bool template_only)
        : AddressSpace(conf.code_cache_size)
        , conf(conf)
        , shared_lookup(lookup)
        , shared_lookup_arg(lookup_arg) {
    defer_block_linking = lookup != nullptr;
    if (template_only) {
        prelude_info.end_of_prelude = 0;
        return;
    }
    if (conf.HasOptimization(OptimizationFlag::FastDispatch)) {
        fast_dispatch_cache = std::make_unique<FastDispatchCache>();
    }
    EmitPrelude();
}

IR::Block A32AddressSpace::GenerateIR(IR::LocationDescriptor descriptor) const {
    if (portable_provider) {
        const auto generation = GetCodeCacheGeneration();
        if (auto* block = portable_provider(portable_provider_arg, descriptor.Value(), generation)) {
            portable_emit = std::pair{descriptor.Value(), generation};
            if (block->Location() == descriptor && block->HasTerminal()) {
                return std::move(*block);
            }
            // Invalid optional input has not touched native code and may
            // fall back to the ordinary translator.
            CompletePortableEmit(A32::Jit::PortableIREmitOutcome::EmitFailed);
        }
    }
    return TranslateIR(descriptor);
}

IR::Block A32AddressSpace::TranslateIR(IR::LocationDescriptor descriptor) const {
    return TranslateA32IR(conf, descriptor);
}

void A32AddressSpace::CodeTranslationCompleted(const IR::Block& block, u64 translation_nanoseconds) const noexcept {
    if (portable_emit) {
        CompletePortableEmit(A32::Jit::PortableIREmitOutcome::NativeEmitted);
    } else {
        conf.callbacks->CodeTranslationCompleted(block.Location().Value(), translation_nanoseconds, block);
    }
}

void A32AddressSpace::SetPortableIRDemandProvider(A32::Jit::PortableIRDemandProvider provider, void* user_arg) {
    portable_provider = provider;
    portable_provider_arg = user_arg;
}

void A32AddressSpace::SetPortableIREmitCompletion(A32::Jit::PortableIREmitCompletion completion, void* user_arg) {
    portable_completion = completion;
    portable_completion_arg = user_arg;
}

void A32AddressSpace::CompletePortableEmit(A32::Jit::PortableIREmitOutcome outcome) const noexcept {
    const auto pending = std::exchange(portable_emit, std::nullopt);
    if (pending && portable_completion) {
        portable_completion(portable_completion_arg, pending->first, pending->second, outcome);
    }
}

CodePtr A32AddressSpace::GetOrEmit(IR::LocationDescriptor descriptor) {
    const A32MemoryExecutionPause pause{conf};
    try {
        return AddressSpace::GetOrEmit(descriptor);
    } catch (...) {
        if (!portable_emit) {
            throw;
        }
        CompletePortableEmit(A32::Jit::PortableIREmitOutcome::EmitFailed);
        // An emitter may have written code or metadata before throwing.
        // Retire it before returning to the host; never translate over a
        // partially emitted artifact in the same attempt.
        ClearCache();
        ProtectCodeMemory();
        return static_cast<CodePtr>(prelude_info.return_from_run_code);
    }
}

A32::Jit::PortableIREmitOutcome A32AddressSpace::Precompile(IR::Block& block) {
    if (!block.HasTerminal()) {
        return A32::Jit::PortableIREmitOutcome::EmitFailed;
    }
    if (Get(block.Location())) {
        return A32::Jit::PortableIREmitOutcome::AlreadyPresent;
    }
    try {
        Emit(block);
        return A32::Jit::PortableIREmitOutcome::NativeEmitted;
    } catch (...) {
        ClearCache();
        ProtectCodeMemory();
        return A32::Jit::PortableIREmitOutcome::EmitFailed;
    }
}

CodePtr A32AddressSpace::GetOrEmit(IR::LocationDescriptor descriptor, StackLayout& stack) {
    const A32MemoryExecutionPause pause{conf};
    const auto entry_point = AddressSpace::GetOrEmit(descriptor, stack);
    if (fast_dispatch_cache && entry_point != prelude_info.return_from_run_code) {
        fast_dispatch_cache->Publish(descriptor, entry_point);
    }
    return entry_point;
}

tsl::robin_set<IR::LocationDescriptor> A32AddressSpace::InvalidateCacheRanges(const boost::icl::interval_set<u32>& ranges) {
    if (!ranges.empty()) {
        // Prepared IR must not cross a requested executable-range mutation,
        // even when that range has no native block in this executor yet.
        ++cache_generation;
    }
    auto locations = block_ranges.InvalidateRanges(ranges);
    InvalidateBasicBlocks(locations);
    return locations;
}

bool A32AddressSpace::InvalidateEmptyCacheRange(u32 start_address, u32 last_address) {
    if (block_ranges.HasOverlap(boost::icl::discrete_interval<u32>::closed(start_address, last_address)))
        return false;
    // Keep the source-generation fence of InvalidateCacheRanges even when no
    // installed native bytes or executor predictions need changing.
    ++cache_generation;
    return true;
}

void A32AddressSpace::ClearCache() {
    ++code_storage_generation;
    AddressSpace::ClearCache();
    entries.clear();
    block_ranges.ClearCache();
}

void A32AddressSpace::TouchBlock(IR::LocationDescriptor location, CodePtr published_entry) const {
    touch_code_segment(published_entry);
    const auto entry = entries.find(location);
    if (entry != entries.end())
        touch_code_segment(entry->second.body);
}

A32AddressSpace::RetiredCodeStats A32AddressSpace::RecycleCodeSegment() {
    const auto victim = select_recycle_segment();
    const auto& segment = code_segments[victim];
    const auto used = segment.used_bytes;
    tsl::robin_set<IR::LocationDescriptor> locations;
    if (used != 0U) {
        const auto contains = [&](CodePtr address) {
            return address >= segment.begin && address < segment.end;
        };
        for (const auto& [location, info] : code_indexes[victim].blocks) {
            const auto body = info.entry_point;
            const auto entry = entries.find(location);
            const auto current = entry == entries.end() ? Get(location) : entry->second.body;
            if (Get(location) && current == body)
                locations.insert(location);
        }
        UnprotectCodeMemory();
        for (auto it = entries.begin(); it != entries.end();) {
            const auto& entry = it->second;
            if (contains(entry.trampoline) || contains(entry.body)) {
                if (Get(it->first))
                    locations.insert(it->first);
                if (!contains(entry.trampoline))
                    PublishBranch(entry.trampoline, static_cast<CodePtr>(prelude_info.return_to_dispatcher));
                it = entries.erase(it);
            } else {
                ++it;
            }
        }
        RetireCodeIndex(victim, locations);
        block_ranges.InvalidateLocations(locations);
        ProtectCodeMemory();
        ++code_storage_generation;
    }
    activate_code_segment(victim);
    code.set_xptr(reinterpret_cast<u32*>(segment.begin));
    ResetColdCodeLayout();
    return {locations.size(), used};
}

void A32AddressSpace::EmitPrelude() {
    using namespace oaknut::util;

    UnprotectCodeMemory();

    prelude_info.read_memory_8 = EmitCallTrampoline<&A32::UserCallbacks::MemoryRead8>(code, conf.callbacks, conf.callbacks_link != nullptr);
    prelude_info.read_memory_16 = EmitCallTrampoline<&A32::UserCallbacks::MemoryRead16>(code, conf.callbacks, conf.callbacks_link != nullptr);
    prelude_info.read_memory_32 = EmitCallTrampoline<&A32::UserCallbacks::MemoryRead32>(code, conf.callbacks, conf.callbacks_link != nullptr);
    prelude_info.read_memory_64 = EmitCallTrampoline<&A32::UserCallbacks::MemoryRead64>(code, conf.callbacks, conf.callbacks_link != nullptr);
    prelude_info.wrapped_read_memory_8 = EmitWrappedReadCallTrampoline<&A32::UserCallbacks::MemoryRead8>(code, conf.callbacks, conf.callbacks_link != nullptr);
    prelude_info.wrapped_read_memory_16 = EmitWrappedReadCallTrampoline<&A32::UserCallbacks::MemoryRead16>(code, conf.callbacks, conf.callbacks_link != nullptr);
    prelude_info.wrapped_read_memory_32 = EmitWrappedReadCallTrampoline<&A32::UserCallbacks::MemoryRead32>(code, conf.callbacks, conf.callbacks_link != nullptr);
    prelude_info.wrapped_read_memory_64 = EmitWrappedReadCallTrampoline<&A32::UserCallbacks::MemoryRead64>(code, conf.callbacks, conf.callbacks_link != nullptr);
    prelude_info.exclusive_read_memory_8 = EmitExclusiveReadCallTrampoline<&A32::UserCallbacks::MemoryRead8, u8>(code, conf);
    prelude_info.exclusive_read_memory_16 = EmitExclusiveReadCallTrampoline<&A32::UserCallbacks::MemoryRead16, u16>(code, conf);
    prelude_info.exclusive_read_memory_32 = EmitExclusiveReadCallTrampoline<&A32::UserCallbacks::MemoryRead32, u32>(code, conf);
    prelude_info.exclusive_read_memory_64 = EmitExclusiveReadCallTrampoline<&A32::UserCallbacks::MemoryRead64, u64>(code, conf);
    prelude_info.write_memory_8 = EmitCallTrampoline<&A32::UserCallbacks::MemoryWrite8>(code, conf.callbacks, conf.callbacks_link != nullptr);
    prelude_info.write_memory_16 = EmitCallTrampoline<&A32::UserCallbacks::MemoryWrite16>(code, conf.callbacks, conf.callbacks_link != nullptr);
    prelude_info.write_memory_32 = EmitCallTrampoline<&A32::UserCallbacks::MemoryWrite32>(code, conf.callbacks, conf.callbacks_link != nullptr);
    prelude_info.write_memory_64 = EmitCallTrampoline<&A32::UserCallbacks::MemoryWrite64>(code, conf.callbacks, conf.callbacks_link != nullptr);
    prelude_info.swap_memory_8 = EmitCallTrampoline<&A32::UserCallbacks::MemorySwap8>(code, conf.callbacks, conf.callbacks_link != nullptr);
    prelude_info.swap_memory_32 = EmitCallTrampoline<&A32::UserCallbacks::MemorySwap32>(code, conf.callbacks, conf.callbacks_link != nullptr);
    prelude_info.wrapped_write_memory_8 = EmitWrappedWriteCallTrampoline<&A32::UserCallbacks::MemoryWrite8>(code, conf.callbacks, conf.callbacks_link != nullptr);
    prelude_info.wrapped_write_memory_16 = EmitWrappedWriteCallTrampoline<&A32::UserCallbacks::MemoryWrite16>(code, conf.callbacks, conf.callbacks_link != nullptr);
    prelude_info.wrapped_write_memory_32 = EmitWrappedWriteCallTrampoline<&A32::UserCallbacks::MemoryWrite32>(code, conf.callbacks, conf.callbacks_link != nullptr);
    prelude_info.wrapped_write_memory_64 = EmitWrappedWriteCallTrampoline<&A32::UserCallbacks::MemoryWrite64>(code, conf.callbacks, conf.callbacks_link != nullptr);
    prelude_info.exclusive_write_memory_8 = EmitExclusiveWriteCallTrampoline<&A32::UserCallbacks::MemoryWriteExclusive8, u8>(code, conf);
    prelude_info.exclusive_write_memory_16 = EmitExclusiveWriteCallTrampoline<&A32::UserCallbacks::MemoryWriteExclusive16, u16>(code, conf);
    prelude_info.exclusive_write_memory_32 = EmitExclusiveWriteCallTrampoline<&A32::UserCallbacks::MemoryWriteExclusive32, u32>(code, conf);
    prelude_info.exclusive_write_memory_64 = EmitExclusiveWriteCallTrampoline<&A32::UserCallbacks::MemoryWriteExclusive64, u64>(code, conf);
    prelude_info.call_svc = EmitCallTrampoline<&A32::UserCallbacks::CallSVC>(code, conf.callbacks, conf.callbacks_link != nullptr);
    prelude_info.exception_raised = EmitCallTrampoline<&A32::UserCallbacks::ExceptionRaised>(code, conf.callbacks, conf.callbacks_link != nullptr);
    prelude_info.isb_raised = EmitCallTrampoline<&A32::UserCallbacks::InstructionSynchronizationBarrierRaised>(code, conf.callbacks, conf.callbacks_link != nullptr);
    prelude_info.add_ticks = EmitCallTrampoline<&A32::UserCallbacks::AddTicks>(code, conf.callbacks, conf.callbacks_link != nullptr);
    prelude_info.get_ticks_remaining = EmitCallTrampoline<&A32::UserCallbacks::GetTicksRemaining>(code, conf.callbacks, conf.callbacks_link != nullptr);

    oaknut::Label return_from_run_code, l_return_to_dispatcher;

    prelude_info.run_code = code.xptr<PreludeInfo::RunCodeFuncType>();
    {
        ABI_PushRegisters(code, ABI_CALLEE_SAVE | (1 << 30), sizeof(StackLayout));

        code.MOV(X19, X0);
        code.MOV(Xstate, X1);
        code.MOV(Xhalt, X2);
        EmitMemoryBases(code, conf);

        if (conf.HasOptimization(OptimizationFlag::ReturnStackBuffer)) {
            code.LDR(Xscratch0, l_return_to_dispatcher);
            for (size_t i = 0; i < RSBCount; i++) {
                code.STR(Xscratch0, SP, offsetof(StackLayout, rsb) + offsetof(RSBEntry, code_ptr) + i * sizeof(RSBEntry));
            }
        }

        if (conf.enable_cycle_counting) {
            code.BL(prelude_info.get_ticks_remaining);
            code.MOV(Xticks, X0);
            code.STR(Xticks, SP, offsetof(StackLayout, cycles_to_run));
        }

        code.LDR(Wscratch0, Xstate, offsetof(A32JitState, upper_location_descriptor));
        code.AND(Wscratch0, Wscratch0, 0xffff0000);
        code.MRS(Xscratch1, oaknut::SystemReg::FPCR);
        code.STR(Wscratch1, SP, offsetof(StackLayout, save_host_fpcr));
        code.MSR(oaknut::SystemReg::FPCR, Xscratch0);

        code.LDAR(Wscratch0, Xhalt);
        code.CBNZ(Wscratch0, return_from_run_code);

        EmitA32ReloadStackPointer(code);
        code.BR(X19);
    }

    prelude_info.step_code = code.xptr<PreludeInfo::RunCodeFuncType>();
    {
        ABI_PushRegisters(code, ABI_CALLEE_SAVE | (1 << 30), sizeof(StackLayout));

        code.MOV(X19, X0);
        code.MOV(Xstate, X1);
        code.MOV(Xhalt, X2);
        EmitMemoryBases(code, conf);

        if (conf.HasOptimization(OptimizationFlag::ReturnStackBuffer)) {
            code.LDR(Xscratch0, l_return_to_dispatcher);
            for (size_t i = 0; i < RSBCount; i++) {
                code.STR(Xscratch0, SP, offsetof(StackLayout, rsb) + offsetof(RSBEntry, code_ptr) + i * sizeof(RSBEntry));
            }
        }

        if (conf.enable_cycle_counting) {
            code.MOV(Xticks, 1);
            code.STR(Xticks, SP, offsetof(StackLayout, cycles_to_run));
        }

        code.LDR(Wscratch0, Xstate, offsetof(A32JitState, upper_location_descriptor));
        code.AND(Wscratch0, Wscratch0, 0xffff0000);
        code.MRS(Xscratch1, oaknut::SystemReg::FPCR);
        code.STR(Wscratch1, SP, offsetof(StackLayout, save_host_fpcr));
        code.MSR(oaknut::SystemReg::FPCR, Xscratch0);

        oaknut::Label step_hr_loop;
        code.l(step_hr_loop);
        code.LDAXR(Wscratch0, Xhalt);
        code.CBNZ(Wscratch0, return_from_run_code);
        code.ORR(Wscratch0, Wscratch0, static_cast<u32>(HaltReason::Step));
        code.STLXR(Wscratch1, Wscratch0, Xhalt);
        code.CBNZ(Wscratch1, step_hr_loop);

        EmitA32ReloadStackPointer(code);
        code.BR(X19);
    }

    prelude_info.return_to_dispatcher = code.xptr<void*>();
    {
        oaknut::Label l_this, l_addr;

        code.LDAR(Wscratch0, Xhalt);
        code.CBNZ(Wscratch0, return_from_run_code);

        if (conf.enable_cycle_counting) {
            code.CMP(Xticks, 0);
            code.B(LE, return_from_run_code);
        }

        oaknut::Label lookup;
        if (fast_dispatch_cache) {
            // Reuse the existing dispatch boundary for all indirect branches.
            // Hits stay in generated code; collisions use the normal compiler.
            static_assert(offsetof(A32JitState, regs) + 16 * sizeof(u32) == offsetof(A32JitState, upper_location_descriptor));
            code.LDUR(Xscratch0, Xstate, offsetof(A32JitState, regs) + 15 * sizeof(u32));
            code.EOR(Xscratch1, Xscratch0, Xscratch0, LSR, 30);
            code.EOR(Xscratch1, Xscratch1, Xscratch0, LSL, FastDispatchCache::index_bits);
            code.UBFX(Xscratch1, Xscratch1, 2, FastDispatchCache::index_bits);
            if (conf.fast_dispatch_table_link) {
                code.LDR(Xscratch2, Xstate, offsetof(A32JitState, fast_dispatch_table_link));
                code.LDAR(Xscratch2, Xscratch2);
            } else {
                code.MOV(Xscratch2, mcl::bit_cast<u64>(fast_dispatch_cache->Data()));
            }
            code.ADD(Xscratch1, Xscratch2, Xscratch1, LSL, 4);
            code.LDP(X1, X2, Xscratch1);
            code.CMP(Xscratch0, X1);
            code.B(NE, lookup);
            code.CBZ(X2, lookup);
            code.BR(X2);
        }
        code.l(lookup);
        if (conf.lookup_link) {
            code.LDR(X0, Xstate, offsetof(A32JitState, lookup_link));
            code.LDAR(X0, X0);
        } else {
            code.LDR(X0, l_this);
        }
        code.MOV(X1, Xstate);
        code.MOV(X2, SP);
        code.LDR(Xscratch0, l_addr);
        code.BLR(Xscratch0);
        EmitA32ReloadStackPointer(code);
        // Compilation callbacks can request a stop before entering guest code.
        code.LDAR(Wscratch0, Xhalt);
        code.CBNZ(Wscratch0, return_from_run_code);
        code.BR(X0);

        const auto fn = [](A32AddressSpace& self, A32JitState& context, StackLayout& stack) -> CodePtr {
            return self.GetOrEmit(context.GetLocationDescriptor(), stack);
        };

        code.align(8);
        if (!conf.lookup_link) {
            code.l(l_this);
            code.dx(mcl::bit_cast<u64>(shared_lookup ? shared_lookup_arg : this));
        }
        code.l(l_addr);
        code.dx(shared_lookup ? mcl::bit_cast<u64>(shared_lookup) : mcl::bit_cast<u64>(Common::FptrCast(fn)));
    }

    prelude_info.return_from_run_code = code.xptr<void*>();
    {
        code.l(return_from_run_code);

        if (conf.enable_cycle_counting) {
            code.LDR(X1, SP, offsetof(StackLayout, cycles_to_run));
            code.SUB(X1, X1, Xticks);
            code.BL(prelude_info.add_ticks);
        }

        if (conf.enable_cycle_counting && conf.enable_cycle_budget_replenishment) {
            oaknut::Label finish;
            code.LDAR(Wscratch0, Xhalt);
            code.CBNZ(Wscratch0, finish);
            code.BL(prelude_info.get_ticks_remaining);
            code.CBZ(X0, finish);
            code.MOV(Xticks, X0);
            code.STR(Xticks, SP, offsetof(StackLayout, cycles_to_run));
            // The dispatcher checks asynchronous halts again before entry.
            // Keep the ABI frame, Guest FPCR and RSB across clock probes.
            EmitA32ReloadStackPointer(code);
            code.B(prelude_info.return_to_dispatcher);
            code.l(finish);
        }

        code.LDR(Wscratch0, SP, offsetof(StackLayout, save_host_fpcr));
        code.MSR(oaknut::SystemReg::FPCR, Xscratch0);

        oaknut::Label exit_hr_loop;
        code.l(exit_hr_loop);
        code.LDAXR(W0, Xhalt);
        code.STLXR(Wscratch0, WZR, Xhalt);
        code.CBNZ(Wscratch0, exit_hr_loop);

        ABI_PopRegisters(code, ABI_CALLEE_SAVE | (1 << 30), sizeof(StackLayout));
        code.RET();
    }

    code.align(8);
    code.l(l_return_to_dispatcher);
    code.dx(mcl::bit_cast<u64>(prelude_info.return_to_dispatcher));

    prelude_info.end_of_prelude = code.offset();

    // Only the emitted prelude needs instruction-cache synchronization.
    mem.invalidate(mem.ptr(), static_cast<size_t>(prelude_info.end_of_prelude));
    ProtectCodeMemory();
}

A32::NativeCodeSlab::BlockDescriptor A32AddressSpace::EmitShared(IR::Block& block, const A32::UserConfig& source) {
    emission_source = &source;
    emitted_template.reset();
    SCOPE_EXIT { emission_source = nullptr; emitted_template.reset(); };
    const auto emitted = Emit(block);
    return {emitted.published_entry, emitted.cached_info.size, 0, false, std::move(emitted_template)};
}

std::shared_ptr<const A32::NativeCodeTemplate> A32AddressSpace::BuildTemplate(IR::Block& block, const A32::UserConfig& source) {
    // Pointer-bearing coprocessor/host-call blocks retain ordinary emission.
    if (std::any_of(block.begin(), block.end(), [](const IR::Inst& inst) {
            return inst.IsCoprocessorInstruction() || inst.GetOpcode() == IR::Opcode::CallHostFunction;
        }))
        return {};
    if (!reg_alloc_storage)
        reg_alloc_storage = std::make_unique<RegAllocStorage>();
    code.set_offset(0);
    emission_source = &source;
    SCOPE_EXIT { emission_source = nullptr; };
    UnprotectCodeMemory();
    auto info = EmitArm64(code, block, GetEmitConfig(), fastmem_manager,
                          *reg_alloc_storage,
                          std::move(emission_relocations));
    SCOPE_EXIT { RecycleEmissionRelocations(info.relocations); };
    bool persistent_safe = false;
    if (!A32NativeCodeTemplate::Eligible(source, block, info, &persistent_safe))
        return {};
    return std::make_shared<const A32NativeCodeTemplate>(source, block, info, persistent_safe);
}

CodePtr A32AddressSpace::PublishEntry(IR::LocationDescriptor location, CodePtr body) {
    if (!conf.tiered_compilation || A32::LocationDescriptor{location}.SingleStepping())
        return body;
    auto& entry = entries[location];
    if (!entry.trampoline) {
        entry.trampoline = code.xptr<CodePtr>();
        code.B(static_cast<const void*>(body));
    }
    return entry.trampoline;
}

void A32AddressSpace::FinishEntryPublication(IR::LocationDescriptor location, CodePtr body) {
    const auto entry = entries.find(location);
    if (entry == entries.end())
        return;
    // Native bytes and relocations are synchronized before the release store.
    // Old bodies stay allocated until the existing quiescent cache retirement.
    entry.value().baseline = emission_source && emission_source->fast_compilation;
    entry.value().body = body;
    PublishBranch(entry->second.trampoline, body);
}

bool A32AddressSpace::IsBaseline(IR::LocationDescriptor location) const {
    const auto entry = entries.find(location);
    return entry != entries.end() && entry->second.baseline;
}

void A32AddressSpace::CaptureEmittedBlock(const IR::Block& block, EmittedBlockInfo& info) {
    bool persistent_safe = false;
    if (emission_source && A32NativeCodeTemplate::Eligible(*emission_source, block, info, &persistent_safe) &&
        NativeTemplateConfiguration(*emission_source) == NativeTemplateConfiguration(conf)) {
        try {
            emitted_template = std::make_shared<const A32NativeCodeTemplate>(*emission_source, block, info, persistent_safe);
        } catch (...) {
            // Capturing an optional template must not fail ordinary emission.
            emitted_template.reset();
        }
    }
}

A32::NativeCodeSlab::BlockDescriptor A32AddressSpace::ImportTemplate(
        const A32::NativeCodeTemplate& opaque, const A32::UserConfig& source) {
    const auto* native_template = dynamic_cast<const A32NativeCodeTemplate*>(&opaque);
    if (!native_template || !native_template->Compatible(source) ||
        native_template->configuration != NativeTemplateConfiguration(conf))
        return {};
    emission_source = &source;
    SCOPE_EXIT { emission_source = nullptr; };
    EnsureEmissionSpace();
    if (native_template->CodeSize() > GetRemainingSize())
        return {};
    UnprotectCodeMemory();
    // Relocation offsets are immutable; only the emitted instructions change.
    // Retain the map independently of the template and its native words.
    EmittedBlockInfo info{};
    info.size = native_template->CodeSize();
    info.hot_size = native_template->hot_size;
    info.shared_block_relocations = native_template->block_relocations;
    PlaceBlock(info, native_template->payload.Words().data());
    const auto emitted = PublishBlock(native_template->location, std::move(info), native_template->payload.Relocations());
    const A32::LocationDescriptor start{native_template->location};
    const A32::LocationDescriptor end{native_template->end_location};
    block_ranges.AddRange(boost::icl::discrete_interval<u32>::closed(start.PC(), end.PC() - 1), start);
    return {emitted.published_entry, emitted.cached_info.size, 0, false, {}};
}

EmitConfig A32AddressSpace::GetEmitConfig() {
    return EmitConfig{
        .optimizations = conf.unsafe_optimizations ? conf.optimizations : conf.optimizations & all_safe_optimizations,

        .hook_isb = conf.hook_isb,

        .cntfreq_el0{},
        .ctr_el0{},
        .dczid_el0{},
        .tpidrro_el0{},
        .tpidr_el0{},

        .check_halt_on_memory_access = conf.check_halt_on_memory_access,

        .page_table_pointer = mcl::bit_cast<u64>(conf.page_table),
        .read_page_table_pointer = mcl::bit_cast<u64>(
            conf.read_page_table != nullptr
                ? conf.read_page_table
                : conf.page_table),
        .page_table_link_pointer = mcl::bit_cast<u64>(conf.page_table_link),
        .read_page_table_link_pointer = mcl::bit_cast<u64>(
            conf.read_page_table_link != nullptr
                ? conf.read_page_table_link
                : conf.read_page_table == nullptr ? conf.page_table_link : nullptr),
        .read_page_table_in_register = !conf.fastmem_pointer.has_value(),
        .page_table_links_are_bound = conf.page_table_links_are_bound,
        .page_table_address_space_bits = 32,
        .page_table_pointer_mask_bits = conf.page_table_pointer_mask_bits,
        .silently_mirror_page_table = true,
        .absolute_offset_page_table = conf.absolute_offset_page_table,
        .detect_misaligned_access_via_page_table = conf.detect_misaligned_access_via_page_table,
        .only_detect_misalignment_via_page_table_on_page_boundary = conf.only_detect_misalignment_via_page_table_on_page_boundary,

        .fastmem_pointer = conf.fastmem_pointer,
        .recompile_on_fastmem_failure = conf.recompile_on_fastmem_failure,
        .fastmem_address_space_bits = 32,
        .silently_mirror_fastmem = true,

        .wall_clock_cntpct = conf.wall_clock_cntpct,
        .enable_cycle_counting = conf.enable_cycle_counting,

        .always_little_endian = conf.always_little_endian,

        .descriptor_to_fpcr = [](const IR::LocationDescriptor& location) { return FP::FPCR{A32::LocationDescriptor{location}.FPSCR().Value()}; },
        .emit_cond = EmitA32Cond,
        .emit_condition_failed_terminal = EmitA32ConditionFailedTerminal,
        .emit_terminal = EmitA32Terminal,
        .emit_check_memory_abort = EmitA32CheckMemoryAbort,

        .state_nzcv_offset = offsetof(A32JitState, cpsr_nzcv),
        .state_fpsr_offset = offsetof(A32JitState, fpsr),
        .state_exclusive_state_offset = offsetof(A32JitState, exclusive_state),

        .coprocessors = emission_source ? emission_source->coprocessors : conf.coprocessors,
        .coprocessor_user_arg_linked = conf.coprocessor_user_arg_link != nullptr,
        .shared_native_code = emission_source != nullptr,
        .a32_sp_in_register = true,

        .very_verbose_debugging_output = conf.very_verbose_debugging_output,
    };
}

void A32AddressSpace::RegisterNewBasicBlock(const IR::Block& block, const CachedBlockInfo&) {
    const A32::LocationDescriptor descriptor{block.Location()};
    const A32::LocationDescriptor end_location{block.EndLocation()};
    const auto range = boost::icl::discrete_interval<u32>::closed(descriptor.PC(), end_location.PC() - 1);
    block_ranges.AddRange(range, descriptor);
}

A32::NativeCodeSlab::CacheStats A32AddressSpace::SharedCacheStats() const {
    const auto stats = block_ranges.GetStats();
    return {stats.range_count, stats.descriptor_count, stats.invalidated_descriptors};
}

A32::NativeCodeSlab::CodeRangeSnapshot A32AddressSpace::GetCodeRanges(size_t maximum_ranges) const {
    A32::NativeCodeSlab::CodeRangeSnapshot result;
    result.retains_invalidated = true;
    result.storage_generation = code_storage_generation;
    result.total_ranges = entries.size() + 1;
    for (const auto& index : code_indexes) {
        result.total_ranges += index.blocks.size();
        for (const auto& chunk : index.cold_owners)
            result.total_ranges += chunk.size();
    }
    result.ranges.reserve(std::min(maximum_ranges, result.total_ranges));
    if (maximum_ranges == 0)
        return result;
    result.ranges.push_back({0, reinterpret_cast<std::uintptr_t>(mem.ptr()),
        static_cast<size_t>(prelude_info.end_of_prelude), A32::NativeCodeSlab::CodeRangeKind::Runtime});
    for (const auto& index : code_indexes) {
        for (const auto& [location, info] : index.blocks) {
            if (result.ranges.size() == maximum_ranges)
                break;
            result.ranges.push_back({location.Value(), reinterpret_cast<std::uintptr_t>(info.entry_point),
                info.cold_offset ? info.hot_size : info.size});
            if (info.cold_offset && result.ranges.size() != maximum_ranges)
                result.ranges.push_back({location.Value(),
                    reinterpret_cast<std::uintptr_t>(info.CodeAddress(info.hot_size)), info.size - info.hot_size});
        }
    }
    for (const auto& [location, entry] : entries) {
        if (result.ranges.size() == maximum_ranges)
            break;
        result.ranges.push_back({location.Value(), reinterpret_cast<std::uintptr_t>(entry.trampoline),
            sizeof(u32), A32::NativeCodeSlab::CodeRangeKind::EntryTrampoline});
    }
    return result;
}

}  // namespace Dynarmic::Backend::Arm64

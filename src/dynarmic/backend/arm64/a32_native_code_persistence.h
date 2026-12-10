/* This file is part of the dynarmic project. SPDX-License-Identifier: 0BSD */
#pragma once

#include <array>
#include <string_view>

#include "dynarmic/ir/opcodes.h"

namespace Dynarmic::Backend::Arm64 {

// This is an allowlist for the audited opcode universe, not a promise about
// future emitters. Emitter changes need another address audit; adding or
// renaming opcodes also trips this compile-time schema check.
inline constexpr u64 persistent_opcode_schema = [] {
    u64 hash = 14695981039346656037ULL;
    const auto add = [&](const char* name) {
        while (*name) {
            hash = (hash ^ static_cast<unsigned char>(*name++)) * 1099511628211ULL;
        }
        hash = (hash ^ ';') * 1099511628211ULL;
    };
#define OPCODE(name, ...) add(#name);
#define A32OPC(name, ...) add("A32" #name);
#define A64OPC(name, ...) add("A64" #name);
#include "dynarmic/ir/opcodes.inc"
#undef OPCODE
#undef A32OPC
#undef A64OPC
    return hash;
}();
static_assert(persistent_opcode_schema == 0xca33959b65165f0bULL,
              "Audit ARM64 native-template persistence before accepting new IR opcodes");

// Linux AArch64 HWCAP bits. Exact HWCAP/HWCAP2 equality also binds restores;
// these requirements reject producing code for absent optional extensions.
inline constexpr u64 PersistentA32Requirements(std::string_view name) {
    u64 requirements = (u64{1} << 0) | (u64{1} << 1);  // FP, ASIMD
    if (name.starts_with("AES")) requirements |= u64{1} << 3;
    if (name == "VectorPolynomialMultiplyLong64") requirements |= u64{1} << 4;
    if (name.starts_with("SHA256")) requirements |= u64{1} << 6;
    if (name.starts_with("CRC32")) requirements |= u64{1} << 7;
    if (name.starts_with("FP") && name.find("16") != std::string_view::npos)
        requirements |= (u64{1} << 9) | (u64{1} << 10);  // FPHP, ASIMDHP
    return requirements;
}

#if defined(__ANDROID__) && defined(__aarch64__)
u64 PersistentA32HostCapabilities() noexcept;
#else
inline constexpr u64 PersistentA32HostCapabilities() noexcept { return ~u64{}; }
#endif

inline bool PersistentA32Opcode(IR::Opcode opcode, u64 capabilities = ~u64{}) {
    static constexpr std::array allowed{
#define OPCODE(name, ...) (IR::Opcode::name != IR::Opcode::CallHostFunction && IR::Opcode::name != IR::Opcode::FPVectorRoundInt16 ? PersistentA32Requirements(#name) : u64{}),
#define A32OPC(name, ...) (IR::Opcode::A32##name < IR::Opcode::A32CoprocInternalOperation ? PersistentA32Requirements("A32" #name) : u64{}),
#define A64OPC(name, ...) u64{},
#include "dynarmic/ir/opcodes.inc"
#undef OPCODE
#undef A32OPC
#undef A64OPC
    };
    const auto index = static_cast<size_t>(opcode);
    return index < allowed.size() && allowed[index] && (allowed[index] & capabilities) == allowed[index];
}

}  // namespace Dynarmic::Backend::Arm64

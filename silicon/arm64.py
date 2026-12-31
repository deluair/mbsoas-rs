"""Pure Python Apple Silicon AArch64 + NEON 128-bit FP64 machine-code encoder.

Zero external compiler, zero assembler, zero linker: emits raw 32-bit little-endian
AArch64 instruction words directly with two-pass branch/ADR label resolution.
Uses `movi_2d_zero` (`MOVI Vd.2D, #0`) for 128-bit NEON zeroing and avoids `eor.16b`
and register-31 (`XZR`/`SP`) encoding hazards.
"""

from __future__ import annotations

import struct
from collections.abc import Callable

XZR = 31
SP = 31
FP = 29
LR = 30

# Note: never branch on leaky `lt`/`le` after `fcmp`; use NaN-safe `lo`/`ls`/`ge`/`gt`.
COND = {
    "eq": 0x0,
    "ne": 0x1,
    "cs": 0x2,
    "hs": 0x2,
    "cc": 0x3,
    "lo": 0x3,
    "mi": 0x4,
    "pl": 0x5,
    "vs": 0x6,
    "vc": 0x7,
    "hi": 0x8,
    "ls": 0x9,
    "ge": 0xA,
    "gt": 0xC,
    "al": 0xE,
}


def _check_reg(r: int, allow_31: bool = True) -> int:
    hi = 31 if allow_31 else 30
    if not (0 <= r <= hi):
        raise ValueError(f"Invalid register index {r}")
    return r & 0x1F


class Arm64Asm:
    """Two-pass raw 32-bit AArch64 machine-code builder."""

    def __init__(self) -> None:
        self.words: list[int] = []
        self.labels: dict[str, int] = {}
        self._fixups: list[tuple[int, str, Callable[[int], int]]] = []
        self.rodata: bytearray = bytearray()
        self._rodata_labels: dict[str, int] = {}

    @property
    def pc_offset(self) -> int:
        return len(self.words) * 4

    def emit(self, word: int) -> None:
        self.words.append(word & 0xFFFFFFFF)

    def label(self, name: str) -> None:
        if name in self.labels:
            raise ValueError(f"Duplicate label: {name}")
        self.labels[name] = len(self.words) * 4

    def add_rodata(self, name: str, data: bytes, align: int = 8) -> str:
        if name in self._rodata_labels:
            raise ValueError(f"Duplicate rodata label: {name}")
        pad = (align - (len(self.rodata) % align)) % align
        self.rodata.extend(b"\x00" * pad)
        self._rodata_labels[name] = len(self.rodata)
        self.rodata.extend(data)
        return name

    def add_f64_const(self, name: str, val: float) -> str:
        return self.add_rodata(name, struct.pack("<d", val), align=8)

    def add_f64x2_const(self, name: str, v0: float, v1: float | None = None) -> str:
        if v1 is None:
            v1 = v0
        return self.add_rodata(name, struct.pack("<dd", v0, v1), align=16)

    def add_u64_const(self, name: str, val: int) -> str:
        return self.add_rodata(name, struct.pack("<Q", val & 0xFFFFFFFFFFFFFFFF), align=8)

    def add_u64x2_const(self, name: str, v0: int, v1: int | None = None) -> str:
        if v1 is None:
            v1 = v0
        return self.add_rodata(
            name,
            struct.pack("<QQ", v0 & 0xFFFFFFFFFFFFFFFF, v1 & 0xFFFFFFFFFFFFFFFF),
            align=16,
        )

    # ---------------- Integer Moves & Immediates ----------------

    def movz(self, rd: int, imm16: int, shift: int = 0) -> None:
        hw = shift // 16
        assert shift in (0, 16, 32, 48)
        self.emit(0xD2800000 | (hw << 21) | ((imm16 & 0xFFFF) << 5) | _check_reg(rd))

    def movk(self, rd: int, imm16: int, shift: int = 0) -> None:
        hw = shift // 16
        assert shift in (0, 16, 32, 48)
        self.emit(0xF2800000 | (hw << 21) | ((imm16 & 0xFFFF) << 5) | _check_reg(rd))

    def movn(self, rd: int, imm16: int, shift: int = 0) -> None:
        hw = shift // 16
        assert shift in (0, 16, 32, 48)
        self.emit(0x92800000 | (hw << 21) | ((imm16 & 0xFFFF) << 5) | _check_reg(rd))

    def mov_imm64(self, rd: int, val: int) -> None:
        u = val & 0xFFFFFFFFFFFFFFFF
        if u == 0:
            self.movz(rd, 0, 0)
            return
        chunks = [(u >> s) & 0xFFFF for s in (0, 16, 32, 48)]
        first = True
        for idx, c in enumerate(chunks):
            if c != 0:
                if first:
                    self.movz(rd, c, idx * 16)
                    first = False
                else:
                    self.movk(rd, c, idx * 16)

    def mov(self, rd: int, rm: int) -> None:
        """64-bit GP move; avoids SP/XZR alias hazards."""
        if rd == SP or rm == SP:
            self.add_imm(rd, rm, 0)
        else:
            self.emit(0xAA0003E0 | (_check_reg(rm, False) << 16) | _check_reg(rd, False))

    # ---------------- Integer ALU & Shifts ----------------

    def add_imm(self, rd: int, rn: int, imm12: int, shift12: bool = False) -> None:
        assert 0 <= imm12 < 4096
        sh = 1 if shift12 else 0
        self.emit(0x91000000 | (sh << 22) | (imm12 << 10) | (_check_reg(rn) << 5) | _check_reg(rd))

    def sub_imm(self, rd: int, rn: int, imm12: int, shift12: bool = False) -> None:
        assert 0 <= imm12 < 4096
        sh = 1 if shift12 else 0
        self.emit(0xD1000000 | (sh << 22) | (imm12 << 10) | (_check_reg(rn) << 5) | _check_reg(rd))

    def subs_imm(self, rd: int, rn: int, imm12: int) -> None:
        assert 0 <= imm12 < 4096
        self.emit(0xF1000000 | (imm12 << 10) | (_check_reg(rn) << 5) | _check_reg(rd))

    def cmp_imm(self, rn: int, imm12: int) -> None:
        self.subs_imm(XZR, rn, imm12)

    def add(self, rd: int, rn: int, rm: int, shift_lsl: int = 0) -> None:
        assert 0 <= shift_lsl < 64
        w = (
            0x8B000000
            | (_check_reg(rm, False) << 16)
            | (shift_lsl << 10)
            | (_check_reg(rn, False) << 5)
            | _check_reg(rd, False)
        )
        self.emit(w)

    def sub(self, rd: int, rn: int, rm: int, shift_lsl: int = 0) -> None:
        assert 0 <= shift_lsl < 64
        w = (
            0xCB000000
            | (_check_reg(rm, False) << 16)
            | (shift_lsl << 10)
            | (_check_reg(rn, False) << 5)
            | _check_reg(rd, False)
        )
        self.emit(w)

    def subs(self, rd: int, rn: int, rm: int) -> None:
        self.emit(
            0xEB000000
            | (_check_reg(rm, False) << 16)
            | (_check_reg(rn, False) << 5)
            | _check_reg(rd)
        )

    def cmp(self, rn: int, rm: int) -> None:
        self.subs(XZR, rn, rm)

    def mul(self, rd: int, rn: int, rm: int) -> None:
        self.emit(
            0x9B007C00
            | (_check_reg(rm, False) << 16)
            | (_check_reg(rn, False) << 5)
            | _check_reg(rd, False)
        )

    def udiv(self, rd: int, rn: int, rm: int) -> None:
        self.emit(
            0x9AC00800
            | (_check_reg(rm, False) << 16)
            | (_check_reg(rn, False) << 5)
            | _check_reg(rd, False)
        )

    def msub(self, rd: int, rn: int, rm: int, ra: int) -> None:
        w = (
            0x9B008000
            | (_check_reg(rm, False) << 16)
            | (_check_reg(ra, False) << 10)
            | (_check_reg(rn, False) << 5)
            | _check_reg(rd, False)
        )
        self.emit(w)

    def and_reg(self, rd: int, rn: int, rm: int) -> None:
        self.emit(
            0x8A000000
            | (_check_reg(rm, False) << 16)
            | (_check_reg(rn, False) << 5)
            | _check_reg(rd, False)
        )

    def lsl_imm(self, rd: int, rn: int, shift: int) -> None:
        assert 1 <= shift <= 63
        immr = (-shift) & 63
        imms = 63 - shift
        self.emit(
            0xD3400000
            | (immr << 16)
            | (imms << 10)
            | (_check_reg(rn, False) << 5)
            | _check_reg(rd, False)
        )

    def lsr_imm(self, rd: int, rn: int, shift: int) -> None:
        assert 1 <= shift <= 63
        self.emit(
            0xD340FC00
            | (shift << 16)
            | (_check_reg(rn, False) << 5)
            | _check_reg(rd, False)
        )

    # ---------------- Memory ----------------

    def ldr(self, rt: int, rn: int, imm_bytes: int = 0) -> None:
        assert imm_bytes >= 0 and imm_bytes % 8 == 0 and (imm_bytes // 8) < 4096
        self.emit(0xF9400000 | ((imm_bytes // 8) << 10) | (_check_reg(rn) << 5) | _check_reg(rt, False))

    def str(self, rt: int, rn: int, imm_bytes: int = 0) -> None:
        assert imm_bytes >= 0 and imm_bytes % 8 == 0 and (imm_bytes // 8) < 4096
        self.emit(0xF9000000 | ((imm_bytes // 8) << 10) | (_check_reg(rn) << 5) | _check_reg(rt, False))

    def strb(self, rt: int, rn: int, imm_bytes: int = 0) -> None:
        assert 0 <= imm_bytes < 4096
        self.emit(0x39000000 | (imm_bytes << 10) | (_check_reg(rn) << 5) | _check_reg(rt, False))

    def stp_pre(self, rt1: int, rt2: int, rn: int, simm_bytes: int) -> None:
        assert simm_bytes % 8 == 0 and -512 <= simm_bytes <= 504
        imm7 = (simm_bytes // 8) & 0x7F
        w = 0xA9800000 | (imm7 << 15) | (_check_reg(rt2) << 10) | (_check_reg(rn) << 5) | _check_reg(rt1)
        self.emit(w)

    def ldp_post(self, rt1: int, rt2: int, rn: int, simm_bytes: int) -> None:
        assert simm_bytes % 8 == 0 and -512 <= simm_bytes <= 504
        imm7 = (simm_bytes // 8) & 0x7F
        w = 0xA8C00000 | (imm7 << 15) | (_check_reg(rt2) << 10) | (_check_reg(rn) << 5) | _check_reg(rt1)
        self.emit(w)

    def ldr_d(self, dt: int, rn: int, imm_bytes: int = 0) -> None:
        assert imm_bytes >= 0 and imm_bytes % 8 == 0 and (imm_bytes // 8) < 4096
        self.emit(0xFD400000 | ((imm_bytes // 8) << 10) | (_check_reg(rn) << 5) | _check_reg(dt))

    def str_d(self, dt: int, rn: int, imm_bytes: int = 0) -> None:
        assert imm_bytes >= 0 and imm_bytes % 8 == 0 and (imm_bytes // 8) < 4096
        self.emit(0xFD000000 | ((imm_bytes // 8) << 10) | (_check_reg(rn) << 5) | _check_reg(dt))

    def ldr_d_reg_lsl3(self, dt: int, rn: int, rm: int) -> None:
        self.emit(0xFC607800 | (_check_reg(rm, False) << 16) | (_check_reg(rn) << 5) | _check_reg(dt))

    def str_d_reg_lsl3(self, dt: int, rn: int, rm: int) -> None:
        self.emit(0xFC207800 | (_check_reg(rm, False) << 16) | (_check_reg(rn) << 5) | _check_reg(dt))

    def ldr_q(self, qt: int, rn: int, imm_bytes: int = 0) -> None:
        assert imm_bytes >= 0 and imm_bytes % 16 == 0 and (imm_bytes // 16) < 4096
        self.emit(0x3DC00000 | ((imm_bytes // 16) << 10) | (_check_reg(rn) << 5) | _check_reg(qt))

    def str_q(self, qt: int, rn: int, imm_bytes: int = 0) -> None:
        assert imm_bytes >= 0 and imm_bytes % 16 == 0 and (imm_bytes // 16) < 4096
        self.emit(0x3D800000 | ((imm_bytes // 16) << 10) | (_check_reg(rn) << 5) | _check_reg(qt))

    def ldr_q_reg_lsl4(self, qt: int, rn: int, rm: int) -> None:
        self.emit(0x3CE07800 | (_check_reg(rm, False) << 16) | (_check_reg(rn) << 5) | _check_reg(qt))

    def str_q_reg_lsl4(self, qt: int, rn: int, rm: int) -> None:
        self.emit(0x3CA07800 | (_check_reg(rm, False) << 16) | (_check_reg(rn) << 5) | _check_reg(qt))

    # ---------------- Scalar FP64 ----------------

    def fmov_d(self, dd: int, dn: int) -> None:
        self.emit(0x1E604000 | (_check_reg(dn) << 5) | _check_reg(dd))

    def ucvtf_d_x(self, dd: int, xn: int) -> None:
        self.emit(0x9E630000 | (_check_reg(xn, False) << 5) | _check_reg(dd))

    def fcvtzs_x_d(self, xd: int, dn: int) -> None:
        self.emit(0x9E780000 | (_check_reg(dn) << 5) | _check_reg(xd, False))

    def fadd_d(self, dd: int, dn: int, dm: int) -> None:
        self.emit(0x1E602800 | (_check_reg(dm) << 16) | (_check_reg(dn) << 5) | _check_reg(dd))

    def fsub_d(self, dd: int, dn: int, dm: int) -> None:
        self.emit(0x1E603800 | (_check_reg(dm) << 16) | (_check_reg(dn) << 5) | _check_reg(dd))

    def fmul_d(self, dd: int, dn: int, dm: int) -> None:
        self.emit(0x1E600800 | (_check_reg(dm) << 16) | (_check_reg(dn) << 5) | _check_reg(dd))

    def fdiv_d(self, dd: int, dn: int, dm: int) -> None:
        self.emit(0x1E601800 | (_check_reg(dm) << 16) | (_check_reg(dn) << 5) | _check_reg(dd))

    def fmadd_d(self, dd: int, dn: int, dm: int, da: int) -> None:
        w = (
            0x1F400000
            | (_check_reg(dm) << 16)
            | (_check_reg(da) << 10)
            | (_check_reg(dn) << 5)
            | _check_reg(dd)
        )
        self.emit(w)

    def fmsub_d(self, dd: int, dn: int, dm: int, da: int) -> None:
        w = (
            0x1F408000
            | (_check_reg(dm) << 16)
            | (_check_reg(da) << 10)
            | (_check_reg(dn) << 5)
            | _check_reg(dd)
        )
        self.emit(w)

    def fabs_d(self, dd: int, dn: int) -> None:
        self.emit(0x1E60C000 | (_check_reg(dn) << 5) | _check_reg(dd))

    def fneg_d(self, dd: int, dn: int) -> None:
        self.emit(0x1E614000 | (_check_reg(dn) << 5) | _check_reg(dd))

    def fsqrt_d(self, dd: int, dn: int) -> None:
        self.emit(0x1E61C000 | (_check_reg(dn) << 5) | _check_reg(dd))

    def fcmp_d(self, dn: int, dm: int) -> None:
        self.emit(0x1E602000 | (_check_reg(dm) << 16) | (_check_reg(dn) << 5))

    def fcmp_d_zero(self, dn: int) -> None:
        self.emit(0x1E602008 | (_check_reg(dn) << 5))

    # ---------------- NEON 128-bit FP64 SIMD ----------------

    def movi_2d_zero(self, vd: int) -> None:
        """MOVI Vd.2D, #0 (canonical Apple Silicon 128-bit NEON zero idiom)."""
        self.emit(0x6F00E400 | _check_reg(vd))

    def and_v16b(self, vd: int, vn: int, vm: int) -> None:
        self.emit(0x4E201C00 | (_check_reg(vm) << 16) | (_check_reg(vn) << 5) | _check_reg(vd))

    def bic_v16b(self, vd: int, vn: int, vm: int) -> None:
        self.emit(0x4E601C00 | (_check_reg(vm) << 16) | (_check_reg(vn) << 5) | _check_reg(vd))

    def orr_v16b(self, vd: int, vn: int, vm: int) -> None:
        self.emit(0x4EA01C00 | (_check_reg(vm) << 16) | (_check_reg(vn) << 5) | _check_reg(vd))

    def bsl_v16b(self, vd: int, vn: int, vm: int) -> None:
        self.emit(0x6E601C00 | (_check_reg(vm) << 16) | (_check_reg(vn) << 5) | _check_reg(vd))

    def dup_2d_elem0(self, vd: int, vn: int) -> None:
        self.emit(0x4E080400 | (_check_reg(vn) << 5) | _check_reg(vd))

    def fadd_2d(self, vd: int, vn: int, vm: int) -> None:
        self.emit(0x4E60D400 | (_check_reg(vm) << 16) | (_check_reg(vn) << 5) | _check_reg(vd))

    def fsub_2d(self, vd: int, vn: int, vm: int) -> None:
        self.emit(0x4EE0D400 | (_check_reg(vm) << 16) | (_check_reg(vn) << 5) | _check_reg(vd))

    def fmul_2d(self, vd: int, vn: int, vm: int) -> None:
        self.emit(0x6E60DC00 | (_check_reg(vm) << 16) | (_check_reg(vn) << 5) | _check_reg(vd))

    def fdiv_2d(self, vd: int, vn: int, vm: int) -> None:
        self.emit(0x6E60FC00 | (_check_reg(vm) << 16) | (_check_reg(vn) << 5) | _check_reg(vd))

    def fneg_2d(self, vd: int, vn: int) -> None:
        self.emit(0x6EE0F800 | (_check_reg(vn) << 5) | _check_reg(vd))

    def fmla_2d(self, vd: int, vn: int, vm: int) -> None:
        self.emit(0x4E60CC00 | (_check_reg(vm) << 16) | (_check_reg(vn) << 5) | _check_reg(vd))

    def fmls_2d(self, vd: int, vn: int, vm: int) -> None:
        self.emit(0x4EE0CC00 | (_check_reg(vm) << 16) | (_check_reg(vn) << 5) | _check_reg(vd))

    def fmax_2d(self, vd: int, vn: int, vm: int) -> None:
        self.emit(0x4E60F400 | (_check_reg(vm) << 16) | (_check_reg(vn) << 5) | _check_reg(vd))

    def fmin_2d(self, vd: int, vn: int, vm: int) -> None:
        self.emit(0x4EE0F400 | (_check_reg(vm) << 16) | (_check_reg(vn) << 5) | _check_reg(vd))

    def fmaxnm_2d(self, vd: int, vn: int, vm: int) -> None:
        self.emit(0x4E60C400 | (_check_reg(vm) << 16) | (_check_reg(vn) << 5) | _check_reg(vd))

    def fminnm_2d(self, vd: int, vn: int, vm: int) -> None:
        self.emit(0x4EE0C400 | (_check_reg(vm) << 16) | (_check_reg(vn) << 5) | _check_reg(vd))

    def frintn_2d(self, vd: int, vn: int) -> None:
        self.emit(0x4E618800 | (_check_reg(vn) << 5) | _check_reg(vd))

    def fcvtns_2d(self, vd: int, vn: int) -> None:
        self.emit(0x4E61A800 | (_check_reg(vn) << 5) | _check_reg(vd))

    def scvtf_2d(self, vd: int, vn: int) -> None:
        self.emit(0x4E61D800 | (_check_reg(vn) << 5) | _check_reg(vd))

    def add_2d(self, vd: int, vn: int, vm: int) -> None:
        self.emit(0x4EE08400 | (_check_reg(vm) << 16) | (_check_reg(vn) << 5) | _check_reg(vd))

    def sub_2d(self, vd: int, vn: int, vm: int) -> None:
        self.emit(0x6EE08400 | (_check_reg(vm) << 16) | (_check_reg(vn) << 5) | _check_reg(vd))

    def shl_2d(self, vd: int, vn: int, shift: int) -> None:
        assert 0 <= shift <= 63
        self.emit(0x4F405400 | (shift << 16) | (_check_reg(vn) << 5) | _check_reg(vd))

    def ushr_2d(self, vd: int, vn: int, shift: int) -> None:
        assert 1 <= shift <= 64
        immh_immb = 64 - shift
        self.emit(0x6F400400 | (immh_immb << 16) | (_check_reg(vn) << 5) | _check_reg(vd))

    def fcmgt_2d(self, vd: int, vn: int, vm: int) -> None:
        self.emit(0x6EE0E400 | (_check_reg(vm) << 16) | (_check_reg(vn) << 5) | _check_reg(vd))

    def faddp_d(self, dd: int, vn: int) -> None:
        self.emit(0x7E70D800 | (_check_reg(vn) << 5) | _check_reg(dd))

    # ---------------- Hardware Counters ----------------

    def mrs_cntvct(self, xt: int) -> None:
        self.emit(0xD53BE040 | _check_reg(xt, False))

    def mrs_cntfrq(self, xt: int) -> None:
        self.emit(0xD53BE000 | _check_reg(xt, False))

    def isb(self) -> None:
        self.emit(0xD5033FDF)

    # ---------------- PC-Relative Addressing & Control Flow ----------------

    def adr(self, rd: int, label_name: str) -> None:
        idx = len(self.words)
        self.emit(0)

        def _patch(rel_bytes: int) -> int:
            if not (-(1 << 20) <= rel_bytes < (1 << 20)):
                raise ValueError(f"ADR target {label_name} out of range: {rel_bytes}")
            immlo = rel_bytes & 3
            immhi = (rel_bytes >> 2) & 0x7FFFF
            return 0x10000000 | (immlo << 29) | (immhi << 5) | _check_reg(rd, False)

        self._fixups.append((idx, label_name, _patch))

    def ldr_d_lit(self, dt: int, label_name: str) -> None:
        idx = len(self.words)
        self.emit(0)

        def _patch(rel_bytes: int) -> int:
            assert rel_bytes % 4 == 0 and -(1 << 20) <= rel_bytes < (1 << 20)
            imm19 = (rel_bytes >> 2) & 0x7FFFF
            return 0x5C000000 | (imm19 << 5) | _check_reg(dt)

        self._fixups.append((idx, label_name, _patch))

    def ldr_q_lit(self, qt: int, label_name: str) -> None:
        idx = len(self.words)
        self.emit(0)

        def _patch(rel_bytes: int) -> int:
            assert rel_bytes % 4 == 0 and -(1 << 20) <= rel_bytes < (1 << 20)
            imm19 = (rel_bytes >> 2) & 0x7FFFF
            return 0x9C000000 | (imm19 << 5) | _check_reg(qt)

        self._fixups.append((idx, label_name, _patch))

    def b(self, label_name: str) -> None:
        idx = len(self.words)
        self.emit(0)

        def _patch(rel_bytes: int) -> int:
            assert rel_bytes % 4 == 0
            imm26 = (rel_bytes >> 2) & 0x3FFFFFF
            return 0x14000000 | imm26

        self._fixups.append((idx, label_name, _patch))

    def bl(self, label_name: str) -> None:
        idx = len(self.words)
        self.emit(0)

        def _patch(rel_bytes: int) -> int:
            assert rel_bytes % 4 == 0
            imm26 = (rel_bytes >> 2) & 0x3FFFFFF
            return 0x94000000 | imm26

        self._fixups.append((idx, label_name, _patch))

    def b_cond(self, cond: str, label_name: str) -> None:
        cc = COND[cond.lower()]
        idx = len(self.words)
        self.emit(0)

        def _patch(rel_bytes: int) -> int:
            assert rel_bytes % 4 == 0 and -(1 << 20) <= rel_bytes < (1 << 20)
            imm19 = (rel_bytes >> 2) & 0x7FFFF
            return 0x54000000 | (imm19 << 5) | cc

        self._fixups.append((idx, label_name, _patch))

    def cbz(self, rt: int, label_name: str) -> None:
        idx = len(self.words)
        self.emit(0)

        def _patch(rel_bytes: int) -> int:
            assert rel_bytes % 4 == 0 and -(1 << 20) <= rel_bytes < (1 << 20)
            imm19 = (rel_bytes >> 2) & 0x7FFFF
            return 0xB4000000 | (imm19 << 5) | _check_reg(rt, False)

        self._fixups.append((idx, label_name, _patch))

    def cbnz(self, rt: int, label_name: str) -> None:
        idx = len(self.words)
        self.emit(0)

        def _patch(rel_bytes: int) -> int:
            assert rel_bytes % 4 == 0 and -(1 << 20) <= rel_bytes < (1 << 20)
            imm19 = (rel_bytes >> 2) & 0x7FFFF
            return 0xB5000000 | (imm19 << 5) | _check_reg(rt, False)

        self._fixups.append((idx, label_name, _patch))

    def ret(self, rn: int = LR) -> None:
        self.emit(0xD65F0000 | (_check_reg(rn, False) << 5))

    def svc(self, imm16: int = 0x80) -> None:
        self.emit(0xD4000001 | ((imm16 & 0xFFFF) << 5))

    def nop(self) -> None:
        self.emit(0xD503201F)

    def assemble(self) -> tuple[bytes, int]:
        while (len(self.words) * 4) % 16 != 0:
            self.nop()
        code_len = len(self.words) * 4
        all_labels = dict(self.labels)
        for name, ro_off in self._rodata_labels.items():
            all_labels[name] = code_len + ro_off

        resolved = list(self.words)
        for idx, target, patch_fn in self._fixups:
            if target not in all_labels:
                raise KeyError(f"Unresolved label: {target}")
            rel_bytes = all_labels[target] - (idx * 4)
            resolved[idx] = patch_fn(rel_bytes) & 0xFFFFFFFF

        raw_code = b"".join(struct.pack("<I", w) for w in resolved)
        return raw_code + bytes(self.rodata), code_len

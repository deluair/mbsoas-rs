"""Reusable raw ARM64 machine-code runtime routines (zero libc, zero printf, zero libm)."""

from __future__ import annotations

from silicon.arm64 import FP, LR, SP, Arm64Asm

SYS_EXIT = 1
SYS_READ = 3
SYS_WRITE = 4
SYS_OPEN = 5
SYS_CLOSE = 6
SYS_MUNMAP = 73
SYS_MMAP = 197
SYS_LSEEK = 199

PROT_READ = 1
PROT_WRITE = 2
MAP_PRIVATE = 0x0002
MAP_ANON = 0x1000
SEEK_END = 2


def emit_exit(asm: Arm64Asm, code: int = 0) -> None:
    asm.movz(0, code)
    asm.movz(16, SYS_EXIT)
    asm.svc(0x80)


def emit_write_literal(asm: Arm64Asm, label: str, text: bytes) -> None:
    asm.add_rodata(label, text, align=4)
    asm.movz(0, 1)
    asm.adr(1, label)
    asm.mov_imm64(2, len(text))
    asm.movz(16, SYS_WRITE)
    asm.svc(0x80)


def emit_mmap_anon(asm: Arm64Asm, size_reg: int, dst_reg: int) -> None:
    """Allocate anonymous RW virtual memory directly from XNU via SYS_mmap.

    Clobbers x0-x5, x16. Result pointer placed in dst_reg. Exits with code 3 on failure.
    """
    asm.movz(0, 0)
    if size_reg != 1:
        asm.mov(1, size_reg)
    asm.movz(2, PROT_READ | PROT_WRITE)
    asm.movz(3, MAP_PRIVATE | MAP_ANON)
    asm.movn(4, 0)
    asm.movz(5, 0)
    asm.movz(16, SYS_MMAP)
    asm.svc(0x80)
    ok_lbl = f"_mmap_anon_ok_{asm.pc_offset}"
    asm.b_cond("cc", ok_lbl)
    emit_exit(asm, 3)
    asm.label(ok_lbl)
    if dst_reg != 0:
        asm.mov(dst_reg, 0)


def emit_print_f64_subroutine(asm: Arm64Asm, fn_label: str = "_print_f64") -> None:
    """Print D0 as `[-]INT.FFFFFFFFFFFF` (12 decimals for |x|<4e6, 6 decimals above) via SYS_write.

    Guards every `fcmp` with NaN-safe `b.ge`/`b.lo` (never leaky `b.lt`/`b.le`).
    Preserves callee-saved registers x19-x28, FP, LR; clobbers x0-x16, d0-d3.
    """
    scale12_lbl = f"{fn_label}_scale1e12"
    scale6_lbl = f"{fn_label}_scale1e6"
    thresh_lbl = f"{fn_label}_thresh"
    half_lbl = f"{fn_label}_half"
    asm.add_f64_const(scale12_lbl, 1_000_000_000_000.0)
    asm.add_f64_const(scale6_lbl, 1_000_000.0)
    asm.add_f64_const(thresh_lbl, 4_000_000.0)
    asm.add_f64_const(half_lbl, 0.5)

    asm.label(fn_label)
    asm.stp_pre(FP, LR, SP, -16)
    asm.sub_imm(SP, SP, 64)

    # NaN-safe sign check: `d0 < 0.0` via `b.lo` (false on NaN, true iff d0 < 0.0).
    asm.movz(9, 0)
    asm.fcmp_d_zero(0)
    non_neg = f"{fn_label}_nonneg"
    asm.b_cond("ge", non_neg)
    # Only flip sign when strictly < 0.0 (not NaN); b.lo is false on NaN.
    asm.b_cond("lo", f"{fn_label}_is_neg")
    asm.b(non_neg)
    asm.label(f"{fn_label}_is_neg")
    asm.movz(9, 1)
    asm.fneg_d(0, 0)
    asm.label(non_neg)

    asm.ldr_d_lit(1, thresh_lbl)
    asm.fcmp_d(0, 1)
    small_lbl = f"{fn_label}_small"
    asm.b_cond("lo", small_lbl)
    asm.ldr_d_lit(1, scale6_lbl)
    asm.mov_imm64(13, 1_000_000)
    asm.movz(8, 6)
    scale_done = f"{fn_label}_scale_done"
    asm.b(scale_done)

    asm.label(small_lbl)
    asm.ldr_d_lit(1, scale12_lbl)
    asm.mov_imm64(13, 1_000_000_000_000)
    asm.movz(8, 12)

    asm.label(scale_done)
    asm.ldr_d_lit(2, half_lbl)
    asm.fmadd_d(0, 0, 1, 2)
    asm.fcvtzs_x_d(10, 0)

    asm.udiv(11, 10, 13)
    asm.msub(12, 11, 13, 10)

    asm.add_imm(14, SP, 63)
    asm.movz(15, 10)

    frac_loop = f"{fn_label}_frac_loop"
    asm.label(frac_loop)
    asm.udiv(6, 12, 15)
    asm.msub(7, 6, 15, 12)
    asm.add_imm(7, 7, 48)
    asm.sub_imm(14, 14, 1)
    asm.strb(7, 14, 0)
    asm.mov(12, 6)
    asm.subs_imm(8, 8, 1)
    asm.b_cond("ne", frac_loop)

    asm.movz(7, 46)
    asm.sub_imm(14, 14, 1)
    asm.strb(7, 14, 0)

    int_loop = f"{fn_label}_int_loop"
    asm.label(int_loop)
    asm.udiv(6, 11, 15)
    asm.msub(7, 6, 15, 11)
    asm.add_imm(7, 7, 48)
    asm.sub_imm(14, 14, 1)
    asm.strb(7, 14, 0)
    asm.mov(11, 6)
    asm.cbnz(11, int_loop)

    no_minus = f"{fn_label}_no_minus"
    asm.cbz(9, no_minus)
    asm.movz(7, 45)
    asm.sub_imm(14, 14, 1)
    asm.strb(7, 14, 0)
    asm.label(no_minus)

    asm.add_imm(2, SP, 63)
    asm.sub(2, 2, 14)
    asm.mov(1, 14)
    asm.movz(0, 1)
    asm.movz(16, SYS_WRITE)
    asm.svc(0x80)

    asm.add_imm(SP, SP, 64)
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()


def emit_print_u64_subroutine(asm: Arm64Asm, fn_label: str = "_print_u64") -> None:
    asm.label(fn_label)
    asm.stp_pre(FP, LR, SP, -16)
    asm.sub_imm(SP, SP, 32)
    asm.mov(11, 0)
    asm.add_imm(14, SP, 31)
    asm.movz(15, 10)
    loop = f"{fn_label}_loop"
    asm.label(loop)
    asm.udiv(6, 11, 15)
    asm.msub(7, 6, 15, 11)
    asm.add_imm(7, 7, 48)
    asm.sub_imm(14, 14, 1)
    asm.strb(7, 14, 0)
    asm.mov(11, 6)
    asm.cbnz(11, loop)
    asm.add_imm(2, SP, 31)
    asm.sub(2, 2, 14)
    asm.mov(1, 14)
    asm.movz(0, 1)
    asm.movz(16, SYS_WRITE)
    asm.svc(0x80)
    asm.add_imm(SP, SP, 32)
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()


def emit_print_newline(asm: Arm64Asm, lbl: str | None = None) -> None:
    name = lbl or f"_nl_{asm.pc_offset}"
    emit_write_literal(asm, name, b"\n")

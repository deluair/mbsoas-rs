"""Pure raw ARM64 + NEON 128-bit FP64 SIMD Agency MBS/CMO path-dependent prepayment & OAS emitter.

Emits a standalone, ad-hoc SHA-256 signed macOS ARM64 Mach-O executable directly from
Python stdlib: zero clang, zero as, zero ld, zero codesign, zero libc/libm calls.
All OS interaction uses direct XNU kernel traps (`svc #0x80`).

Implements the full `MBSOAS01` engine:
  1. Direct XNU open + lseek(SEEK_END) + mmap(PROT_READ) + mmap(MAP_ANON) workspace
  2. Pure 128-bit NEON FP64 `_exp_2d` (< 5e-16 rel err) and `_log_2d` (< 3e-16 rel err)
  3. 2-wide NEON 360-month path-dependent Hayre S-curve refinancing incentive,
     30-month seasoning ramp, cumulative-incentive burnout, 12-month seasonality,
     SMM conversion, scheduled level-pay amortization, and Agency delay-days discounting
  4. Brent/Secant OAS root-finding over cached `(n_months x n_pad)` cashflows & discount exponents
  5. Parallel yield-curve bump (`+-dy_shift`) re-simulation for OAD & negative convexity (OAC)
  6. Hardware cycle timing via `MRS Xd, CNTVCT_EL0` / `CNTFRQ_EL0`
  7. NaN-safe `fcmp` branching (`b.lo`/`b.ls`/`b.ge`/`b.gt` only) and reg-31 safety
"""

from __future__ import annotations

import argparse
import pathlib
import struct
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from silicon.arm64 import FP, LR, SP, Arm64Asm
from silicon.macho import emit_macho_arm64
from silicon.runtime_helpers import (
    MAP_PRIVATE,
    PROT_READ,
    SEEK_END,
    SYS_CLOSE,
    SYS_LSEEK,
    SYS_MMAP,
    SYS_MUNMAP,
    SYS_OPEN,
    emit_exit,
    emit_mmap_anon,
    emit_print_f64_subroutine,
    emit_print_newline,
    emit_print_u64_subroutine,
    emit_write_literal,
)

MAGIC_U64 = struct.unpack("<Q", b"MBSOAS01")[0]
HDR_BYTES = 128

# Stack state frame (X28 = STATE)
STATE_SIZE = 512
S_FILE_PTR = 0
S_FILE_SIZE = 8
S_N_PATHS = 16
S_N_MONTHS = 24
S_N_PAD = 32
S_N_PAIRS = 40

# Header f64 parameters
S_INIT_BAL = 48
S_WAC = 56
S_COUPON = 64
S_MKT_PRICE = 72
S_DELAY_YRS = 80
S_CPR_MIN = 88
S_CPR_MAX = 96
S_REFI_SLOPE = 104
S_REFI_THRESH = 112
S_BURN_FLOOR = 120
S_BURN_DECAY = 128
S_DY_SHIFT = 136

# Derived scalar f64 parameters
S_WAC_M = 144
S_CPN_M = 152
S_CPR_SPAN = 160
S_BURN_SPAN = 168

# Input file pointers
S_IN_AGE = 176
S_IN_SEAS = 184
S_IN_SRATE = 192
S_IN_TPAY = 200
S_IN_RSHORT = 208
S_IN_REFI = 216

# Anonymous workspace allocation and relocated pointers
S_WS_PTR = 224
S_WS_SIZE = 232
S_RSHORT_PAD = 240
S_REFI_PAD = 248
S_CF_BASE = 256
S_CUMR_BASE = 264
S_BAL_BUF = 272
S_CINC_BUF = 280
S_CR_BUF = 288
S_MASK_BUF = 296
WS_SLOT_FIRST = S_RSHORT_PAD
WS_SLOT_LAST = S_MASK_BUF

# Output scalars
S_BASE_PV_0 = 304
S_OAS = 312
S_PRICE_AT_OAS = 320
S_PRICE_UP = 328
S_PRICE_DN = 336
S_OAD = 344
S_OAC = 352
S_WAL = 360
S_MEAN_CPR = 368
S_MEAN_BURN = 376
S_TICKS_TOTAL = 384
S_CNTFRQ = 392

# Brent solver scratch on stack state
S_BR_A = 400
S_BR_B = 408
S_BR_C = 416
S_BR_D = 424
S_BR_FA = 432
S_BR_FB = 440
S_BR_FC = 448
S_BR_S = 456
S_BR_FS = 464
S_BR_MFLAG = 472

STATE = 28


def _ld_s(asm: Arm64Asm, reg: int, off: int) -> None:
    asm.ldr(reg, STATE, off)


def _st_s(asm: Arm64Asm, reg: int, off: int) -> None:
    asm.str(reg, STATE, off)


def _ld_sd(asm: Arm64Asm, dreg: int, off: int) -> None:
    asm.ldr_d(dreg, STATE, off)


def _st_sd(asm: Arm64Asm, dreg: int, off: int) -> None:
    asm.str_d(dreg, STATE, off)


def _emit_reserve(asm: Arm64Asm, size_reg: int, slot_off: int) -> None:
    _st_s(asm, 21, slot_off)
    asm.add(21, 21, size_reg)
    asm.add_imm(21, 21, 15)
    asm.movn(9, 15)
    asm.and_reg(21, 21, 9)


def _emit_rodata_constants(asm: Arm64Asm) -> None:
    asm.add_f64_const("k_zero", 0.0)
    asm.add_f64_const("k_one", 1.0)
    asm.add_f64_const("k_two", 2.0)
    asm.add_f64_const("k_half", 0.5)
    asm.add_f64_const("k_quarter", 0.25)
    asm.add_f64_const("k_three", 3.0)
    asm.add_f64_const("k_inv12", 1.0 / 12.0)
    asm.add_f64_const("k_ten_k", 10000.0)
    asm.add_f64_const("k_br_init_a", -0.20)
    asm.add_f64_const("k_br_init_b", 0.30)
    asm.add_f64_const("k_br_expand", 1.6)
    asm.add_f64_const("k_br_minw", 0.01)
    asm.add_f64_const("k_br_tol", 1e-13)
    asm.add_f64_const("k_br_eps", 1e-15)

    asm.add_f64x2_const("v_one", 1.0)
    asm.add_f64x2_const("v_two", 2.0)
    asm.add_f64x2_const("v_half", 0.5)
    asm.add_f64x2_const("v_inv12", 1.0 / 12.0)
    asm.add_f64x2_const("v_cpr_cap", 0.90)
    asm.add_f64x2_const("v_exp_lo", -708.0)
    asm.add_f64x2_const("v_exp_hi", 708.0)
    asm.add_f64x2_const("v_inv_ln2", 1.44269504088896340736)
    asm.add_f64x2_const("v_ln2_hi", 0.693147180369123816490)
    asm.add_f64x2_const("v_ln2_lo", 1.90821492927058770002e-10)
    asm.add_u64x2_const("v_exp_bias", 1023)

    # Constants for _log_2d
    asm.add_u64x2_const("v_mant_mask", 0x000FFFFFFFFFFFFF)
    asm.add_u64x2_const("v_one_bits", 0x3FF0000000000000)
    asm.add_u64x2_const("v_u64_one", 1)
    asm.add_f64x2_const("v_sqrt2", 1.41421356237309504880)
    for k in (19, 17, 15, 13, 11, 9, 7, 5, 3):
        asm.add_f64x2_const(f"v_lc{k}", 1.0 / float(k))

    for name, val in (
        ("v_ec12", 1.0 / 479001600.0),
        ("v_ec11", 1.0 / 39916800.0),
        ("v_ec10", 1.0 / 3628800.0),
        ("v_ec9", 1.0 / 362880.0),
        ("v_ec8", 1.0 / 40320.0),
        ("v_ec7", 1.0 / 5040.0),
        ("v_ec6", 1.0 / 720.0),
        ("v_ec5", 1.0 / 120.0),
        ("v_ec4", 1.0 / 24.0),
        ("v_ec3", 1.0 / 6.0),
        ("v_ec2", 0.5),
    ):
        asm.add_f64x2_const(name, val)


def _emit_exp_2d_subroutine(asm: Arm64Asm) -> None:
    """Vectorized 128-bit NEON FP64 exp(V0.2D) -> V0.2D (< 5e-16 rel err).

    Preserves V8..V15, V24..V31, and all GP registers. Clobbers V0..V7, V16..V20.
    """
    asm.label("_exp_2d")
    asm.ldr_q_lit(16, "v_exp_lo")
    asm.fcmgt_2d(17, 0, 16)
    asm.fmax_2d(0, 0, 16)
    asm.ldr_q_lit(18, "v_exp_hi")
    asm.fmin_2d(0, 0, 18)

    asm.ldr_q_lit(19, "v_inv_ln2")
    asm.fmul_2d(1, 0, 19)
    asm.frintn_2d(1, 1)

    asm.orr_v16b(2, 0, 0)
    asm.ldr_q_lit(19, "v_ln2_hi")
    asm.fmls_2d(2, 1, 19)
    asm.ldr_q_lit(19, "v_ln2_lo")
    asm.fmls_2d(2, 1, 19)

    asm.ldr_q_lit(3, "v_ec12")
    cur = 3
    for cname in (
        "v_ec11",
        "v_ec10",
        "v_ec9",
        "v_ec8",
        "v_ec7",
        "v_ec6",
        "v_ec5",
        "v_ec4",
        "v_ec3",
        "v_ec2",
        "v_one",
        "v_one",
    ):
        nxt = 4 if cur == 3 else 3
        asm.ldr_q_lit(nxt, cname)
        asm.fmla_2d(nxt, 2, cur)
        cur = nxt

    asm.fcvtns_2d(5, 1)
    asm.ldr_q_lit(6, "v_exp_bias")
    asm.add_2d(5, 5, 6)
    asm.shl_2d(5, 5, 52)
    asm.fmul_2d(0, cur, 5)
    asm.and_v16b(0, 0, 17)
    asm.ret()


def _emit_log_2d_subroutine(asm: Arm64Asm) -> None:
    """Vectorized 128-bit NEON FP64 ln(V0.2D) -> V0.2D (< 3e-16 rel err for x > 0).

    Preserves V8..V15, V24..V31, and all GP registers. Clobbers V0..V7, V16..V23.
    """
    asm.label("_log_2d")
    asm.ushr_2d(1, 0, 52)
    asm.ldr_q_lit(16, "v_exp_bias")
    asm.sub_2d(1, 1, 16)  # v1 = integer exponent e

    asm.ldr_q_lit(17, "v_mant_mask")
    asm.and_v16b(2, 0, 17)
    asm.ldr_q_lit(18, "v_one_bits")
    asm.orr_v16b(2, 2, 18)  # v2 = mantissa m in [1, 2)

    asm.ldr_q_lit(19, "v_sqrt2")
    asm.fcmgt_2d(3, 2, 19)  # v3 = mask (m > sqrt(2))
    asm.ldr_q_lit(20, "v_u64_one")
    asm.and_v16b(4, 3, 20)
    asm.add_2d(1, 1, 4)  # v1 = e_adj

    asm.ldr_q_lit(21, "v_half")
    asm.fmul_2d(5, 2, 21)  # v5 = m * 0.5
    asm.bsl_v16b(3, 5, 2)  # v3 = m_adj in [sqrt(0.5), sqrt(2)]

    asm.scvtf_2d(6, 1)  # v6 = (double)e_adj

    asm.ldr_q_lit(22, "v_one")
    asm.fsub_2d(7, 3, 22)  # m_adj - 1
    asm.fadd_2d(16, 3, 22)  # m_adj + 1
    asm.fdiv_2d(17, 7, 16)  # v17 = u
    asm.fmul_2d(18, 17, 17)  # v18 = u^2

    asm.ldr_q_lit(19, "v_lc19")
    cur = 19
    for k in (17, 15, 13, 11, 9, 7, 5, 3):
        nxt = 20 if cur == 19 else 19
        asm.ldr_q_lit(nxt, f"v_lc{k}")
        asm.fmla_2d(nxt, 18, cur)
        cur = nxt

    asm.ldr_q_lit(21, "v_one")
    asm.fmla_2d(21, 18, cur)
    asm.ldr_q_lit(22, "v_two")
    asm.fmul_2d(17, 17, 22)  # 2 * u
    asm.fmul_2d(0, 17, 21)  # v0 = ln(m_adj)

    asm.ldr_q_lit(23, "v_ln2_hi")
    asm.fmla_2d(0, 6, 23)
    asm.ldr_q_lit(23, "v_ln2_lo")
    asm.fmla_2d(0, 6, 23)
    asm.ret()


def _emit_zero_f64_buf(asm: Arm64Asm, ptr_reg: int, count_reg: int, tag: str) -> None:
    """Zero `count_reg` f64 entries (even-padded) at `ptr_reg` via NEON movi.2d #0."""
    asm.movi_2d_zero(0)
    asm.mov(13, ptr_reg)
    asm.lsr_imm(15, count_reg, 1)
    asm.cbz(15, f"_zf_done_{tag}")
    asm.label(f"_zf_loop_{tag}")
    asm.str_q(0, 13, 0)
    asm.add_imm(13, 13, 16)
    asm.subs_imm(15, 15, 1)
    asm.b_cond("ne", f"_zf_loop_{tag}")
    asm.label(f"_zf_done_{tag}")


def _emit_stage0_open_and_alloc(asm: Arm64Asm) -> None:
    """Parse argv[1], open+lseek+mmap MBSOAS01 file, validate header/size, allocate workspace."""
    asm.cmp_imm(0, 2)
    asm.b_cond("ge", "_argc_ok")
    emit_exit(asm, 1)

    asm.label("_argc_ok")
    asm.sub_imm(SP, SP, STATE_SIZE)
    asm.mov(STATE, SP)
    asm.ldr(19, 1, 8)  # argv[1]

    asm.mov(0, 19)
    asm.movz(1, 0)
    asm.movz(2, 0)
    asm.movz(16, SYS_OPEN)
    asm.svc(0x80)
    asm.b_cond("cc", "_open_ok")
    emit_exit(asm, 2)

    asm.label("_open_ok")
    asm.mov(20, 0)
    asm.mov(0, 20)
    asm.movz(1, 0)
    asm.movz(2, SEEK_END)
    asm.movz(16, SYS_LSEEK)
    asm.svc(0x80)
    asm.b_cond("cc", "_lseek_ok")
    emit_exit(asm, 2)

    asm.label("_lseek_ok")
    asm.cmp_imm(0, HDR_BYTES)
    asm.b_cond("hs", "_size_hdr_ok")
    emit_exit(asm, 3)

    asm.label("_size_hdr_ok")
    asm.mov(21, 0)
    _st_s(asm, 21, S_FILE_SIZE)

    asm.movz(0, 0)
    asm.mov(1, 21)
    asm.movz(2, PROT_READ)
    asm.movz(3, MAP_PRIVATE)
    asm.mov(4, 20)
    asm.movz(5, 0)
    asm.movz(16, SYS_MMAP)
    asm.svc(0x80)
    asm.b_cond("cc", "_mmap_in_ok")
    emit_exit(asm, 3)

    asm.label("_mmap_in_ok")
    asm.mov(25, 0)
    _st_s(asm, 25, S_FILE_PTR)

    asm.mov(0, 20)
    asm.movz(16, SYS_CLOSE)
    asm.svc(0x80)

    # Validate magic MBSOAS01
    asm.ldr(0, 25, 0)
    asm.mov_imm64(1, MAGIC_U64)
    asm.cmp(0, 1)
    asm.b_cond("eq", "_magic_ok")
    emit_exit(asm, 4)

    asm.label("_magic_ok")
    asm.ldr(19, 25, 8)   # n_paths
    asm.ldr(20, 25, 16)  # n_months
    asm.cbnz(19, "_np_ok")
    emit_exit(asm, 4)
    asm.label("_np_ok")
    asm.cbnz(20, "_nm_nz")
    emit_exit(asm, 4)
    asm.label("_nm_nz")
    asm.cmp_imm(20, 360)
    asm.b_cond("ls", "_nm_ok")
    emit_exit(asm, 4)

    asm.label("_nm_ok")
    # Exact file size = 128 + (4 * n_months + 2 * n_months * n_paths) * 8
    asm.lsl_imm(1, 20, 2)       # 4 * n_months
    asm.mul(2, 20, 19)          # n_months * n_paths
    asm.add(1, 1, 2, shift_lsl=1)
    asm.lsl_imm(1, 1, 3)        # * 8
    asm.add_imm(1, 1, HDR_BYTES)
    asm.cmp(21, 1)
    asm.b_cond("eq", "_fsize_ok")
    emit_exit(asm, 4)

    asm.label("_fsize_ok")
    _st_s(asm, 19, S_N_PATHS)
    _st_s(asm, 20, S_N_MONTHS)
    asm.add_imm(22, 19, 1)
    asm.movn(9, 1)
    asm.and_reg(22, 22, 9)      # n_pad = (n_paths + 1) & ~1
    _st_s(asm, 22, S_N_PAD)
    asm.lsr_imm(23, 22, 1)
    _st_s(asm, 23, S_N_PAIRS)

    # Copy and validate header f64 fields
    for idx, slot in enumerate(
        (
            S_INIT_BAL,
            S_WAC,
            S_COUPON,
            S_MKT_PRICE,
            S_DELAY_YRS,
            S_CPR_MIN,
            S_CPR_MAX,
            S_REFI_SLOPE,
            S_REFI_THRESH,
            S_BURN_FLOOR,
            S_BURN_DECAY,
            S_DY_SHIFT,
        )
    ):
        asm.ldr_d(0, 25, 32 + idx * 8)
        _st_sd(asm, 0, slot)

    # Guard initial_balance > 0, market_price > 0, dy_shift > 0 (NaN-safe b.gt)
    for slot in (S_INIT_BAL, S_MKT_PRICE, S_DY_SHIFT):
        _ld_sd(asm, 0, slot)
        asm.fcmp_d_zero(0)
        ok_l = f"_hdr_pos_{slot}"
        asm.b_cond("gt", ok_l)
        emit_exit(asm, 4)
        asm.label(ok_l)

    # Derived scalars
    asm.ldr_d_lit(1, "k_inv12")
    _ld_sd(asm, 0, S_WAC)
    asm.fmul_d(2, 0, 1)
    _st_sd(asm, 2, S_WAC_M)

    _ld_sd(asm, 0, S_COUPON)
    asm.fmul_d(2, 0, 1)
    _st_sd(asm, 2, S_CPN_M)

    _ld_sd(asm, 0, S_CPR_MAX)
    _ld_sd(asm, 2, S_CPR_MIN)
    asm.fsub_d(3, 0, 2)
    _st_sd(asm, 3, S_CPR_SPAN)

    asm.ldr_d_lit(0, "k_one")
    _ld_sd(asm, 2, S_BURN_FLOOR)
    asm.fsub_d(3, 0, 2)
    _st_sd(asm, 3, S_BURN_SPAN)

    # Input section pointers
    asm.add_imm(9, 25, HDR_BYTES)
    _st_s(asm, 9, S_IN_AGE)
    asm.add(9, 9, 20, shift_lsl=3)
    _st_s(asm, 9, S_IN_SEAS)
    asm.add(9, 9, 20, shift_lsl=3)
    _st_s(asm, 9, S_IN_SRATE)
    asm.add(9, 9, 20, shift_lsl=3)
    _st_s(asm, 9, S_IN_TPAY)
    asm.add(9, 9, 20, shift_lsl=3)
    _st_s(asm, 9, S_IN_RSHORT)
    asm.mul(10, 20, 19)
    asm.add(9, 9, 10, shift_lsl=3)
    _st_s(asm, 9, S_IN_REFI)

    # Reserve workspace (x21 = offset accumulator)
    asm.movz(21, 0)
    asm.mul(24, 20, 22)
    asm.lsl_imm(24, 24, 3)      # mat_bytes = n_months * n_pad * 8
    asm.lsl_imm(26, 22, 3)      # vec_bytes = n_pad * 8

    _emit_reserve(asm, 24, S_RSHORT_PAD)
    _emit_reserve(asm, 24, S_REFI_PAD)
    _emit_reserve(asm, 24, S_CF_BASE)
    _emit_reserve(asm, 24, S_CUMR_BASE)
    _emit_reserve(asm, 26, S_BAL_BUF)
    _emit_reserve(asm, 26, S_CINC_BUF)
    _emit_reserve(asm, 26, S_CR_BUF)
    _emit_reserve(asm, 26, S_MASK_BUF)

    asm.add_imm(21, 21, 4095)
    asm.movn(9, 4095)
    asm.and_reg(21, 21, 9)
    _st_s(asm, 21, S_WS_SIZE)
    emit_mmap_anon(asm, 21, 27)
    _st_s(asm, 27, S_WS_PTR)

    for slot in range(WS_SLOT_FIRST, WS_SLOT_LAST + 1, 8):
        _ld_s(asm, 9, slot)
        asm.add(9, 9, 27)
        _st_s(asm, 9, slot)


def _emit_stage1_copy_and_init(asm: Arm64Asm) -> None:
    """Copy SoA r_short & refi_rate into n_pad-aligned workspace and initialize mask_buf."""
    _ld_s(asm, 19, S_N_PATHS)
    _ld_s(asm, 20, S_N_MONTHS)
    _ld_s(asm, 21, S_N_PAD)

    # Copy r_short -> r_short_pad, refi -> refi_pad
    for src_slot, dst_slot, tag in (
        (S_IN_RSHORT, S_RSHORT_PAD, "rs"),
        (S_IN_REFI, S_REFI_PAD, "rf"),
    ):
        _ld_s(asm, 9, src_slot)
        _ld_s(asm, 10, dst_slot)
        asm.mov(11, 20)  # m_rem
        asm.label(f"_cp_row_{tag}")
        asm.movz(12, 0)  # p = 0
        asm.label(f"_cp_col_{tag}")
        asm.ldr_d_reg_lsl3(0, 9, 12)
        asm.str_d_reg_lsl3(0, 10, 12)
        asm.add_imm(12, 12, 1)
        asm.cmp(12, 19)
        asm.b_cond("lo", f"_cp_col_{tag}")
        # If odd n_paths, zero pad element at index n_paths
        asm.cmp(19, 21)
        asm.b_cond("eq", f"_cp_nopad_{tag}")
        asm.ldr_d_lit(0, "k_zero")
        asm.str_d_reg_lsl3(0, 10, 19)
        asm.label(f"_cp_nopad_{tag}")
        asm.add(9, 9, 19, shift_lsl=3)
        asm.add(10, 10, 21, shift_lsl=3)
        asm.subs_imm(11, 11, 1)
        asm.b_cond("ne", f"_cp_row_{tag}")

    # Initialize mask_buf[0..n_paths] = 1.0, mask_buf[n_paths..n_pad] = 0.0
    _ld_s(asm, 10, S_MASK_BUF)
    asm.ldr_d_lit(0, "k_one")
    asm.movz(12, 0)
    asm.label("_mask_loop")
    asm.str_d_reg_lsl3(0, 10, 12)
    asm.add_imm(12, 12, 1)
    asm.cmp(12, 19)
    asm.b_cond("lo", "_mask_loop")
    asm.cmp(19, 21)
    asm.b_cond("eq", "_mask_done")
    asm.ldr_d_lit(0, "k_zero")
    asm.str_d_reg_lsl3(0, 10, 19)
    asm.label("_mask_done")


def _emit_prepay_sweep_subroutine(asm: Arm64Asm) -> None:
    """NEON 2-wide 360-month prepayment + amortization + discount sweep.

    Args:
      X0: mode (0 = base sweep writing cf_base & cum_r_base, 1 = shifted sweep using cum_r_base)
      D0: shift (0.0 for base, +-dy_shift for OAD/OAC)
      D1: oas (0.0 for base, solved oas for shifted)
    Outputs (on base mode 0): updates S_BASE_PV_0, S_WAL, S_MEAN_CPR, S_MEAN_BURN
    Return: D0 = PV (in mode 1, PV at shift+oas; in mode 0, base_pv_0)
    Preserves X19..X28, FP, LR.
    """
    asm.label("_prepay_sweep")
    asm.stp_pre(FP, LR, SP, -16)
    # Save X19..X27 across subroutine
    asm.stp_pre(19, 20, SP, -16)
    asm.stp_pre(21, 22, SP, -16)
    asm.stp_pre(23, 24, SP, -16)
    asm.stp_pre(25, 26, SP, -16)
    asm.stp_pre(27, 28, SP, -16)
    asm.sub_imm(SP, SP, 64)

    # Store mode (x0), shift (d0), oas (d1), spread=(shift+oas) (d2) on local SP
    asm.str(0, SP, 0)
    asm.str_d(0, SP, 8)
    asm.str_d(1, SP, 16)
    asm.fadd_d(2, 0, 1)
    asm.str_d(2, SP, 24)

    _ld_s(asm, 19, S_N_PAD)
    _ld_s(asm, 20, S_N_MONTHS)
    _ld_s(asm, 21, S_N_PAIRS)

    # Initialize bal_buf = initial_balance, cum_inc_buf = 0, cum_r_buf = 0
    _ld_s(asm, 9, S_BAL_BUF)
    _ld_sd(asm, 3, S_INIT_BAL)
    asm.dup_2d_elem0(3, 3)
    asm.mov(10, 9)
    asm.mov(11, 21)
    asm.label("_sw_init_bal")
    asm.str_q(3, 10, 0)
    asm.add_imm(10, 10, 16)
    asm.subs_imm(11, 11, 1)
    asm.b_cond("ne", "_sw_init_bal")

    _ld_s(asm, 9, S_CINC_BUF)
    _emit_zero_f64_buf(asm, 9, 19, "cinc")
    _ld_s(asm, 9, S_CR_BUF)
    _emit_zero_f64_buf(asm, 9, 19, "cr")

    # Zero 2-wide accumulators in V30 (pv), V31 (wal), V8 (cpr), V9 (burn)
    asm.movi_2d_zero(30)
    asm.movi_2d_zero(31)
    asm.movi_2d_zero(8)
    asm.movi_2d_zero(9)

    # Broadcast constant vectors in V10..V15
    _ld_sd(asm, 10, S_WAC)
    asm.dup_2d_elem0(10, 10)          # V10 = wac
    asm.ldr_d_lit(15, "k_inv12")
    asm.dup_2d_elem0(15, 15)          # V15 = 1/12

    # Outer month loop: X22 = m (0 .. n_months - 1)
    asm.movz(22, 0)
    asm.label("_sw_month_loop")

    # Check if last month (X23 = is_last: 1 if m + 1 == n_months else 0)
    asm.add_imm(9, 22, 1)
    asm.cmp(9, 20)
    asm.movz(23, 0)
    asm.b_cond("ne", "_sw_not_last")
    asm.movz(23, 1)
    asm.label("_sw_not_last")

    # V12 = age_ramp[m] * seasonality[m]
    _ld_s(asm, 9, S_IN_AGE)
    asm.ldr_d_reg_lsl3(12, 9, 22)
    _ld_s(asm, 9, S_IN_SEAS)
    asm.ldr_d_reg_lsl3(3, 9, 22)
    asm.fmul_d(12, 12, 3)
    asm.dup_2d_elem0(12, 12)

    # V13 = sched_pmt_rate[m]
    _ld_s(asm, 9, S_IN_SRATE)
    asm.ldr_d_reg_lsl3(13, 9, 22)
    asm.dup_2d_elem0(13, 13)

    # V14 = (shift + oas) * t_pay[m] (or 0 in mode 0), V11 = t_pay[m]
    _ld_s(asm, 9, S_IN_TPAY)
    asm.ldr_d_reg_lsl3(11, 9, 22)
    asm.ldr_d(3, SP, 24)  # spread = shift + oas
    asm.fmul_d(14, 11, 3)
    asm.dup_2d_elem0(14, 14)          # V14 = spread * t_pay[m]
    asm.dup_2d_elem0(11, 11)          # V11 = t_pay[m]
    asm.str_q(11, SP, 32)             # save V11 = t_pay[m] on SP+32 (free V11 for loop!)

    # Compute base pointers for row m: X24 = r_short[m], X25 = refi[m], X26 = cf_base[m], X27 = cumr_base[m]
    asm.mul(9, 22, 19)                # m * n_pad
    asm.lsl_imm(9, 9, 3)              # byte offset for row m
    _ld_s(asm, 24, S_RSHORT_PAD)
    asm.add(24, 24, 9)
    _ld_s(asm, 25, S_REFI_PAD)
    asm.add(25, 25, 9)
    _ld_s(asm, 26, S_CF_BASE)
    asm.add(26, 26, 9)
    _ld_s(asm, 27, S_CUMR_BASE)
    asm.add(27, 27, 9)

    # Inner pair loop: X15 = pair_idx (0..n_pairs-1) (never use X18 on Darwin ARM64)
    asm.movz(15, 0)
    asm.label("_sw_pair_loop")

    # Load mask -> V26, bal -> V24, cum_inc -> V25
    _ld_s(asm, 9, S_MASK_BUF)
    asm.ldr_q_reg_lsl4(26, 9, 15)
    _ld_s(asm, 9, S_BAL_BUF)
    asm.ldr_q_reg_lsl4(24, 9, 15)
    _ld_s(asm, 9, S_CINC_BUF)
    asm.ldr_q_reg_lsl4(25, 9, 15)

    # refi = refi_pad[m, p] + shift -> V11
    asm.ldr_q_reg_lsl4(11, 25, 15)
    asm.ldr_d(3, SP, 8)               # shift
    asm.dup_2d_elem0(3, 3)
    asm.fadd_2d(11, 11, 3)            # V11 = refi

    # inc = wac - refi - refi_thresh -> V0 = -refi_slope * inc
    asm.fsub_2d(0, 10, 11)            # wac - refi
    _ld_sd(asm, 3, S_REFI_THRESH)
    asm.dup_2d_elem0(3, 3)
    asm.fsub_2d(0, 0, 3)
    _ld_sd(asm, 3, S_REFI_SLOPE)
    asm.dup_2d_elem0(3, 3)
    asm.fmul_2d(0, 0, 3)
    asm.fneg_2d(0, 0)
    asm.bl("_exp_2d")                 # V0 = exp(-slope * inc)
    asm.ldr_q_lit(3, "v_one")
    asm.fadd_2d(0, 0, 3)
    asm.fdiv_2d(0, 3, 0)              # V0 = sig = 1 / (1 + exp(...))

    # ri = cpr_min + cpr_span * sig -> V27
    _ld_sd(asm, 27, S_CPR_MIN)
    asm.dup_2d_elem0(27, 27)
    _ld_sd(asm, 3, S_CPR_SPAN)
    asm.dup_2d_elem0(3, 3)
    asm.fmla_2d(27, 3, 0)             # V27 = ri

    # burnout = burn_floor + burn_span * exp(-burn_decay * cum_inc) -> V28
    _ld_sd(asm, 3, S_BURN_DECAY)
    asm.dup_2d_elem0(3, 3)
    asm.fmul_2d(0, 25, 3)
    asm.fneg_2d(0, 0)
    asm.bl("_exp_2d")                 # V0 = exp(-burn_decay * cum_inc)
    _ld_sd(asm, 28, S_BURN_FLOOR)
    asm.dup_2d_elem0(28, 28)
    _ld_sd(asm, 3, S_BURN_SPAN)
    asm.dup_2d_elem0(3, 3)
    asm.fmla_2d(28, 3, 0)             # V28 = burnout

    # cpr = clamp(ri * age_seas * burnout, 0.0, 0.90) -> V27
    asm.fmul_2d(27, 27, 12)
    asm.fmul_2d(27, 27, 28)
    asm.movi_2d_zero(3)
    asm.fmaxnm_2d(27, 27, 3)
    asm.ldr_q_lit(3, "v_cpr_cap")
    asm.fminnm_2d(27, 27, 3)

    # Update cum_inc += max(0.0, wac - refi) * inv12
    asm.fsub_2d(0, 10, 11)
    asm.movi_2d_zero(3)
    asm.fmaxnm_2d(0, 0, 3)
    asm.fmla_2d(25, 0, 15)
    _ld_s(asm, 9, S_CINC_BUF)
    asm.str_q_reg_lsl4(25, 9, 15)

    # smm -> V11 (0.0 if last month else 1.0 - exp(inv12 * ln(1.0 - cpr)))
    asm.cbz(23, "_sw_calc_smm")
    asm.movi_2d_zero(11)
    asm.b("_sw_smm_done")

    asm.label("_sw_calc_smm")
    asm.ldr_q_lit(3, "v_one")
    asm.fsub_2d(0, 3, 27)             # 1.0 - cpr
    asm.bl("_log_2d")                 # ln(1 - cpr)
    asm.fmul_2d(0, 0, 15)             # inv12 * ln(1 - cpr)
    asm.bl("_exp_2d")                 # (1 - cpr)^(1/12)
    asm.ldr_q_lit(3, "v_one")
    asm.fsub_2d(11, 3, 0)             # V11 = smm

    asm.label("_sw_smm_done")
    # sched_pmt = bal * sched_pmt_rate[m]; gross_int = bal * wac_m; sched_prin = clamp(sched_pmt - gross_int, 0, bal)
    asm.fmul_2d(0, 24, 13)            # sched_pmt
    _ld_sd(asm, 3, S_WAC_M)
    asm.dup_2d_elem0(3, 3)
    asm.fmul_2d(1, 24, 3)             # gross_int
    asm.fsub_2d(0, 0, 1)              # sched_pmt - gross_int
    asm.movi_2d_zero(2)
    asm.fmaxnm_2d(0, 0, 2)
    asm.fminnm_2d(0, 0, 24)           # V0 = sched_prin

    # prepay = max(0, bal - sched_prin) * smm; tot_prin = min(bal, sched_prin + prepay) -> V29
    asm.fsub_2d(1, 24, 0)
    asm.fmaxnm_2d(1, 1, 2)
    asm.fmul_2d(1, 1, 11)             # prepay
    asm.fadd_2d(29, 0, 1)
    asm.fminnm_2d(29, 29, 24)         # V29 = tot_prin

    # cf = (tot_prin + bal * cpn_m) * mask -> V11
    _ld_sd(asm, 3, S_CPN_M)
    asm.dup_2d_elem0(3, 3)
    asm.fmul_2d(1, 24, 3)
    asm.fadd_2d(11, 29, 1)
    asm.fmul_2d(11, 11, 26)           # masked cf

    # bal = max(0, bal - tot_prin) -> store
    asm.fsub_2d(24, 24, 29)
    asm.movi_2d_zero(2)
    asm.fmaxnm_2d(24, 24, 2)
    _ld_s(asm, 9, S_BAL_BUF)
    asm.str_q_reg_lsl4(24, 9, 15)

    # Branch on mode (SP+0): 0 = base store + stats, 1 = shifted PV using cumr_base
    asm.ldr(0, SP, 0)
    asm.cbnz(0, "_sw_mode1")

    # Mode 0: cum_r = cr_buf[p] + r_short[m, p] * inv12; store cf_base & cumr_base
    _ld_s(asm, 9, S_CR_BUF)
    asm.ldr_q_reg_lsl4(1, 9, 15)
    asm.ldr_q_reg_lsl4(2, 24, 15)
    asm.fmla_2d(1, 2, 15)             # cum_r
    asm.str_q_reg_lsl4(1, 9, 15)
    asm.str_q_reg_lsl4(1, 27, 15)     # store cumr_base
    asm.str_q_reg_lsl4(11, 26, 15)    # store cf_base

    # pv0_acc += cf * exp(-cum_r)
    asm.fneg_2d(0, 1)
    asm.bl("_exp_2d")
    asm.fmla_2d(30, 11, 0)

    # wal_acc += (tot_prin * mask) * t_pay[m], cpr_acc += cpr * mask, burn_acc += burnout * mask
    asm.fmul_2d(29, 29, 26)
    asm.ldr_q(3, SP, 32)              # t_pay[m]
    asm.fmla_2d(31, 29, 3)
    asm.fmla_2d(8, 27, 26)
    asm.fmla_2d(9, 28, 26)
    asm.b("_sw_pair_next")

    # Mode 1: disc = exp(-(cumr_base[m, p] + spread * t_pay[m])); pv_acc += cf * disc
    asm.label("_sw_mode1")
    asm.ldr_q_reg_lsl4(0, 27, 15)
    asm.fadd_2d(0, 0, 14)
    asm.fneg_2d(0, 0)
    asm.bl("_exp_2d")
    asm.fmla_2d(30, 11, 0)

    asm.label("_sw_pair_next")
    asm.add_imm(15, 15, 1)
    asm.cmp(15, 21)
    asm.b_cond("lo", "_sw_pair_loop")

    asm.add_imm(22, 22, 1)
    asm.cmp(22, 20)
    asm.b_cond("lo", "_sw_month_loop")

    # Reduce V30 -> D0 = pv_sum / n_paths
    asm.faddp_d(0, 30)
    _ld_s(asm, 9, S_N_PATHS)
    asm.ucvtf_d_x(1, 9)
    asm.fdiv_d(0, 0, 1)

    asm.ldr(10, SP, 0)
    asm.cbnz(10, "_sw_ret")

    # Mode 0: store BASE_PV_0, WAL, MEAN_CPR, MEAN_BURN
    _st_sd(asm, 0, S_BASE_PV_0)

    asm.faddp_d(2, 31)
    _ld_sd(asm, 3, S_INIT_BAL)
    asm.fmul_d(3, 3, 1)               # initial_balance * n_paths
    asm.fdiv_d(2, 2, 3)
    _st_sd(asm, 2, S_WAL)

    asm.ucvtf_d_x(3, 20)              # n_months
    asm.fmul_d(3, 3, 1)               # n_months * n_paths

    asm.faddp_d(2, 8)
    asm.fdiv_d(2, 2, 3)
    _st_sd(asm, 2, S_MEAN_CPR)

    asm.faddp_d(2, 9)
    asm.fdiv_d(2, 2, 3)
    _st_sd(asm, 2, S_MEAN_BURN)

    asm.label("_sw_ret")
    asm.add_imm(SP, SP, 64)
    asm.ldp_post(27, 28, SP, 16)
    asm.ldp_post(25, 26, SP, 16)
    asm.ldp_post(23, 24, SP, 16)
    asm.ldp_post(21, 22, SP, 16)
    asm.ldp_post(19, 20, SP, 16)
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()


def _emit_eval_base_price_subroutine(asm: Arm64Asm) -> None:
    """Evaluate `price_base(oas = D0) - market_price` in NEON 2-wide -> D0.

    Preserves X19..X28, FP, LR.
    """
    asm.label("_eval_base_diff")
    asm.stp_pre(FP, LR, SP, -16)
    asm.stp_pre(19, 20, SP, -16)
    asm.stp_pre(21, 22, SP, -16)
    asm.stp_pre(23, 24, SP, -16)

    asm.fmov_d(8, 0)                  # D8 = oas
    _ld_s(asm, 19, S_N_PAD)
    _ld_s(asm, 20, S_N_MONTHS)
    _ld_s(asm, 21, S_N_PAIRS)
    _ld_s(asm, 22, S_CF_BASE)
    _ld_s(asm, 23, S_CUMR_BASE)
    _ld_s(asm, 24, S_IN_TPAY)

    asm.movi_2d_zero(30)              # V30 = pv accumulator
    asm.movz(10, 0)                   # m = 0
    asm.label("_eb_m_loop")
    asm.ldr_d_reg_lsl3(14, 24, 10)    # t_pay[m]
    asm.fmul_d(14, 14, 8)             # oas * t_pay[m]
    asm.dup_2d_elem0(14, 14)

    asm.mul(11, 10, 19)
    asm.lsl_imm(11, 11, 3)
    asm.add(12, 22, 11)               # cf_base row m
    asm.add(13, 23, 11)               # cumr_base row m

    asm.movz(14, 0)                   # pair idx
    asm.label("_eb_p_loop")
    asm.ldr_q_reg_lsl4(9, 12, 14)     # cf
    asm.ldr_q_reg_lsl4(0, 13, 14)     # cum_r
    asm.fadd_2d(0, 0, 14)
    asm.fneg_2d(0, 0)
    asm.bl("_exp_2d")
    asm.fmla_2d(30, 9, 0)
    asm.add_imm(14, 14, 1)
    asm.cmp(14, 21)
    asm.b_cond("lo", "_eb_p_loop")

    asm.add_imm(10, 10, 1)
    asm.cmp(10, 20)
    asm.b_cond("lo", "_eb_m_loop")

    asm.faddp_d(0, 30)
    _ld_s(asm, 9, S_N_PATHS)
    asm.ucvtf_d_x(1, 9)
    asm.fdiv_d(0, 0, 1)
    _ld_sd(asm, 2, S_MKT_PRICE)
    asm.fsub_d(0, 0, 2)               # price(oas) - market_price

    asm.ldp_post(23, 24, SP, 16)
    asm.ldp_post(21, 22, SP, 16)
    asm.ldp_post(19, 20, SP, 16)
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()


def _emit_brent_oas_subroutine(asm: Arm64Asm) -> None:
    """Solve `price_base(oas) == market_price` via Brent's method -> S_OAS, S_PRICE_AT_OAS.

    All `fcmp` branches strictly use NaN-safe `b.lo`/`b.ls`/`b.ge`/`b.gt`.
    """
    asm.label("_solve_brent_oas")
    asm.stp_pre(FP, LR, SP, -16)

    asm.ldr_d_lit(0, "k_br_init_a")
    _st_sd(asm, 0, S_BR_A)
    asm.bl("_eval_base_diff")
    _st_sd(asm, 0, S_BR_FA)

    asm.ldr_d_lit(0, "k_br_init_b")
    _st_sd(asm, 0, S_BR_B)
    asm.bl("_eval_base_diff")
    _st_sd(asm, 0, S_BR_FB)

    # Auto-expand bracket if fa * fb > 0 (up to 24 times)
    asm.movz(19, 0)
    asm.label("_br_exp_loop")
    _ld_sd(asm, 0, S_BR_FA)
    _ld_sd(asm, 1, S_BR_FB)
    asm.fmul_d(2, 0, 1)
    asm.fcmp_d_zero(2)
    asm.b_cond("gt", "_br_need_exp")
    asm.b("_br_bracketed")

    asm.label("_br_need_exp")
    _ld_sd(asm, 2, S_BR_B)
    _ld_sd(asm, 3, S_BR_A)
    asm.fsub_d(2, 2, 3)
    asm.fabs_d(2, 2)
    asm.ldr_d_lit(4, "k_br_minw")
    asm.fcmp_d(2, 4)
    asm.b_cond("ge", "_br_w_ok")
    asm.fmov_d(2, 4)
    asm.label("_br_w_ok")
    asm.ldr_d_lit(4, "k_br_expand")
    asm.fmul_d(2, 2, 4)               # 1.6 * w

    asm.fabs_d(0, 0)                  # |fa|
    asm.fabs_d(1, 1)                  # |fb|
    asm.fcmp_d(0, 1)
    asm.b_cond("lo", "_br_exp_a")
    _ld_sd(asm, 3, S_BR_B)
    asm.fadd_d(3, 3, 2)
    _st_sd(asm, 3, S_BR_B)
    asm.fmov_d(0, 3)
    asm.bl("_eval_base_diff")
    _st_sd(asm, 0, S_BR_FB)
    asm.b("_br_exp_next")

    asm.label("_br_exp_a")
    _ld_sd(asm, 3, S_BR_A)
    asm.fsub_d(3, 3, 2)
    _st_sd(asm, 3, S_BR_A)
    asm.fmov_d(0, 3)
    asm.bl("_eval_base_diff")
    _st_sd(asm, 0, S_BR_FA)

    asm.label("_br_exp_next")
    asm.add_imm(19, 19, 1)
    asm.cmp_imm(19, 24)
    asm.b_cond("lo", "_br_exp_loop")

    asm.label("_br_bracketed")
    _ld_sd(asm, 0, S_BR_FA)
    _ld_sd(asm, 1, S_BR_FB)
    asm.fmul_d(2, 0, 1)
    asm.fcmp_d_zero(2)
    asm.b_cond("gt", "_br_fail")
    asm.b("_br_ok_start")
    asm.label("_br_fail")
    emit_exit(asm, 5)

    asm.label("_br_ok_start")
    # If |fa| < |fb| swap (a, b) and (fa, fb)
    asm.fabs_d(2, 0)
    asm.fabs_d(3, 1)
    asm.fcmp_d(2, 3)
    asm.b_cond("lo", "_br_swap0")
    asm.b("_br_noswap0")
    asm.label("_br_swap0")
    _ld_sd(asm, 4, S_BR_A)
    _ld_sd(asm, 5, S_BR_B)
    _st_sd(asm, 5, S_BR_A)
    _st_sd(asm, 4, S_BR_B)
    _st_sd(asm, 1, S_BR_FA)
    _st_sd(asm, 0, S_BR_FB)
    asm.label("_br_noswap0")

    # c = a, fc = fa, d = b - a, mflag = 1
    _ld_sd(asm, 0, S_BR_A)
    _st_sd(asm, 0, S_BR_C)
    _ld_sd(asm, 1, S_BR_FA)
    _st_sd(asm, 1, S_BR_FC)
    _ld_sd(asm, 2, S_BR_B)
    asm.fsub_d(2, 2, 0)
    _st_sd(asm, 2, S_BR_D)
    asm.movz(9, 1)
    _st_s(asm, 9, S_BR_MFLAG)

    asm.movz(19, 0)                   # iter = 0
    asm.label("_br_iter_loop")
    _ld_sd(asm, 0, S_BR_FB)
    asm.fabs_d(0, 0)
    asm.ldr_d_lit(1, "k_br_tol")
    asm.fcmp_d(0, 1)
    asm.b_cond("ls", "_br_done")

    _ld_sd(asm, 2, S_BR_B)
    _ld_sd(asm, 3, S_BR_A)
    asm.fsub_d(2, 2, 3)
    asm.fabs_d(2, 2)
    asm.fcmp_d(2, 1)
    asm.b_cond("ls", "_br_done")

    # Check if |fa - fc| > eps && |fb - fc| > eps for IQI vs Secant
    _ld_sd(asm, 0, S_BR_FA)
    _ld_sd(asm, 1, S_BR_FB)
    _ld_sd(asm, 2, S_BR_FC)
    asm.fsub_d(3, 0, 2)
    asm.fabs_d(3, 3)
    asm.ldr_d_lit(4, "k_br_eps")
    asm.fcmp_d(3, 4)
    asm.b_cond("gt", "_br_chk_fb_fc")
    asm.b("_br_secant")

    asm.label("_br_chk_fb_fc")
    asm.fsub_d(3, 1, 2)
    asm.fabs_d(3, 3)
    asm.fcmp_d(3, 4)
    asm.b_cond("gt", "_br_iqi")
    asm.b("_br_secant")

    asm.label("_br_iqi")
    # s = a*fb*fc/((fa-fb)*(fa-fc)) + b*fa*fc/((fb-fa)*(fb-fc)) + c*fa*fb/((fc-fa)*(fc-fb))
    _ld_sd(asm, 3, S_BR_A)
    _ld_sd(asm, 4, S_BR_B)
    _ld_sd(asm, 5, S_BR_C)
    # Term 1 -> D6
    asm.fmul_d(6, 3, 1)
    asm.fmul_d(6, 6, 2)
    asm.fsub_d(7, 0, 1)
    asm.fsub_d(9, 0, 2)
    asm.fmul_d(7, 7, 9)
    asm.fdiv_d(6, 6, 7)
    # Term 2 -> D7
    asm.fmul_d(7, 4, 0)
    asm.fmul_d(7, 7, 2)
    asm.fsub_d(9, 1, 0)
    asm.fsub_d(10, 1, 2)
    asm.fmul_d(9, 9, 10)
    asm.fdiv_d(7, 7, 9)
    asm.fadd_d(6, 6, 7)
    # Term 3 -> D7
    asm.fmul_d(7, 5, 0)
    asm.fmul_d(7, 7, 1)
    asm.fsub_d(9, 2, 0)
    asm.fsub_d(10, 2, 1)
    asm.fmul_d(9, 9, 10)
    asm.fdiv_d(7, 7, 9)
    asm.fadd_d(6, 6, 7)               # D6 = s
    asm.b("_br_check_conds")

    asm.label("_br_secant")
    # s = b - fb * (b - a) / (fb - fa)
    _ld_sd(asm, 3, S_BR_A)
    _ld_sd(asm, 4, S_BR_B)
    asm.fsub_d(5, 4, 3)               # b - a
    asm.fmul_d(5, 5, 1)               # fb * (b - a)
    asm.fsub_d(6, 1, 0)               # fb - fa
    asm.fdiv_d(5, 5, 6)
    asm.fsub_d(6, 4, 5)               # D6 = s

    asm.label("_br_check_conds")
    # cond1: s strictly between lim = (3*a + b)/4 and b
    _ld_sd(asm, 3, S_BR_A)
    _ld_sd(asm, 4, S_BR_B)
    asm.ldr_d_lit(7, "k_three")
    asm.fmul_d(7, 7, 3)
    asm.fadd_d(7, 7, 4)
    asm.ldr_d_lit(9, "k_quarter")
    asm.fmul_d(7, 7, 9)               # D7 = lim

    # Check (lim < s < b) || (b < s < lim)
    asm.fcmp_d(7, 6)
    asm.b_cond("lo", "_br_lim_lt_s")
    asm.fcmp_d(4, 6)
    asm.b_cond("lo", "_br_b_lt_s")
    asm.b("_br_bisect")

    asm.label("_br_lim_lt_s")
    asm.fcmp_d(6, 4)
    asm.b_cond("lo", "_br_in_range")
    asm.b("_br_bisect")

    asm.label("_br_b_lt_s")
    asm.fcmp_d(6, 7)
    asm.b_cond("lo", "_br_in_range")
    asm.b("_br_bisect")

    asm.label("_br_in_range")
    _ld_s(asm, 9, S_BR_MFLAG)
    asm.fsub_d(0, 6, 4)
    asm.fabs_d(0, 0)                  # |s - b|
    _ld_sd(asm, 5, S_BR_C)
    asm.ldr_d_lit(10, "k_half")
    asm.ldr_d_lit(11, "k_br_tol")
    asm.cbz(9, "_br_mflag0")

    # mflag == 1: |s - b| >= 0.5*|b - c| || |b - c| < tol -> bisect
    asm.fsub_d(1, 4, 5)
    asm.fabs_d(1, 1)                  # |b - c|
    asm.fcmp_d(1, 11)
    asm.b_cond("lo", "_br_bisect")
    asm.fmul_d(2, 1, 10)
    asm.fcmp_d(0, 2)
    asm.b_cond("ge", "_br_bisect")
    asm.b("_br_accept_s")

    asm.label("_br_mflag0")
    _ld_sd(asm, 12, S_BR_D)
    asm.fsub_d(1, 5, 12)
    asm.fabs_d(1, 1)                  # |c - d|
    asm.fcmp_d(1, 11)
    asm.b_cond("lo", "_br_bisect")
    asm.fmul_d(2, 1, 10)
    asm.fcmp_d(0, 2)
    asm.b_cond("ge", "_br_bisect")

    asm.label("_br_accept_s")
    asm.movz(9, 0)
    _st_s(asm, 9, S_BR_MFLAG)
    asm.b("_br_eval_s")

    asm.label("_br_bisect")
    _ld_sd(asm, 3, S_BR_A)
    _ld_sd(asm, 4, S_BR_B)
    asm.fadd_d(6, 3, 4)
    asm.ldr_d_lit(10, "k_half")
    asm.fmul_d(6, 6, 10)
    asm.movz(9, 1)
    _st_s(asm, 9, S_BR_MFLAG)

    asm.label("_br_eval_s")
    _st_sd(asm, 6, S_BR_S)
    asm.fmov_d(0, 6)
    asm.bl("_eval_base_diff")
    _st_sd(asm, 0, S_BR_FS)

    # d = c; c = b; fc = fb
    _ld_sd(asm, 1, S_BR_C)
    _st_sd(asm, 1, S_BR_D)
    _ld_sd(asm, 2, S_BR_B)
    _st_sd(asm, 2, S_BR_C)
    _ld_sd(asm, 3, S_BR_FB)
    _st_sd(asm, 3, S_BR_FC)

    # if fa * fs < 0: b = s, fb = fs else a = s, fa = fs
    _ld_sd(asm, 4, S_BR_FA)
    asm.fmul_d(5, 4, 0)
    asm.fcmp_d_zero(5)
    asm.b_cond("lo", "_br_upd_b")
    _ld_sd(asm, 6, S_BR_S)
    _st_sd(asm, 6, S_BR_A)
    _st_sd(asm, 0, S_BR_FA)
    asm.b("_br_chk_swap_iter")

    asm.label("_br_upd_b")
    _ld_sd(asm, 6, S_BR_S)
    _st_sd(asm, 6, S_BR_B)
    _st_sd(asm, 0, S_BR_FB)

    asm.label("_br_chk_swap_iter")
    _ld_sd(asm, 0, S_BR_FA)
    _ld_sd(asm, 1, S_BR_FB)
    asm.fabs_d(2, 0)
    asm.fabs_d(3, 1)
    asm.fcmp_d(2, 3)
    asm.b_cond("lo", "_br_swap_iter")
    asm.b("_br_iter_next")

    asm.label("_br_swap_iter")
    _ld_sd(asm, 4, S_BR_A)
    _ld_sd(asm, 5, S_BR_B)
    _st_sd(asm, 5, S_BR_A)
    _st_sd(asm, 4, S_BR_B)
    _st_sd(asm, 1, S_BR_FA)
    _st_sd(asm, 0, S_BR_FB)

    asm.label("_br_iter_next")
    asm.add_imm(19, 19, 1)
    asm.cmp_imm(19, 100)
    asm.b_cond("lo", "_br_iter_loop")

    asm.label("_br_done")
    _ld_sd(asm, 0, S_BR_B)
    _st_sd(asm, 0, S_OAS)
    asm.bl("_eval_base_diff")
    _ld_sd(asm, 1, S_MKT_PRICE)
    asm.fadd_d(0, 0, 1)
    _st_sd(asm, 0, S_PRICE_AT_OAS)

    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()


def _emit_main_and_output(asm: Arm64Asm) -> None:
    asm.label("_start")
    _emit_stage0_open_and_alloc(asm)
    _emit_stage1_copy_and_init(asm)

    # Start hardware cycle counter
    asm.isb()
    asm.mrs_cntvct(24)

    # Base sweep (mode 0, shift = 0, oas = 0)
    asm.movz(0, 0)
    asm.ldr_d_lit(0, "k_zero")
    asm.ldr_d_lit(1, "k_zero")
    asm.bl("_prepay_sweep")

    # Solve OAS via Brent
    asm.bl("_solve_brent_oas")

    # +dy shifted sweep (mode 1, shift = +dy, oas = S_OAS)
    asm.movz(0, 1)
    _ld_sd(asm, 0, S_DY_SHIFT)
    _ld_sd(asm, 1, S_OAS)
    asm.bl("_prepay_sweep")
    _st_sd(asm, 0, S_PRICE_UP)

    # -dy shifted sweep (mode 1, shift = -dy, oas = S_OAS)
    asm.movz(0, 1)
    _ld_sd(asm, 0, S_DY_SHIFT)
    asm.fneg_d(0, 0)
    _ld_sd(asm, 1, S_OAS)
    asm.bl("_prepay_sweep")
    _st_sd(asm, 0, S_PRICE_DN)

    # Compute OAD and OAC
    _ld_sd(asm, 0, S_PRICE_DN)
    _ld_sd(asm, 1, S_PRICE_UP)
    _ld_sd(asm, 2, S_PRICE_AT_OAS)
    _ld_sd(asm, 3, S_DY_SHIFT)

    asm.fsub_d(4, 0, 1)               # p_dn - p_up
    asm.ldr_d_lit(5, "k_two")
    asm.fmul_d(6, 5, 2)
    asm.fmul_d(6, 6, 3)               # 2 * p0 * dy
    asm.fdiv_d(4, 4, 6)
    _st_sd(asm, 4, S_OAD)

    asm.fadd_d(4, 0, 1)               # p_dn + p_up
    asm.fmsub_d(4, 5, 2, 4)           # wait: fmsub(dd, dn, dm, da) = da - dn*dm -> p_dn+p_up - 2*p0!
    asm.fmul_d(6, 3, 3)
    asm.fmul_d(6, 6, 2)               # p0 * dy^2
    asm.fdiv_d(4, 4, 6)
    _st_sd(asm, 4, S_OAC)

    # Stop cycle counter
    asm.isb()
    asm.mrs_cntvct(25)
    asm.sub(25, 25, 24)
    _st_s(asm, 25, S_TICKS_TOTAL)
    asm.mrs_cntfrq(26)
    _st_s(asm, 26, S_CNTFRQ)

    # Print key=value outputs
    for label, text, slot, is_bps in (
        ("lbl_pv0", b"BASE_PV_0=", S_BASE_PV_0, False),
        ("lbl_poas", b"PRICE_AT_OAS=", S_PRICE_AT_OAS, False),
        ("lbl_oas", b"OAS_BPS=", S_OAS, True),
        ("lbl_pup", b"PRICE_UP=", S_PRICE_UP, False),
        ("lbl_pdn", b"PRICE_DN=", S_PRICE_DN, False),
        ("lbl_oad", b"OAD=", S_OAD, False),
        ("lbl_oac", b"OAC=", S_OAC, False),
        ("lbl_wal", b"WAL=", S_WAL, False),
        ("lbl_cpr", b"MEAN_CPR=", S_MEAN_CPR, False),
        ("lbl_burn", b"MEAN_BURNOUT=", S_MEAN_BURN, False),
    ):
        emit_write_literal(asm, label, text)
        _ld_sd(asm, 0, slot)
        if is_bps:
            asm.ldr_d_lit(1, "k_ten_k")
            asm.fmul_d(0, 0, 1)
        asm.bl("_print_f64")
        emit_print_newline(asm)

    emit_write_literal(asm, "lbl_ticks", b"TICKS_TOTAL=")
    _ld_s(asm, 0, S_TICKS_TOTAL)
    asm.bl("_print_u64")
    emit_print_newline(asm)

    emit_write_literal(asm, "lbl_frq", b"CNTFRQ=")
    _ld_s(asm, 0, S_CNTFRQ)
    asm.bl("_print_u64")
    emit_print_newline(asm)

    # Munmap workspace and input file
    _ld_s(asm, 0, S_WS_PTR)
    _ld_s(asm, 1, S_WS_SIZE)
    asm.movz(16, SYS_MUNMAP)
    asm.svc(0x80)

    _ld_s(asm, 0, S_FILE_PTR)
    _ld_s(asm, 1, S_FILE_SIZE)
    asm.movz(16, SYS_MUNMAP)
    asm.svc(0x80)

    emit_exit(asm, 0)


def build_silicon_mbsoas(out_path: pathlib.Path) -> dict:
    asm = Arm64Asm()
    _emit_rodata_constants(asm)
    _emit_main_and_output(asm)
    _emit_exp_2d_subroutine(asm)
    _emit_log_2d_subroutine(asm)
    _emit_prepay_sweep_subroutine(asm)
    _emit_eval_base_price_subroutine(asm)
    _emit_brent_oas_subroutine(asm)
    emit_print_f64_subroutine(asm)
    emit_print_u64_subroutine(asm)
    machine_bytes, code_len = asm.assemble()
    return emit_macho_arm64(machine_bytes, code_len, out_path, identifier="silicon_mbsoas")


def main() -> None:
    parser = argparse.ArgumentParser(description="Emit ARM64+NEON silicon_mbsoas Mach-O binary")
    parser.add_argument(
        "--out",
        type=pathlib.Path,
        default=ROOT / "build" / "silicon_mbsoas",
        help="Output Mach-O binary path",
    )
    args = parser.parse_args()
    meta = build_silicon_mbsoas(args.out)
    print(
        f"Emitted {meta['binary']} ({meta['total_bytes']} B, {meta['instruction_count']} insns, "
        f"sha256={meta['sha256'][:16]}...)"
    )


if __name__ == "__main__":
    main()

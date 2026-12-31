/*
 * Strict IEEE-754 C reference for MBSOAS01 path-dependent Agency MBS prepayment,
 * Brent/Secant OAS root-finding, parallel-shift OAD/OAC, and WAL.
 * Compile ONLY with: clang -O3 -mcpu=native -Wall -Wextra -Werror mbsoas.c -lm (NO -ffast-math).
 */

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MBSOAS_MAGIC_U64 0x313053414F53424DULL /* "MBSOAS01" LE */
#define HEADER_BYTES 128
#define CPR_CAP 0.90

typedef struct {
    uint64_t n_paths;
    uint64_t n_months;
    uint64_t flags;
    double initial_balance;
    double wac;
    double pass_through_coupon;
    double market_price;
    double delay_years;
    double cpr_min;
    double cpr_max;
    double refi_slope;
    double refi_thresh;
    double burn_floor;
    double burn_decay;
    double dy_shift;
    const double *age_ramp;
    const double *seasonality;
    const double *sched_pmt_rate;
    const double *t_pay;
    const double *r_short;
    const double *refi_rate;
} MbsoasData;

static double eval_base_price(
    const MbsoasData *d,
    const double *cf_base,
    const double *cum_r_base,
    double oas
) {
    const uint64_t np = d->n_paths;
    const uint64_t nm = d->n_months;
    double total = 0.0;
    for (uint64_t m = 0; m < nm; ++m) {
        const double oas_t = oas * d->t_pay[m];
        const double *cf_row = cf_base + m * np;
        const double *cr_row = cum_r_base + m * np;
        double row_sum = 0.0;
        for (uint64_t p = 0; p < np; ++p) {
            row_sum += cf_row[p] * exp(-(cr_row[p] + oas_t));
        }
        total += row_sum;
    }
    return total / (double)np;
}

static double brent_solve_oas(
    const MbsoasData *d,
    const double *cf_base,
    const double *cum_r_base
) {
    double a = -0.20;
    double b = 0.30;
    double fa = eval_base_price(d, cf_base, cum_r_base, a) - d->market_price;
    double fb = eval_base_price(d, cf_base, cum_r_base, b) - d->market_price;

    for (int ex = 0; ex < 24 && fa * fb > 0.0; ++ex) {
        double w = fabs(b - a);
        if (w < 0.01) w = 0.01;
        if (fabs(fa) < fabs(fb)) {
            a -= 1.6 * w;
            fa = eval_base_price(d, cf_base, cum_r_base, a) - d->market_price;
        } else {
            b += 1.6 * w;
            fb = eval_base_price(d, cf_base, cum_r_base, b) - d->market_price;
        }
    }

    if (fa * fb > 0.0) {
        fprintf(stderr, "Failed to bracket OAS root\n");
        exit(5);
    }

    if (fabs(fa) < fabs(fb)) {
        double tmp = a; a = b; b = tmp;
        tmp = fa; fa = fb; fb = tmp;
    }

    double c = a, fc = fa, dd = b - a;
    int mflag = 1;
    const double tol = 1e-13;

    for (int iter = 0; iter < 100; ++iter) {
        if (fabs(fb) <= 1e-13 || fabs(b - a) <= tol) {
            return b;
        }
        double s;
        if (fabs(fa - fc) > 1e-15 && fabs(fb - fc) > 1e-15) {
            s = a * fb * fc / ((fa - fb) * (fa - fc))
              + b * fa * fc / ((fb - fa) * (fb - fc))
              + c * fa * fb / ((fc - fa) * (fc - fb));
        } else {
            s = b - fb * (b - a) / (fb - fa);
        }

        double lim = (3.0 * a + b) * 0.25;
        int cond1 = !((s > lim && s < b) || (s < lim && s > b));
        int cond2 = mflag && fabs(s - b) >= 0.5 * fabs(b - c);
        int cond3 = !mflag && fabs(s - b) >= 0.5 * fabs(c - dd);
        int cond4 = mflag && fabs(b - c) < tol;
        int cond5 = !mflag && fabs(c - dd) < tol;
        if (cond1 || cond2 || cond3 || cond4 || cond5) {
            s = 0.5 * (a + b);
            mflag = 1;
        } else {
            mflag = 0;
        }

        double fs = eval_base_price(d, cf_base, cum_r_base, s) - d->market_price;
        dd = c;
        c = b;
        fc = fb;
        if (fa * fs < 0.0) {
            b = s; fb = fs;
        } else {
            a = s; fa = fs;
        }
        if (fabs(fa) < fabs(fb)) {
            double tmp = a; a = b; b = tmp;
            tmp = fa; fa = fb; fb = tmp;
        }
    }
    return b;
}

static double eval_shifted_pv(
    const MbsoasData *d,
    const double *cum_r_base,
    double shift,
    double oas
) {
    const uint64_t np = d->n_paths;
    const uint64_t nm = d->n_months;
    const double wac_m = d->wac / 12.0;
    const double cpn_m = d->pass_through_coupon / 12.0;
    const double inv12 = 1.0 / 12.0;
    const double cpr_span = d->cpr_max - d->cpr_min;
    const double burn_span = 1.0 - d->burn_floor;

    double *bal = (double *)malloc(np * sizeof(double));
    double *cum_inc = (double *)calloc(np, sizeof(double));
    if (!bal || !cum_inc) {
        fprintf(stderr, "OOM\n");
        exit(6);
    }
    for (uint64_t p = 0; p < np; ++p) bal[p] = d->initial_balance;

    double total_pv = 0.0;
    for (uint64_t m = 0; m < nm; ++m) {
        const double age_r = d->age_ramp[m];
        const double seas = d->seasonality[m];
        const double srate = d->sched_pmt_rate[m];
        const double spread_term = (shift + oas) * d->t_pay[m];
        const double *refi_row = d->refi_rate + m * np;
        const double *cr_row = cum_r_base + m * np;
        const int is_last = (m + 1 == nm);

        double row_pv = 0.0;
        for (uint64_t p = 0; p < np; ++p) {
            double b = bal[p];
            double ci = cum_inc[p];
            double refi = refi_row[p] + shift;

            double inc = d->wac - refi - d->refi_thresh;
            double sig = 1.0 / (1.0 + exp(-d->refi_slope * inc));
            double ri = d->cpr_min + cpr_span * sig;
            double burnout = d->burn_floor + burn_span * exp(-d->burn_decay * ci);
            double cpr = ri * age_r * burnout * seas;
            if (cpr < 0.0) cpr = 0.0;
            if (cpr > CPR_CAP) cpr = CPR_CAP;

            double pos_inc = d->wac - refi;
            if (pos_inc < 0.0) pos_inc = 0.0;
            cum_inc[p] = ci + pos_inc * inv12;

            double smm = is_last ? 0.0 : (1.0 - exp(inv12 * log(1.0 - cpr)));
            double sched_pmt = b * srate;
            double gross_int = b * wac_m;
            double sched_prin = sched_pmt - gross_int;
            if (sched_prin < 0.0) sched_prin = 0.0;
            if (sched_prin > b) sched_prin = b;

            double rem = b - sched_prin;
            if (rem < 0.0) rem = 0.0;
            double prepay = rem * smm;
            double tot_prin = sched_prin + prepay;
            if (tot_prin > b) tot_prin = b;

            double cf = tot_prin + b * cpn_m;
            double next_b = b - tot_prin;
            bal[p] = next_b < 0.0 ? 0.0 : next_b;

            row_pv += cf * exp(-(cr_row[p] + spread_term));
        }
        total_pv += row_pv;
    }

    free(bal);
    free(cum_inc);
    return total_pv / (double)np;
}

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "Usage: %s <mbsoas.bin>\n", argv[0]);
        return 1;
    }

    FILE *fp = fopen(argv[1], "rb");
    if (!fp) {
        perror("fopen");
        return 2;
    }
    if (fseek(fp, 0, SEEK_END) != 0) {
        fclose(fp);
        return 2;
    }
    long fsz = ftell(fp);
    if (fsz < HEADER_BYTES) {
        fclose(fp);
        fprintf(stderr, "Truncated header\n");
        return 3;
    }
    rewind(fp);

    uint8_t *buf = (uint8_t *)malloc((size_t)fsz);
    if (!buf) {
        fclose(fp);
        return 3;
    }
    if (fread(buf, 1, (size_t)fsz, fp) != (size_t)fsz) {
        free(buf);
        fclose(fp);
        return 3;
    }
    fclose(fp);

    uint64_t magic = 0;
    memcpy(&magic, buf, 8);
    if (magic != MBSOAS_MAGIC_U64) {
        free(buf);
        fprintf(stderr, "Bad magic\n");
        return 4;
    }

    MbsoasData d;
    memcpy(&d.n_paths, buf + 8, 8);
    memcpy(&d.n_months, buf + 16, 8);
    memcpy(&d.flags, buf + 24, 8);
    memcpy(&d.initial_balance, buf + 32, 8);
    memcpy(&d.wac, buf + 40, 8);
    memcpy(&d.pass_through_coupon, buf + 48, 8);
    memcpy(&d.market_price, buf + 56, 8);
    memcpy(&d.delay_years, buf + 64, 8);
    memcpy(&d.cpr_min, buf + 72, 8);
    memcpy(&d.cpr_max, buf + 80, 8);
    memcpy(&d.refi_slope, buf + 88, 8);
    memcpy(&d.refi_thresh, buf + 96, 8);
    memcpy(&d.burn_floor, buf + 104, 8);
    memcpy(&d.burn_decay, buf + 112, 8);
    memcpy(&d.dy_shift, buf + 120, 8);

    if (d.n_paths == 0 || d.n_months == 0 || d.n_months > 360 ||
        !isfinite(d.initial_balance) || d.initial_balance <= 0.0 ||
        !isfinite(d.market_price) || d.market_price <= 0.0 ||
        !isfinite(d.dy_shift) || d.dy_shift <= 0.0) {
        free(buf);
        fprintf(stderr, "Invalid header values\n");
        return 4;
    }

    if (d.n_paths > (UINT64_MAX - HEADER_BYTES - 32 * d.n_months) / (16 * d.n_months)) {
        free(buf);
        fprintf(stderr, "Header size overflow\n");
        return 4;
    }

    uint64_t expected_elems = 4 * d.n_months + 2 * d.n_months * d.n_paths;
    uint64_t expected_bytes = HEADER_BYTES + expected_elems * 8;
    if ((uint64_t)fsz != expected_bytes) {
        free(buf);
        fprintf(stderr, "File size mismatch\n");
        return 4;
    }

    const double *ptr = (const double *)(buf + HEADER_BYTES);
    d.age_ramp = ptr; ptr += d.n_months;
    d.seasonality = ptr; ptr += d.n_months;
    d.sched_pmt_rate = ptr; ptr += d.n_months;
    d.t_pay = ptr; ptr += d.n_months;
    d.r_short = ptr; ptr += d.n_months * d.n_paths;
    d.refi_rate = ptr;

    const uint64_t np = d.n_paths;
    const uint64_t nm = d.n_months;
    double *cf_base = (double *)malloc(np * nm * sizeof(double));
    double *cum_r_base = (double *)malloc(np * nm * sizeof(double));
    double *bal = (double *)malloc(np * sizeof(double));
    double *cum_inc = (double *)calloc(np, sizeof(double));
    double *cum_r = (double *)calloc(np, sizeof(double));
    if (!cf_base || !cum_r_base || !bal || !cum_inc || !cum_r) {
        fprintf(stderr, "OOM\n");
        return 6;
    }
    for (uint64_t p = 0; p < np; ++p) bal[p] = d.initial_balance;

    const double wac_m = d.wac / 12.0;
    const double cpn_m = d.pass_through_coupon / 12.0;
    const double inv12 = 1.0 / 12.0;
    const double cpr_span = d.cpr_max - d.cpr_min;
    const double burn_span = 1.0 - d.burn_floor;

    double pv0_sum = 0.0, wal_sum = 0.0, cpr_sum = 0.0, burn_sum = 0.0;
    for (uint64_t m = 0; m < nm; ++m) {
        const double age_r = d.age_ramp[m];
        const double seas = d.seasonality[m];
        const double srate = d.sched_pmt_rate[m];
        const double tp = d.t_pay[m];
        const double *r_row = d.r_short + m * np;
        const double *refi_row = d.refi_rate + m * np;
        double *cf_row = cf_base + m * np;
        double *cr_row = cum_r_base + m * np;
        const int is_last = (m + 1 == nm);

        double r_pv0 = 0.0, r_wal = 0.0, r_cpr = 0.0, r_burn = 0.0;
        for (uint64_t p = 0; p < np; ++p) {
            double b = bal[p];
            double ci = cum_inc[p];
            double refi = refi_row[p];

            double inc = d.wac - refi - d.refi_thresh;
            double sig = 1.0 / (1.0 + exp(-d.refi_slope * inc));
            double ri = d.cpr_min + cpr_span * sig;
            double burnout = d.burn_floor + burn_span * exp(-d.burn_decay * ci);
            double cpr = ri * age_r * burnout * seas;
            if (cpr < 0.0) cpr = 0.0;
            if (cpr > CPR_CAP) cpr = CPR_CAP;

            double pos_inc = d.wac - refi;
            if (pos_inc < 0.0) pos_inc = 0.0;
            cum_inc[p] = ci + pos_inc * inv12;

            double smm = is_last ? 0.0 : (1.0 - exp(inv12 * log(1.0 - cpr)));
            double sched_pmt = b * srate;
            double gross_int = b * wac_m;
            double sched_prin = sched_pmt - gross_int;
            if (sched_prin < 0.0) sched_prin = 0.0;
            if (sched_prin > b) sched_prin = b;

            double rem = b - sched_prin;
            if (rem < 0.0) rem = 0.0;
            double prepay = rem * smm;
            double tot_prin = sched_prin + prepay;
            if (tot_prin > b) tot_prin = b;

            double cf = tot_prin + b * cpn_m;
            double next_b = b - tot_prin;
            bal[p] = next_b < 0.0 ? 0.0 : next_b;

            double cr = cum_r[p] + r_row[p] * inv12;
            cum_r[p] = cr;
            cf_row[p] = cf;
            cr_row[p] = cr;

            r_pv0 += cf * exp(-cr);
            r_wal += tot_prin * tp;
            r_cpr += cpr;
            r_burn += burnout;
        }
        pv0_sum += r_pv0;
        wal_sum += r_wal;
        cpr_sum += r_cpr;
        burn_sum += r_burn;
    }

    double base_pv_0 = pv0_sum / (double)np;
    double wal = wal_sum / (d.initial_balance * (double)np);
    double mean_cpr = cpr_sum / (double)(nm * np);
    double mean_burnout = burn_sum / (double)(nm * np);

    double oas = brent_solve_oas(&d, cf_base, cum_r_base);
    double price_at_oas = eval_base_price(&d, cf_base, cum_r_base, oas);
    double price_up = eval_shifted_pv(&d, cum_r_base, d.dy_shift, oas);
    double price_dn = eval_shifted_pv(&d, cum_r_base, -d.dy_shift, oas);
    double oad = (price_dn - price_up) / (2.0 * price_at_oas * d.dy_shift);
    double oac = (price_dn + price_up - 2.0 * price_at_oas) / (price_at_oas * d.dy_shift * d.dy_shift);

    printf("BASE_PV_0=%.12f\n", base_pv_0);
    printf("PRICE_AT_OAS=%.12f\n", price_at_oas);
    printf("OAS_BPS=%.12f\n", oas * 10000.0);
    printf("PRICE_UP=%.12f\n", price_up);
    printf("PRICE_DN=%.12f\n", price_dn);
    printf("OAD=%.12f\n", oad);
    printf("OAC=%.12f\n", oac);
    printf("WAL=%.12f\n", wal);
    printf("MEAN_CPR=%.12f\n", mean_cpr);
    printf("MEAN_BURNOUT=%.12f\n", mean_burnout);

    free(bal);
    free(cum_inc);
    free(cum_r);
    free(cf_base);
    free(cum_r_base);
    free(buf);
    return 0;
}

// Historical OAS reference. Read common little-endian, month-major inputs
// before timing.
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

enum { M = 360, P = 256 };
static const double dy = 0.01, target = 101.5;
static const double seas[] = {0.85, 0.88, 0.96, 1.02, 1.09, 1.15,
                              1.16, 1.13, 1.04, 0.96, 0.89, 0.87};
typedef struct {
  double delay[M], refi[M][P], cum[M][P];
} Scenario;
typedef struct {
  double start;
  Scenario scenarios[3];
} Month;
typedef struct {
  double metrics[10];
} Result;
typedef struct {
  Month *book;
  Result *out;
  atomic_int next;
  int last;
} Block;

static double project(const Scenario *s, int start, double *monthly,
                      double *means) {
  double cpr_sum = 0, burn_sum = 0;
  double balance[P], incentive[P] = {0}, wal = 0;
  for (int i = 0; i < P; i++)
    balance[i] = 100;
  const double rate = 0.065 / 12;
  for (int m = 0; m < M; m++) {
    const double payment = -rate / expm1(-(M - m) * log1p(rate));
    const double ramp = fmin(1, (m + 1) / 30.);
    double pv = 0, principal = 0;
    for (int i = 0; i < P; i++) {
      double refi = fmax(0.0001, s->refi[m][i] + 0.014);
      double ri = 0.04 + 0.51 / (1 + exp(-180 * (0.065 - refi - 0.005)));
      double burn = 0.35 + 0.65 * exp(-6 * incentive[i]);
      double cpr = fmin(0.90, ri * ramp * burn * seas[(start + m) % 12]);
      cpr_sum += cpr;
      burn_sum += burn;
      incentive[i] += fmax(0, 0.065 - refi) / 12;
      double smm = m == M - 1 ? 0 : -expm1(log1p(-cpr) / 12);
      double bal = balance[i];
      double sched =
          m == M - 1 ? bal : fmin(bal, fmax(0, bal * payment - bal * rate));
      double pay = fmin(bal, sched + (bal - sched) * smm);
      balance[i] -= pay;
      principal += pay;
      pv += (pay + bal * (0.06 / 12)) * exp(-s->cum[m][i]);
    }
    monthly[m] = s->delay[m] * (pv / P);
    wal += principal * ((m + 1) / 12. + 24. / 365);
  }
  if (means) {
    means[0] = cpr_sum / (M * P);
    means[1] = burn_sum / (M * P);
  }
  return wal / (100 * P);
}

static double value(const double *monthly, double spread) {
  double pv = 0;
  for (int m = 0; m < M; m++)
    pv += monthly[m] * exp(-spread * ((m + 1) / 12. + 24. / 365));
  return pv;
}

static double solve(const double *monthly) {
  double a = -0.05;
  double b = 0.20;
  double fa = value(monthly, a) - target;
  double fb = value(monthly, b) - target;

  for (int ex = 0; ex < 24 && fa * fb > 0.0; ++ex) {
    double w = fabs(b - a);
    if (w < 0.01)
      w = 0.01;
    if (fabs(fa) < fabs(fb)) {
      a -= 1.6 * w;
      fa = value(monthly, a) - target;
    } else {
      b += 1.6 * w;
      fb = value(monthly, b) - target;
    }
  }

  if (fa * fb > 0.0) {
    fprintf(stderr, "Failed to bracket OAS root\n");
    exit(5);
  }

  if (fabs(fa) < fabs(fb)) {
    double tmp = a;
    a = b;
    b = tmp;
    tmp = fa;
    fa = fb;
    fb = tmp;
  }

  double c = a, fc = fa, dd = c;
  int mflag = 1;
  const double tol = 1e-15;

  for (int iter = 0; iter < 100; ++iter) {
    if (fb == 0 || fabs(b - a) <= tol) {
      return b;
    }
    double s;
    if (fabs(fa - fc) > 1e-15 && fabs(fb - fc) > 1e-15) {
      s = a * fb * fc / ((fa - fb) * (fa - fc)) +
          b * fa * fc / ((fb - fa) * (fb - fc)) +
          c * fa * fb / ((fc - fa) * (fc - fb));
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

    double fs = value(monthly, s) - target;
    if (fs == 0)
      return s;
    dd = c;
    c = b;
    fc = fb;
    if (fa * fs < 0.0) {
      b = s;
      fb = fs;
    } else {
      a = s;
      fa = fs;
    }
    if (fabs(fa) < fabs(fb)) {
      double tmp = a;
      a = b;
      b = tmp;
      tmp = fa;
      fa = fb;
      fb = tmp;
    }
  }
  exit(6);
}

static void *price(void *arg) {
  Block *block = arg;
  for (;;) {
    int first = atomic_fetch_add(&block->next, 2);
    if (first >= block->last)
      break;
    for (int i = first; i < first + 2 && i < block->last; i++) {
      const Month *row = &block->book[i];
      double base[M], up[M], down[M], means[2];
      double wal = project(&row->scenarios[0], row->start, base, means);
      double spread = solve(base), pv = value(base, spread);
      project(&row->scenarios[1], row->start, up, NULL);
      project(&row->scenarios[2], row->start, down, NULL);
      double u = value(up, spread), d = value(down, spread);
      block->out[i] = (Result){
          {value(base, 0), spread * 1e4, pv, u, d, (d - u) / (2 * dy * pv),
           ((u - pv) + (d - pv)) / (dy * dy * pv), wal, means[0], means[1]}};
    }
  }
  return NULL;
}

static double now(void) {
  struct timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  return t.tv_sec + t.tv_nsec * 1e-9;
}

int main(int argc, char **argv) {
  if (argc != 4)
    return 1;
  int n = atoi(argv[2]), workers = atoi(argv[3]);
  if (workers < 1 || workers > n || n > 10000)
    return 1;
  FILE *f = fopen(argv[1], "rb");
  Month *book = calloc(n, sizeof(Month));
  Result *out = calloc(n, sizeof(Result));
  pthread_t *ids = calloc(workers, sizeof(*ids));

  if (!f || !book || !out || !ids ||
      fread(book, sizeof(Month), n, f) != (size_t)n || fgetc(f) != EOF)
    return 2;
  fclose(f);
  printf("{\"times_ms\":[");
  for (int run = 0; run < 10; run++) {
    double start = now();
    Block block = {book, out, 0, n};
    for (int t = 0; t < workers; t++) {
      if (pthread_create(&ids[t], NULL, price, &block))
        return 3;
    }
    for (int t = 0; t < workers; t++)
      if (pthread_join(ids[t], NULL))
        return 4;
    double elapsed = (now() - start) * 1e3;
    if (run)
      printf("%s%.17g", run > 1 ? "," : "", elapsed);
  }
  printf("],\"values\":[");
  for (int i = 0; i < n; i++) {
    printf("%s[", i ? "," : "");
    for (int j = 0; j < 10; j++)
      printf("%s%.17g", j ? "," : "", out[i].metrics[j]);
    printf("]");
  }
  puts("]}");
  free(book);
  free(out);
  free(ids);
}

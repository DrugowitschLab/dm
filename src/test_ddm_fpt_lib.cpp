#include <iostream>
#include <memory>
#include <cmath>
#include <algorithm>
#include <string>
#include <vector>
#include <functional>
#include <limits>

#include "ddm_fpt_lib.h"


/* ---------------------------------------------------------------------------
 * Check helpers
 *
 * Each check prints its outcome and is counted. main() returns a non-zero exit
 * code if any check failed.
 * ------------------------------------------------------------------------- */

static int n_checks = 0;
static int n_failed = 0;

// checks that the condition ok holds
bool check(const std::string& what, bool ok)
{
    ++n_checks;
    if (!ok) ++n_failed;
    std::cout << what << (ok ? "  PASSED" : "  FAILED") << std::endl;
    return ok;
}

// checks that |value - expected| <= tol (fails for NaN values)
bool check_close(const std::string& what, double value, double expected, double tol)
{
    const bool ok = std::fabs(value - expected) <= tol;
    ++n_checks;
    if (!ok) ++n_failed;
    std::cout << what << ": " << value << " (expected " << expected
        << " +/- " << tol << ")" << (ok ? "  PASSED" : "  FAILED") << std::endl;
    return ok;
}


/* ---------------------------------------------------------------------------
 * Utility functions
 * ------------------------------------------------------------------------- */

// returns ExtArray that owns a copy of x, and returns last beyond x
ExtArray make_array(const std::vector<double>& x, double last)
{
    double* data = new double[x.size()];
    std::copy(x.begin(), x.end(), data);
    return ExtArray(ExtArray::shared_owner(data), last, static_cast<int>(x.size()));
}

// returns ExtArray that owns a copy of x, and returns x.back() beyond x
ExtArray make_array(const std::vector<double>& x)
{
    return make_array(x, x.back());
}

// returns the first n elements of x, as a vector
std::vector<double> to_vector(const ExtArray& x, int n)
{
    std::vector<double> v(n);
    for (int i = 0; i < n; ++i) v[i] = x[i];
    return v;
}

// returns maximum absolute difference between first n elements of x and y
double max_abs_diff(const ExtArray& x, const ExtArray& y, int n)
{
    double max_diff = 0.0;
    for (int i = 0; i < n; ++i)
        max_diff = std::max(max_diff, std::fabs(x[i] - y[i]));
    return max_diff;
}

// returns maximum absolute difference between the pdfs of two models
double max_pdfseq_diff(DMBase& dm1, DMBase& dm2, int n)
{
    ExtArray g11(n);
    ExtArray g12(n);
    ExtArray g21(n);
    ExtArray g22(n);
    dm1.pdfseq(n, g11, g12);
    dm2.pdfseq(n, g21, g22);
    return std::max(max_abs_diff(g11, g21, n), max_abs_diff(g12, g22, n));
}

// returns maximum of the first n elements of x
double max_value(const ExtArray& x, int n)
{
    double m = x[0];
    for (int i = 1; i < n; ++i) m = std::max(m, x[i]);
    return m;
}

double coth(double x)
{
    const double exp2x = std::exp(2 * x);
    return (exp2x + 1) / (exp2x - 1);
}

// mean first-passage time for constant drift and symmetric bounds at +/-bound
double mean_t_sym(double drift, double bound)
{
    if (drift == 0.0) return bound * bound;
    return bound / drift * std::tanh(bound * drift);
}

// probability of hitting upper bound, for constant drift, bounds at blo, bup
double p_up_asym(double drift, double blo, double bup)
{
    if (drift == 0.0) return -blo / (bup - blo);
    return std::expm1(-2 * drift * blo) /
           (std::exp(-2 * drift * blo) - std::exp(-2 * drift * bup));
}

/* The Euler-Maruyama method overshoots the bounds, which biases the sampled
 * first-passage times. This bias is to first order corrected by shifting the
 * bounds outwards by BETA sqrt(sig2 dt) (Broadie, Glasserman & Kou, 1997),
 * with BETA = -zeta(1/2) / sqrt(2 pi). */
const double EM_BETA = 0.5825971579390106;


// first-passage time statistics computed from density
struct PDFStats {
    double mass;                  // total probability mass
    double p_up;                  // probability of hitting upper bound
    double t_mean;                // mean first-passage time
    std::vector<double> cum_up;   // P(T <= t, upper bound) for requested t's
};

/* Computes statistics from the density up to time t_max, and P(T <= t, upper)
 * for each t in t_cum. The integrals use the trapezoidal rule with g(0) = 0.
 * Each t in t_cum needs to be a multiple of dt. */
PDFStats pdf_stats(DMBase& dm, double t_max,
                   const std::vector<double>& t_cum = std::vector<double>())
{
    const double dt = dm.dt();
    const int n = static_cast<int>(std::ceil(t_max / dt - 1e-9));
    ExtArray g1(n), g2(n);
    dm.pdfseq(n, g1, g2);
    double m1 = 0.0, m2 = 0.0, tm = 0.0;
    for (int i = 0; i < n; ++i) {
        const double w = i == n - 1 ? 0.5 : 1.0;
        m1 += w * g1[i] * dt;
        m2 += w * g2[i] * dt;
        tm += w * (i + 1) * dt * (g1[i] + g2[i]) * dt;
    }
    PDFStats s;
    s.mass = m1 + m2;
    s.p_up = m1 / s.mass;
    s.t_mean = tm / s.mass;
    for (double t : t_cum) {
        const int n_t = static_cast<int>(std::floor(t / dt + 1e-9));
        double m = 0.0;
        for (int i = 0; i < n_t; ++i) m += (i == n_t - 1 ? 0.5 : 1.0) * g1[i] * dt;
        s.cum_up.push_back(m);
    }
    return s;
}

/* As pdf_stats(), but for models created by make_dm(dt) for time steps dt and
 * dt / 2, and Richardson-extrapolated to remove the first-order discretisation
 * error, O(dt), of the integral equations. */
PDFStats pdf_stats_extrap(const std::function<std::unique_ptr<DMBase>(double)>& make_dm,
                          double dt, double t_max,
                          const std::vector<double>& t_cum = std::vector<double>())
{
    const PDFStats s1 = pdf_stats(*make_dm(dt), t_max, t_cum);
    const PDFStats s2 = pdf_stats(*make_dm(dt / 2), t_max, t_cum);
    PDFStats s;
    s.mass = 2 * s2.mass - s1.mass;
    s.p_up = 2 * s2.p_up - s1.p_up;
    s.t_mean = 2 * s2.t_mean - s1.t_mean;
    for (size_t i = 0; i < t_cum.size(); ++i)
        s.cum_up.push_back(2 * s2.cum_up[i] - s1.cum_up[i]);
    return s;
}

// returns ExtArray with elements f(i dt), i = 0, ..., ceil(t_max / dt) - 1
ExtArray sample_function(const std::function<double(double)>& f, double dt, double t_max)
{
    const int n = static_cast<int>(std::ceil(t_max / dt - 1e-9));
    std::vector<double> x(n);
    for (int i = 0; i < n; ++i) x[i] = f(i * dt);
    return make_array(x);
}


// first-passage time statistics computed from samples, with standard errors
struct SampleStats {
    int n;
    double p_up, p_up_se;
    double t_mean, t_mean_se;
    std::vector<double> t;       // sampled first-passage times
    std::vector<bool> up;        // true if upper bound was hit
};

// draws n samples with given seed, and computes their statistics
SampleStats sample_stats(DMBase& dm, int n, unsigned int seed)
{
    std::mt19937 rngeng(seed);
    SampleStats s;
    s.n = n;
    s.t.resize(n);
    s.up.resize(n);
    double n_up = 0.0, t_sum = 0.0, t2_sum = 0.0;
    for (int i = 0; i < n; ++i) {
        const DMSample x = dm.rand(rngeng);
        s.t[i] = x.t();
        s.up[i] = x.upper_bound();
        if (x.upper_bound()) n_up += 1.0;
        t_sum += x.t();
        t2_sum += x.t() * x.t();
    }
    s.p_up = n_up / n;
    s.p_up_se = std::sqrt(s.p_up * (1 - s.p_up) / n);
    s.t_mean = t_sum / n;
    s.t_mean_se = std::sqrt((t2_sum / n - s.t_mean * s.t_mean) / n);
    return s;
}

// returns fraction of samples with T <= t that hit the upper bound
double sample_cum_up(const SampleStats& s, double t)
{
    double m = 0.0;
    for (int i = 0; i < s.n; ++i)
        if (s.up[i] && s.t[i] <= t) m += 1.0;
    return m / s.n;
}

// checks sample p_up and mean t against expected values, within 4 std. errors
void check_samples(const std::string& name, const SampleStats& s,
                   double p_up_exp, double t_mean_exp)
{
    const double p_up_se = std::sqrt(p_up_exp * (1 - p_up_exp) / s.n);
    check_close(name + " P(upper)", s.p_up, p_up_exp, 4 * p_up_se);
    check_close(name + " <T>     ", s.t_mean, t_mean_exp, 4 * s.t_mean_se);
}

// checks sample P(T <= t, upper bound) against p_exp, within 4 std. errors
void check_sample_cum_up(const std::string& name, const SampleStats& s,
                         double t, double p_exp)
{
    const double se = std::sqrt(p_exp * (1 - p_exp) / s.n);
    check_close(name + " P(T <= " + std::to_string(t).substr(0, 4) + ", upper)",
                sample_cum_up(s, t), p_exp, 4 * se);
}


/* ---------------------------------------------------------------------------
 * Tests
 * ------------------------------------------------------------------------- */

void test_extarray()
{
    std::cout << "-- Testing ExtArray" << std::endl;

    ExtArray x = make_array({1.0, 2.0, 3.0});
    check("size() of 3-element array", x.size() == 3);
    check("elements of 3-element array", x[0] == 1.0 && x[1] == 2.0 && x[2] == 3.0);
    check("last element returned beyond size", x[3] == 3.0 && x[100] == 3.0);
    check("3-element array is not constant", !x.isconst());
    ExtArray xl = make_array({1.0, 2.0, 3.0}, 7.0);
    check("explicit last element returned beyond size", xl[2] == 3.0 && xl[3] == 7.0 && xl[50] == 7.0);

    ExtArray c = ExtArray::const_array(2.5);
    check("const_array() has size 0, is constant",
          c.size() == 0 && c.isconst() && c[0] == 2.5 && c[10] == 2.5);
    check("1-element array with same last element is constant",
          make_array({1.5}).isconst());
    check("1-element array with different last element is not constant",
          !make_array({1.5}, 2.0).isconst());
    check("2-element array with equal elements is not constant",
          !make_array({1.5, 1.5}).isconst());

    ExtArray w(4);
    for (int i = 0; i < 4; ++i) w[i] = 10.0 * i;
    check("writing to owned array", w.size() == 4 && w[0] == 0.0 && w[3] == 30.0);

    ExtArray cs = x.cumsum(0.5, 5);
    const std::vector<double> cs_exp = {0.5, 1.5, 3.0, 4.5, 6.0};
    check("cumsum() values and size", cs.size() == 5 && to_vector(cs, 5) == cs_exp);
    check("cumsum() returns final sum beyond size", cs[5] == 6.0 && cs[20] == 6.0);
    check("cumsum() of size 0 has size 0", x.cumsum(0.5, 0).size() == 0);

    const double dt = 0.1;
    check("deriv() of constant array is 0",
          c.deriv(dt).isconst() && c.deriv(dt)[0] == 0.0 && make_array({1.5}).deriv(dt)[3] == 0.0);
    // quadratic x(t) = t^2 at t = 0, dt, ..., 5 dt, with last element x(6 dt):
    // forward difference at 0, central differences for 1..5 (exact for
    // quadratics), backward difference to constant continuation at 6, then 0
    std::vector<double> q(6);
    for (int i = 0; i < 6; ++i) q[i] = (i * dt) * (i * dt);
    ExtArray dq = make_array(q, (6 * dt) * (6 * dt)).deriv(dt);
    double dq_err = std::fabs(dq[0] - dt);
    for (int i = 1; i < 6; ++i) dq_err = std::max(dq_err, std::fabs(dq[i] - 2 * i * dt));
    dq_err = std::max(dq_err, std::fabs(dq[6] - 11 * dt));
    check("deriv() of quadratic", dq.size() == 7 && dq_err < 1e-12 && dq[7] == 0.0 && dq[50] == 0.0);
    // 2-element array: forward difference at 0, central difference at 1
    ExtArray d2 = make_array({1.0, 0.8}).deriv(dt);
    check("deriv() of 2-element array",
          d2.size() == 3 && std::fabs(d2[0] - (-2.0)) < 1e-12 &&
          std::fabs(d2[1] - (-1.0)) < 1e-12 && d2[2] == 0.0 && d2[3] == 0.0);
    // 1-element array with different last element
    ExtArray d1 = make_array({1.0}, 0.6).deriv(dt);
    check("deriv() of 1-element array with different last element",
          d1.size() == 2 && std::fabs(d1[0] - (-2.0)) < 1e-12 &&
          std::fabs(d1[1] - (-2.0)) < 1e-12 && d1[2] == 0.0);
}


void test_factory()
{
    std::cout << "-- Testing class selection of factory functions" << std::endl;
    const double dt = 0.005;
    const int n = 200;
    ExtArray c0 = ExtArray::const_array(0.0);
    ExtArray c1 = ExtArray::const_array(1.0);
    ExtArray mu = ExtArray::const_array(0.8);
    ExtArray b = ExtArray::const_array(1.1);
    ExtArray mb = ExtArray::const_array(-1.1);
    ExtArray mu_var = make_array({0.8, 0.9, 1.0});
    ExtArray b_var = make_array({1.3, 1.2, 1.1});
    ExtArray mb_var = make_array({-1.3, -1.2, -1.1});
    ExtArray b_lo = ExtArray::const_array(-0.7);

    std::unique_ptr<DMBase> dm;
    dm.reset(DMBase::create(mu, b, dt));
    check("create(const drift, const bound) -> DMConstDriftConstBound",
          dynamic_cast<DMConstDriftConstBound*>(dm.get()) != nullptr);
    DMConstDriftConstBound dm_ccb(0.8, 1.1, dt);
    check("  and matches direct construction", max_pdfseq_diff(*dm, dm_ccb, n) == 0.0);
    dm.reset(DMBase::create(mu, b_var, dt));
    check("create(const drift, var. bound) -> DMConstDriftVarBound",
          dynamic_cast<DMConstDriftVarBound*>(dm.get()) != nullptr);
    DMConstDriftVarBound dm_cvb(0.8, b_var, dt);
    check("  and matches direct construction", max_pdfseq_diff(*dm, dm_cvb, n) == 0.0);
    dm.reset(DMBase::create(mu_var, b, dt));
    check("create(var. drift, const bound) -> DMVarDriftVarBound",
          dynamic_cast<DMVarDriftVarBound*>(dm.get()) != nullptr);
    DMVarDriftVarBound dm_vvb(mu_var, b, dt);
    check("  and matches direct construction", max_pdfseq_diff(*dm, dm_vvb, n) == 0.0);
    dm.reset(DMBase::createw(mu_var, b, 0.5, dt));
    check("createw() -> DMWVarDriftVarBound",
          dynamic_cast<DMWVarDriftVarBound*>(dm.get()) != nullptr);
    DMWVarDriftVarBound dm_w(mu_var, b, 0.5, dt);
    check("  and matches direct construction", max_pdfseq_diff(*dm, dm_w, n) == 0.0);

    dm.reset(DMBase::create(mu, c1, mb, b, c0, c0, dt));
    check("create(const drift, unit sig2, const sym. bounds) -> DMConstDriftConstBound",
          dynamic_cast<DMConstDriftConstBound*>(dm.get()) != nullptr);
    check("  and matches direct construction", max_pdfseq_diff(*dm, dm_ccb, n) == 0.0);
    dm.reset(DMBase::create(mu, c1, b_lo, b, c0, c0, dt));
    check("create(const drift, unit sig2, const asym. bounds) -> DMConstDriftConstABound",
          dynamic_cast<DMConstDriftConstABound*>(dm.get()) != nullptr);
    DMConstDriftConstABound dm_cca(0.8, -0.7, 1.1, dt);
    check("  and matches direct construction", max_pdfseq_diff(*dm, dm_cca, n) == 0.0);
    dm.reset(DMBase::create(mu_var, c1, mb, b, c0, c0, dt));
    check("create(var. drift, unit sig2, const sym. bounds) -> DMVarDriftVarBound",
          dynamic_cast<DMVarDriftVarBound*>(dm.get()) != nullptr);
    check("  and matches direct construction", max_pdfseq_diff(*dm, dm_vvb, n) == 0.0);
    dm.reset(DMBase::create(mu_var, c1, b_lo, b, c0, c0, dt));
    check("create(var. drift, unit sig2, const asym. bounds) -> DMGeneralDeriv",
          dynamic_cast<DMGeneralDeriv*>(dm.get()) != nullptr);
    DMGeneralDeriv dm_g(mu_var, c1, b_lo, b, c0, c0, dt);
    check("  and matches direct construction", max_pdfseq_diff(*dm, dm_g, n) == 0.0);
    dm.reset(DMBase::create(mu, ExtArray::const_array(1.5), mb, b, c0, c0, dt));
    check("create(const drift, non-unit sig2, const bounds) -> DMGeneralDeriv",
          dynamic_cast<DMGeneralDeriv*>(dm.get()) != nullptr);
    dm.reset(DMBase::create(mu, c1, mb_var, b_var, mb_var.deriv(dt), b_var.deriv(dt), dt));
    check("create(const drift, unit sig2, var. bounds) -> DMGeneralDeriv",
          dynamic_cast<DMGeneralDeriv*>(dm.get()) != nullptr);
    dm.reset(DMBase::create(mu, c1, mb, b, c0, c0, dt, 0.5));
    check("create(..., finite invleak) -> DMGeneralLeakDeriv",
          dynamic_cast<DMGeneralLeakDeriv*>(dm.get()) != nullptr);
    DMGeneralLeakDeriv dm_l(mu, c1, mb, b, c0, c0, 0.5, dt);
    check("  and matches direct construction", max_pdfseq_diff(*dm, dm_l, n) == 0.0);
    dm.reset(DMBase::create(mu_var, c1, b_lo, b, c0, c0, dt, 0.0));
    check("create(..., invleak = 0) -> DMGeneralDeriv",
          dynamic_cast<DMGeneralDeriv*>(dm.get()) != nullptr);
    check("  and matches direct construction", max_pdfseq_diff(*dm, dm_g, n) == 0.0);
    dm.reset(DMBase::create(mu, c1, mb, b, c0, c0, dt, 0.0));
    check("create(const drift, unit sig2, const sym. bounds, invleak = 0) -> DMConstDriftConstBound",
          dynamic_cast<DMConstDriftConstBound*>(dm.get()) != nullptr);
    dm.reset(DMBase::create(mu, c1, mb, b, c0, c0, dt,
                            std::numeric_limits<double>::infinity()));
    check("create(..., infinite invleak) -> DMConstDriftConstBound",
          dynamic_cast<DMConstDriftConstBound*>(dm.get()) != nullptr);
}


void test_pdfseq_diff()
{
    const double drift = 0.9;
    const double bound = 1.1;
    const double dt = 0.005;
    const int n = static_cast<int>(std::ceil(2.0 / dt));
    const double tol = 1e-7;

    DMConstDriftConstBound dmconstsym(drift, bound, dt);
    DMConstDriftConstABound dmconstasym(drift, -bound, bound, dt);
    DMConstDriftVarBound dmvarbound(drift, ExtArray::const_array(bound), dt);
    DMVarDriftVarBound dmvar(ExtArray::const_array(drift), ExtArray::const_array(bound), dt);
    DMGeneralDeriv dmgeneral(ExtArray::const_array(drift), ExtArray::const_array(1.0),
                             ExtArray::const_array(-bound), ExtArray::const_array(bound),
                             ExtArray::const_array(0.0), ExtArray::const_array(0.0), dt);

    std::cout << "-- Testing consistency of pdf across classes:" << std::endl <<
        "Reported value is maximum absolute difference between pdf's" << std::endl;
    check_close("DMConstDriftConstBound vs. DMConstDriftConstABound",
                max_pdfseq_diff(dmconstsym, dmconstasym, n), 0.0, tol);
    check_close("DMConstDriftConstBound vs. DMConstDriftVarBound   ",
                max_pdfseq_diff(dmconstsym, dmvarbound, n), 0.0, tol);
    check_close("DMConstDriftConstBound vs. DMVarDriftVarBound     ",
                max_pdfseq_diff(dmconstsym, dmvar, n), 0.0, tol);
    check_close("DMConstDriftConstBound vs. DMGeneralDeriv         ",
                max_pdfseq_diff(dmconstsym, dmgeneral, n), 0.0, tol);

    // constant drift / bounds given as long arrays, using time-varying code
    ExtArray drift_arr = make_array(std::vector<double>(50, drift));
    ExtArray bound_arr = make_array(std::vector<double>(50, bound));
    ExtArray mbound_arr = make_array(std::vector<double>(50, -bound));
    ExtArray sig2_arr = make_array(std::vector<double>(50, 1.0));
    DMConstDriftVarBound dmvarbound_arr(drift, bound_arr, dt);
    DMVarDriftVarBound dmvar_arr(drift_arr, bound_arr, dt);
    DMGeneralDeriv dmgeneral_arr(drift_arr, sig2_arr, mbound_arr, bound_arr,
                                 mbound_arr.deriv(dt), bound_arr.deriv(dt), dt);
    std::cout << "constant drift and bounds given as arrays" << std::endl;
    check_close("DMConstDriftConstBound vs. DMConstDriftVarBound   ",
                max_pdfseq_diff(dmconstsym, dmvarbound_arr, n), 0.0, tol);
    check_close("DMConstDriftConstBound vs. DMVarDriftVarBound     ",
                max_pdfseq_diff(dmconstsym, dmvar_arr, n), 0.0, tol);
    check_close("DMConstDriftConstBound vs. DMGeneralDeriv         ",
                max_pdfseq_diff(dmconstsym, dmgeneral_arr, n), 0.0, tol);

    // short and long-time series of different classes, over a wide time range
    const double dt2 = 0.0001;
    const int n2 = 100000;
    DMConstDriftConstBound dmconstsym2(drift, bound, dt2);
    DMConstDriftConstABound dmconstasym2(drift, -bound, bound, dt2);
    ExtArray g11(n2), g12(n2), g21(n2), g22(n2);
    dmconstsym2.pdfseq(n2, g11, g12);
    dmconstasym2.pdfseq(n2, g21, g22);
    bool finite = true;
    for (int i = 0; i < n2; ++i)
        finite = finite && std::isfinite(g11[i]) && std::isfinite(g12[i]) &&
                 std::isfinite(g21[i]) && std::isfinite(g22[i]) &&
                 g11[i] >= 0.0 && g12[i] >= 0.0 && g21[i] >= 0.0 && g22[i] >= 0.0;
    std::cout << "short and long-time series, t in [" << dt2 << ", " << n2 * dt2 << "]" << std::endl;
    check("densities are finite and non-negative", finite);
    check_close("DMConstDriftConstBound vs. DMConstDriftConstABound",
                std::max(max_abs_diff(g11, g21, n2), max_abs_diff(g12, g22, n2)), 0.0, tol);
    // relative differences, also at short times, where densities are tiny
    const double g_max = std::max(max_value(g11, n2), max_value(g12, n2));
    double max_rel_diff = 0.0;
    for (int i = 0; i < n2; ++i) {
        if (g11[i] > 1e-12 * g_max)
            max_rel_diff = std::max(max_rel_diff, std::fabs(g21[i] / g11[i] - 1));
        if (g12[i] > 1e-12 * g_max)
            max_rel_diff = std::max(max_rel_diff, std::fabs(g22[i] / g12[i] - 1));
    }
    check_close("maximum relative difference (densities > 1e-12 max.)",
                max_rel_diff, 0.0, 1e-6);
}


void test_pdfseq_varying()
{
    std::cout << "-- Testing pdf consistency for time-varying parameters" << std::endl;
    const double dt = 0.005;
    const int n = 400;
    const double tol = 1e-6;

    // time-varying drift and collapsing symmetric bound
    std::vector<double> mu_v(n), b_v(n), mb_v(n), a_v(n), ka2_v(n), a2_v(n);
    const double k = 0.7;
    for (int i = 0; i < n; ++i) {
        const double t = i * dt;
        mu_v[i] = 0.5 + 0.8 * std::sin(2 * t);
        b_v[i] = 0.6 + 0.7 * std::exp(-t);
        mb_v[i] = -b_v[i];
        a_v[i] = 0.8 + 0.5 * std::cos(3 * t);
        ka2_v[i] = k * a_v[i] * a_v[i];
        a2_v[i] = a_v[i] * a_v[i];
    }
    ExtArray mu = make_array(mu_v), b = make_array(b_v), mb = make_array(mb_v);
    ExtArray c1 = ExtArray::const_array(1.0);
    DMVarDriftVarBound dmvar(mu, b, dt);
    DMGeneralDeriv dmgeneral(mu, c1, mb, b, mb.deriv(dt), b.deriv(dt), dt);
    check_close("DMVarDriftVarBound vs. DMGeneralDeriv         ",
                max_pdfseq_diff(dmvar, dmgeneral, n), 0.0, tol);
    DMConstDriftVarBound dmcvar(0.5, b, dt);
    DMGeneralDeriv dmgeneral_c(ExtArray::const_array(0.5), c1, mb, b, mb.deriv(dt), b.deriv(dt), dt);
    check_close("DMConstDriftVarBound vs. DMGeneralDeriv       ",
                max_pdfseq_diff(dmcvar, dmgeneral_c, n), 0.0, tol);

    // weighted input dx = a (k a dt + dW) is drift k a^2, variance a^2
    DMWVarDriftVarBound dmw(make_array(a_v), b, k, dt);
    DMGeneralDeriv dmw_general(make_array(ka2_v), make_array(a2_v), mb, b,
                               mb.deriv(dt), b.deriv(dt), dt);
    check_close("DMWVarDriftVarBound vs. DMGeneralDeriv        ",
                max_pdfseq_diff(dmw, dmw_general, n), 0.0, tol);

    // non-unit variance sig2 is unit variance with drift and bound / sig
    const double sig = 1.5;
    DMGeneralDeriv dmsig(ExtArray::const_array(0.8), ExtArray::const_array(sig * sig),
                         ExtArray::const_array(-1.2), ExtArray::const_array(1.2),
                         ExtArray::const_array(0.0), ExtArray::const_array(0.0), dt);
    DMConstDriftConstBound dmsig_ref(0.8 / sig, 1.2 / sig, dt);
    check_close("DMGeneralDeriv (sig2 = 2.25) vs. rescaled     ",
                max_pdfseq_diff(dmsig, dmsig_ref, n), 0.0, tol);

    // negligible leak matches no leak, for asymmetric time-varying bounds
    std::vector<double> blo_v(n), sig2_v(n);
    for (int i = 0; i < n; ++i) {
        blo_v[i] = -0.9 - 0.3 * std::exp(-2 * i * dt);
        sig2_v[i] = 1.0 + 0.4 * std::sin(i * dt);
    }
    ExtArray blo = make_array(blo_v), sig2 = make_array(sig2_v);
    DMGeneralDeriv dmnoleak(mu, sig2, blo, b, blo.deriv(dt), b.deriv(dt), dt);
    DMGeneralLeakDeriv dmleak0(mu, sig2, blo, b, blo.deriv(dt), b.deriv(dt), 1e-9, dt);
    DMGeneralLeakDeriv dmleak(mu, sig2, blo, b, blo.deriv(dt), b.deriv(dt), 1.0, dt);
    check_close("DMGeneralLeakDeriv (invleak = 1e-9) vs. DMGeneralDeriv",
                max_pdfseq_diff(dmnoleak, dmleak0, n), 0.0, tol);
    check("DMGeneralLeakDeriv (invleak = 1) differs from DMGeneralDeriv",
          max_pdfseq_diff(dmnoleak, dmleak, n) > 0.01);

    // all densities integrate to (nearly) one, for long enough times, up to
    // the first-order discretisation error of the integral equations, O(dt)
    const int n_long = 4000;
    DMBase* dms[] = {&dmvar, &dmgeneral, &dmcvar, &dmw, &dmsig, &dmnoleak, &dmleak};
    const char* names[] = {"DMVarDriftVarBound", "DMGeneralDeriv", "DMConstDriftVarBound",
                           "DMWVarDriftVarBound", "DMGeneralDeriv (sig2 = 2.25)",
                           "DMGeneralDeriv (asym.)", "DMGeneralLeakDeriv"};
    for (int i = 0; i < 7; ++i)
        check_close(std::string("total probability mass, ") + names[i],
                    pdf_stats(*dms[i], n_long * dt).mass, 1.0, dt);
}


void test_pdfseq_zero_weights()
{
    std::cout << "-- Testing weighted integration with zero weights" << std::endl;
    const double dt = 0.005;
    const int n = 800;
    const double k = 0.7;
    // returns true if the first n elements of g1 and g2 are all finite
    auto finite = [](const ExtArray& g1, const ExtArray& g2, int n) {
        for (int i = 0; i < n; ++i)
            if (!std::isfinite(g1[i]) || !std::isfinite(g2[i])) return false;
        return true;
    };

    // m leading zero weights delay the densities by m steps, as x(t) = 0
    // until the weights become non-zero
    const int m = 100;
    std::vector<double> a_lead(m + 1, 0.0);
    a_lead[m] = 0.8;
    ExtArray b = ExtArray::const_array(1.1);
    DMWVarDriftVarBound dm_lead(make_array(a_lead), b, k, dt);
    DMWVarDriftVarBound dm_nolead(ExtArray::const_array(0.8), b, k, dt);
    ExtArray g1(n), g2(n), h1(n), h2(n);
    dm_lead.pdfseq(n, g1, g2);
    dm_nolead.pdfseq(n, h1, h2);
    double max_diff = 0.0, max_lead = 0.0;
    for (int i = 0; i < n; ++i) {
        if (i < m)
            max_lead = std::max(max_lead, std::max(std::fabs(g1[i]), std::fabs(g2[i])));
        else
            max_diff = std::max(max_diff, std::max(std::fabs(g1[i] - h1[i - m]),
                                                   std::fabs(g2[i] - h2[i - m])));
    }
    check("leading zero weights: finite densities", finite(g1, g2, n));
    check_close("leading zero weights: densities 0 before first weight", max_lead, 0.0, 0.0);
    check_close("leading zero weights: delayed densities", max_diff, 0.0, 1e-12);

    // zero weights within [0.5, 1) and [2, 2.5), for constant and collapsing
    // bounds, compared to tiny instead of zero weights
    std::vector<double> a_v(n), a_eps_v(n), b_v(n);
    for (int i = 0; i < n; ++i) {
        const double t = i * dt;
        const bool zero = (t >= 0.5 && t < 1.0) || (t >= 2.0 && t < 2.5);
        a_v[i] = zero ? 0.0 : 0.8 + 0.3 * std::cos(3 * t);
        a_eps_v[i] = zero ? 1e-6 : a_v[i];
        b_v[i] = 0.6 + 0.7 * std::exp(-t);
    }
    ExtArray a = make_array(a_v), a_eps = make_array(a_eps_v);
    const ExtArray bounds[] = {b, make_array(b_v)};
    const char* bound_names[] = {"constant bound", "collapsing bound"};
    for (int j = 0; j < 2; ++j) {
        DMWVarDriftVarBound dm(a, bounds[j], k, dt);
        DMWVarDriftVarBound dm_eps(a_eps, bounds[j], k, dt);
        dm.pdfseq(n, g1, g2);
        const std::string name = std::string("zero weights, ") + bound_names[j];
        check(name + ": finite densities", finite(g1, g2, n));
        check_close(name + ": vs. tiny weights", max_pdfseq_diff(dm, dm_eps, n), 0.0, 1e-8);
        check_close(name + ": total probability mass",
                    pdf_stats(dm, 4000 * dt).mass, 1.0, dt);
    }
    // with a constant bound, densities are 0 while weights are 0
    DMWVarDriftVarBound dm(a, b, k, dt);
    dm.pdfseq(n, g1, g2);
    double max_zero = 0.0;
    for (int i = 0; i < n; ++i)
        if (a_v[i] == 0.0)
            max_zero = std::max(max_zero, std::max(g1[i], g2[i]));
    check_close("zero weights, constant bound: densities 0 while weights 0",
                max_zero, 0.0, 0.0);
}


void test_pdfu_pdfl()
{
    std::cout << "-- Testing pdfu() and pdfl()" << std::endl;
    const double dt = 0.01;
    const int n = 200;
    DMConstDriftConstBound dmsym(0.9, 1.1, dt);
    DMConstDriftConstABound dmasym(0.9, -0.8, 1.2, dt);
    DMVarDriftVarBound dmgen(ExtArray::const_array(0.9), ExtArray::const_array(1.1), dt);

    // specialised (constant drift/bound) and generic implementations at grid
    DMBase* dms[] = {&dmsym, &dmasym, &dmgen};
    const char* names[] = {"DMConstDriftConstBound", "DMConstDriftConstABound",
                           "DMVarDriftVarBound (generic)"};
    for (int k = 0; k < 3; ++k) {
        ExtArray g1(n), g2(n);
        dms[k]->pdfseq(n, g1, g2);
        double max_diff = 0.0;
        for (int i : {0, 1, 9, 50, 199}) {
            const double t = (i + 1) * dt;
            max_diff = std::max(max_diff, std::fabs(dms[k]->pdfu(t) - g1[i]));
            max_diff = std::max(max_diff, std::fabs(dms[k]->pdfl(t) - g2[i]));
        }
        check_close(std::string(names[k]) + " pdfu/pdfl vs. pdfseq at grid points",
                    max_diff, 0.0, 1e-10);
        check(std::string(names[k]) + " pdfu(0) = pdfl(0) = 0",
              dms[k]->pdfu(0.0) == 0.0 && dms[k]->pdfl(0.0) == 0.0);
    }

    // generic implementation interpolates linearly between grid points
    ExtArray g1(n), g2(n);
    dmgen.pdfseq(n, g1, g2);
    check_close("generic pdfu between grid points", dmgen.pdfu(10.25 * dt),
                0.75 * g1[9] + 0.25 * g1[10], 1e-10);
    check_close("generic pdfl between grid points", dmgen.pdfl(10.5 * dt),
                0.5 * g2[9] + 0.5 * g2[10], 1e-10);
    // below dt, interpolates between 0 and first element, here for coarse dt
    DMVarDriftVarBound dmcoarse(ExtArray::const_array(0.9), ExtArray::const_array(1.1), 0.2);
    ExtArray gc1(1), gc2(1);
    dmcoarse.pdfseq(1, gc1, gc2);
    check_close("generic pdfu below dt", dmcoarse.pdfu(0.05), 0.25 * gc1[0], 1e-12 * gc1[0]);
    check("  with non-negligible density", gc1[0] > 0.1);
    // ... and approximates the exact density
    const double t = 0.3705;
    check_close("generic vs. specialised pdfu off grid", dmgen.pdfu(t), dmsym.pdfu(t),
                1e-3 * dmsym.pdfu(t));
    check_close("generic vs. specialised pdfl off grid", dmgen.pdfl(t), dmsym.pdfl(t),
                1e-3 * dmsym.pdfl(t));
}


void test_mnorm()
{
    const double drift = 0.9;
    const double bound = 1.1;
    const double dt = 0.005;
    const int n = static_cast<int>(std::ceil(2.0 / dt));
    DMConstDriftConstBound dm(drift, bound, dt);
    ExtArray g1(n), g2(n);
    dm.pdfseq(n, g1, g2);
    double g1sum = 0.0, gsum = 0.0;
    for (int i = 0; i < n; ++i)
        gsum += g1[i] + g2[i];
    dm.mnorm(g1, g2);
    double gsum_norm = 0.0;
    for (int i = 0; i < n; ++i) {
        gsum_norm += g1[i] + g2[i];
        g1sum += g1[i];
    }
    std::cout << "-- Testing probability density normalisation" << std::endl;
    std::cout << "Total probability mass before normalisation: " << gsum * dt << std::endl;
    check_close("Total probability mass after normalisation", gsum_norm * dt, 1.0, 1e-12);
    check_close("P(upper) after normalisation", g1sum * dt,
                p_up_asym(drift, -bound, bound), 1e-3);

    // removes negative values, and preserves ratio of remaining masses
    ExtArray h1 = make_array({0.5, -0.1, 0.3, 0.2});
    ExtArray h2 = make_array({0.1, 0.2, -0.05, 0.1});
    dm.mnorm(h1, h2);   // mnorm uses dt of dm
    double h1sum = 0.0, h2sum = 0.0;
    bool nonneg = true;
    for (int i = 0; i < 4; ++i) {
        h1sum += h1[i];
        h2sum += h2[i];
        nonneg = nonneg && h1[i] >= 0.0 && h2[i] >= 0.0;
    }
    check("negative values removed", nonneg && h1[1] == 0.0 && h2[2] == 0.0);
    check_close("total mass after normalisation", (h1sum + h2sum) * dt, 1.0, 1e-12);
    check_close("upper bound mass ratio preserved", h1sum / (h1sum + h2sum),
                1.0 / 1.4, 1e-12);

    // excess mass (here 1.5) is removed without causing negative values
    ExtArray e1 = make_array({150.0, 50.0, 0.01});
    ExtArray e2 = make_array({100.0, -5.0, 0.002});
    const double e1sum_before = 200.01, e2sum_before = 100.002;
    dm.mnorm(e1, e2);
    double e1sum = 0.0, e2sum = 0.0;
    nonneg = true;
    for (int i = 0; i < 3; ++i) {
        e1sum += e1[i];
        e2sum += e2[i];
        nonneg = nonneg && e1[i] >= 0.0 && e2[i] >= 0.0;
    }
    std::cout << "excess mass" << std::endl;
    check("no negative values", nonneg);
    check_close("total mass after normalisation", (e1sum + e2sum) * dt, 1.0, 1e-12);
    check_close("upper bound mass ratio preserved", e1sum / (e1sum + e2sum),
                e1sum_before / (e1sum_before + e2sum_before), 1e-12);
    // excess mass with an all-zero density
    ExtArray z1 = make_array({300.0, 10.0});
    ExtArray z2 = make_array({0.0, -1.0});
    dm.mnorm(z1, z2);
    check("excess mass with zero g2: g2 remains 0, total mass 1",
          z2[0] == 0.0 && z2[1] == 0.0 &&
          std::fabs((z1[0] + z1[1]) * dt - 1.0) < 1e-12);
    // no mass at all (e.g., densities at very short times): ratio is
    // undefined, so mass is split equally rather than producing NaN
    ExtArray o1 = make_array({0.0, 0.0});
    ExtArray o2 = make_array({-1.0, 0.0});
    dm.mnorm(o1, o2);
    check("no mass: mass split equally between last elements",
          o1[0] == 0.0 && o2[0] == 0.0 &&
          std::fabs(o1[1] * dt - 0.5) < 1e-12 && std::fabs(o2[1] * dt - 0.5) < 1e-12);
    // same for model densities that underflow to 0
    ExtArray u1(1), u2(1);
    DMConstDriftConstBound dm_short(drift, bound, 1e-4);
    dm_short.pdfseq(1, u1, u2);
    const bool u_zero = u1[0] == 0.0 && u2[0] == 0.0;
    dm_short.mnorm(u1, u2);
    check("zero model densities: finite and normalised after mnorm",
          u_zero && std::isfinite(u1[0]) && std::isfinite(u2[0]) &&
          std::fabs((u1[0] + u2[0]) * 1e-4 - 1.0) < 1e-12);
}


void test_rand()
{
    const double drift = 0.9;
    const double bound = 1.1;
    const double blo = -1.5;
    const double bup = 1.1;
    const double dt = 0.001;
    const int n = 20000;
    // bound shift to correct for Euler-Maruyama overshoot
    const double em = EM_BETA * std::sqrt(dt);

    DMConstDriftConstBound dmconstsym(drift, bound, dt);
    DMConstDriftConstABound dmconstasym1(drift, -bound, bound, dt);
    DMConstDriftVarBound dmvarbound1(drift, ExtArray::const_array(bound), dt);
    DMVarDriftVarBound dmvar1(ExtArray::const_array(drift), ExtArray::const_array(bound), dt);
    DMGeneralDeriv dmgeneral1(ExtArray::const_array(drift), ExtArray::const_array(1.0),
                             ExtArray::const_array(-bound), ExtArray::const_array(bound),
                             ExtArray::const_array(0.0), ExtArray::const_array(0.0), dt);
    DMConstDriftConstABound dmconstasym2(drift, blo, bup, dt);
    DMGeneralDeriv dmgeneral2(ExtArray::const_array(drift), ExtArray::const_array(1.0),
                             ExtArray::const_array(blo), ExtArray::const_array(bup),
                             ExtArray::const_array(0.0), ExtArray::const_array(0.0), dt);

    std::cout << "-- Testing sampling from diffusion models" << std::endl
        << "symmetric case, exact samplers" << std::endl;
    const double t_exp = mean_t_sym(drift, bound);
    const double p_exp = p_up_asym(drift, -bound, bound);
    check_samples("DMConstDriftConstBound ", sample_stats(dmconstsym, n, 1234), p_exp, t_exp);
    check_samples("DMConstDriftConstABound", sample_stats(dmconstasym1, n, 1234), p_exp, t_exp);
    std::cout << "symmetric case, Euler-Maruyama samplers "
        "(expected values for bounds shifted by " << em << ")" << std::endl;
    const double t_exp_em = mean_t_sym(drift, bound + em);
    const double p_exp_em = p_up_asym(drift, -bound - em, bound + em);
    check_samples("DMConstDriftVarBound   ", sample_stats(dmvarbound1, n, 1234), p_exp_em, t_exp_em);
    check_samples("DMVarDriftVarBound     ", sample_stats(dmvar1, n, 1234), p_exp_em, t_exp_em);
    check_samples("DMGeneralDeriv         ", sample_stats(dmgeneral1, n, 1234), p_exp_em, t_exp_em);

    std::cout << "asymmetric case" << std::endl;
    // mean first-passage times conditional on bounds
    const double bdiff = bup - blo;
    const double t_up_exp = bdiff / drift * coth(bdiff * drift) + blo / drift * coth(- blo * drift);
    const double t_lo_exp = bdiff / drift * coth(bdiff * drift) - bup / drift * coth(bup * drift);
    const double p_up_exp = p_up_asym(drift, blo, bup);
    SampleStats s = sample_stats(dmconstasym2, 100000, 1234);
    check_samples("DMConstDriftConstABound", s, p_up_exp,
                  p_up_exp * t_up_exp + (1 - p_up_exp) * t_lo_exp);
    double t_up = 0.0, t_up2 = 0.0, t_lo = 0.0, t_lo2 = 0.0, n_up = 0.0;
    for (int i = 0; i < s.n; ++i) {
        if (s.up[i]) { t_up += s.t[i]; t_up2 += s.t[i] * s.t[i]; n_up += 1.0; }
        else { t_lo += s.t[i]; t_lo2 += s.t[i] * s.t[i]; }
    }
    const double n_lo = s.n - n_up;
    t_up /= n_up;  t_lo /= n_lo;
    check_close("DMConstDriftConstABound <T|upper>", t_up, t_up_exp,
                4 * std::sqrt((t_up2 / n_up - t_up * t_up) / n_up));
    check_close("DMConstDriftConstABound <T|lower>", t_lo, t_lo_exp,
                4 * std::sqrt((t_lo2 / n_lo - t_lo * t_lo) / n_lo));
    const double bdiff_em = bdiff + 2 * em;
    const double blo_em = blo - em, bup_em = bup + em;
    const double t_up_exp_em = bdiff_em / drift * coth(bdiff_em * drift) + blo_em / drift * coth(- blo_em * drift);
    const double t_lo_exp_em = bdiff_em / drift * coth(bdiff_em * drift) - bup_em / drift * coth(bup_em * drift);
    const double p_up_exp_em = p_up_asym(drift, blo_em, bup_em);
    check_samples("DMGeneralDeriv (Euler-Maruyama)", sample_stats(dmgeneral2, n, 1234),
                  p_up_exp_em, p_up_exp_em * t_up_exp_em + (1 - p_up_exp_em) * t_lo_exp_em);
}


/**
 * Tests the fast samplers for constant drift and bounds.
 *
 * Compares the mean first-passage time and probability of hitting the upper
 * bound to their analytical values, and the probability of long first-passage
 * times (handled by the long-time series) to that computed from the
 * first-passage time density. Covers drift * bound below 1 (normal/exponential
 * proposal), above 1 (inverse-normal proposal), around the switch between the
 * two, and zero and negative drifts.
 **/
void test_rand_fast()
{
    const int n = 1000000;
    const double dt = 0.001;
    const double drifts[] = {0.0, 0.5, 0.999, 1.0, 1.5, 2.0, -1.2};
    const double bounds[] = {1.0, 1.0, 1.0,   1.0, 1.0, 0.8,  1.0};

    std::cout << "-- Testing fast sampling for constant drift and bounds" << std::endl;
    for (int c = 0; c < 7; ++c) {
        const double drift = drifts[c], bound = bounds[c];
        // inverse-normal sampler uses long-time series for normalised times
        // t / bound^2 >= 2.5 (normal/exponential sampler switches earlier)
        const double t_long = 2.5 * bound * bound;
        DMConstDriftConstBound dm(drift, bound, dt);
        SampleStats s = sample_stats(dm, n, 1234);

        const std::string name = "drift = " + std::to_string(drift).substr(0, 5) +
                                 ", bound = " + std::to_string(bound).substr(0, 3);
        check_samples(name, s, p_up_asym(drift, -bound, bound), mean_t_sym(drift, bound));

        // long-time probability from density up to 20 * t_long
        const int n_pdf = static_cast<int>(std::ceil(20 * t_long / dt));
        ExtArray g1(n_pdf), g2(n_pdf);
        dm.pdfseq(n_pdf, g1, g2);
        double long_frac_exp = 0.0;
        for (int i = 0; i < n_pdf; ++i)
            if ((i + 1) * dt > t_long) long_frac_exp += (g1[i] + g2[i]) * dt;
        double long_frac = 0.0;
        for (int i = 0; i < n; ++i)
            if (s.t[i] > t_long) long_frac += 1.0;
        long_frac /= n;
        check_close(name + " P(T > " + std::to_string(t_long).substr(0, 3) + ")",
                    long_frac, long_frac_exp,
                    4 * std::sqrt(long_frac_exp * (1 - long_frac_exp) / n));
    }

    // asymmetric bounds sample in steps with varying drift * bound
    DMConstDriftConstABound dm(2.0, -1.0, 0.6, dt);
    SampleStats s = sample_stats(dm, n, 1234);
    PDFStats p = pdf_stats(dm, 20.0, {0.1, 0.5});
    check_samples("asym. bounds, drift = 2, bounds = -1, 0.6", s, p.p_up, p.t_mean);
    check_sample_cum_up("asym. bounds", s, 0.1, p.cum_up[0]);
    check_sample_cum_up("asym. bounds", s, 0.5, p.cum_up[1]);
    // mirrored, with negative drift
    DMConstDriftConstABound dmneg(-2.0, -0.6, 1.0, dt);
    s = sample_stats(dmneg, n, 1234);
    p = pdf_stats(dmneg, 20.0, {0.1, 0.5});
    check_samples("asym. bounds, drift = -2, bounds = -0.6, 1", s, p.p_up, p.t_mean);
    check_sample_cum_up("asym. bounds, negative drift", s, 0.1, p.cum_up[0]);
    check_sample_cum_up("asym. bounds, negative drift", s, 0.5, p.cum_up[1]);

    // sampler choice depends on |drift|, and samples are symmetric in drift
    check("|drift| >= 1 uses inverse-normal sampler",
          dynamic_cast<FastDMSamplingInvNorm*>(FastDMSamplingBase::create(1.5).get()) != nullptr &&
          dynamic_cast<FastDMSamplingInvNorm*>(FastDMSamplingBase::create(-1.5).get()) != nullptr &&
          dynamic_cast<FastDMSamplingInvNorm*>(FastDMSamplingBase::create(-1.0).get()) != nullptr);
    check("|drift| < 1 uses normal/exponential sampler",
          dynamic_cast<FastDMSamplingNormExp*>(FastDMSamplingBase::create(0.5).get()) != nullptr &&
          dynamic_cast<FastDMSamplingNormExp*>(FastDMSamplingBase::create(-0.5).get()) != nullptr &&
          dynamic_cast<FastDMSamplingNormExp*>(FastDMSamplingBase::create(-0.999).get()) != nullptr);
    bool same = true;
    for (double drift : {0.5, 1.5}) {
        auto pos = FastDMSamplingBase::create(drift);
        auto neg = FastDMSamplingBase::create(-drift);
        std::mt19937 rng_pos(1234), rng_neg(1234);
        for (int i = 0; i < 1000; ++i)
            same = same && pos->rand(rng_pos) == neg->rand(rng_neg);
    }
    check("samplers for drift and -drift produce identical samples", same);
}


/**
 * Tests Euler-Maruyama sampling for time-varying drift and bounds, by
 * comparing sample statistics to those of the density. The density is computed
 * for bounds shifted to correct for the Euler-Maruyama overshoot, and
 * extrapolated to remove its discretisation error.
 **/
void test_rand_varying()
{
    std::cout << "-- Testing sampling for time-varying drift and bounds" << std::endl;
    const double dt = 0.001;
    const double t_end = 3.0;  // time-varying parameters until t_end
    const double t_max = 6.0;  // time-horizon for density
    const int n = 50000;
    const double em = EM_BETA * std::sqrt(dt);
    const std::vector<double> t_cum = {0.3, 0.6, 1.0, 2.0};

    // step in drift, and bound collapsing from 1.5 to 0.5 until t = 2
    auto mu = [](double t) { return t < 0.5 ? 0.3 : 1.2; };
    auto b = [](double t) { return std::max(1.5 - 0.5 * t, 0.5); };
    DMVarDriftVarBound dm(sample_function(mu, dt, t_end), sample_function(b, dt, t_end), dt);
    SampleStats s = sample_stats(dm, n, 1234);
    PDFStats p = pdf_stats_extrap([&](double h) {
        return std::unique_ptr<DMBase>(new DMVarDriftVarBound(
            sample_function(mu, h, t_end),
            sample_function([&](double t) { return b(t) + em; }, h, t_end), h)); },
        dt, t_max, t_cum);
    check_samples("DMVarDriftVarBound", s, p.p_up, p.t_mean);
    for (size_t i = 0; i < t_cum.size(); ++i)
        check_sample_cum_up("DMVarDriftVarBound", s, t_cum[i], p.cum_up[i]);

    // asymmetric bounds, time-varying variance
    auto sig2 = [](double t) { return 1.0 + 0.5 * std::sin(3 * t); };
    auto bup = [](double t) { return 0.6 + 0.6 * std::exp(-t); };
    auto blo = [](double t) { return -1.0 - 0.3 * t / (1 + t); };
    ExtArray blo_arr = sample_function(blo, dt, t_end);
    ExtArray bup_arr = sample_function(bup, dt, t_end);
    DMGeneralDeriv dmg(sample_function(mu, dt, t_end), sample_function(sig2, dt, t_end),
                       blo_arr, bup_arr, blo_arr.deriv(dt), bup_arr.deriv(dt), dt);
    s = sample_stats(dmg, n, 1234);
    p = pdf_stats_extrap([&](double h) {
        ExtArray blo_em = sample_function(
            [&](double t) { return blo(t) - em * std::sqrt(sig2(t)); }, h, t_end);
        ExtArray bup_em = sample_function(
            [&](double t) { return bup(t) + em * std::sqrt(sig2(t)); }, h, t_end);
        return std::unique_ptr<DMBase>(new DMGeneralDeriv(
            sample_function(mu, h, t_end), sample_function(sig2, h, t_end),
            blo_em, bup_em, blo_em.deriv(h), bup_em.deriv(h), h)); },
        dt, t_max, t_cum);
    check_samples("DMGeneralDeriv", s, p.p_up, p.t_mean);
    for (size_t i = 0; i < t_cum.size(); ++i)
        check_sample_cum_up("DMGeneralDeriv", s, t_cum[i], p.cum_up[i]);
}


/**
 * Tests Euler-Maruyama sampling for weighted and leaky integration, by
 * comparing sample statistics to those of the density. The density is computed
 * for bounds shifted to correct for the Euler-Maruyama overshoot, and
 * extrapolated to remove its discretisation error.
 **/
void test_rand_weighted_leaky()
{
    std::cout << "-- Testing sampling for weighted and leaky integration" << std::endl;
    const double dt = 0.001;
    const double t_max = 6.0;
    const int n = 50000;
    const double em = EM_BETA * std::sqrt(dt);

    // weighted input with constant weight a, noise standard deviation a,
    // bound collapsing until t = 2
    const double a = 0.8, k = 1.5;
    auto b = [](double t) { return 1.2 - 0.3 * std::min(t, 2.0); };
    DMWVarDriftVarBound dmw(ExtArray::const_array(a), sample_function(b, dt, 2.0), k, dt);
    SampleStats s = sample_stats(dmw, n, 1234);
    PDFStats p = pdf_stats_extrap([&](double h) {
        return std::unique_ptr<DMBase>(new DMWVarDriftVarBound(
            ExtArray::const_array(a),
            sample_function([&](double t) { return b(t) + em * a; }, h, 2.0), k, h)); },
        dt, t_max, {0.5});
    check_samples("DMWVarDriftVarBound", s, p.p_up, p.t_mean);
    check_sample_cum_up("DMWVarDriftVarBound", s, 0.5, p.cum_up[0]);

    // leaky integration, asymmetric bounds, non-unit variance
    const double drift = 1.0, sig2 = 1.3, invleak = 1.5, blo = -1.0, bup = 0.8;
    const double em_sig = em * std::sqrt(sig2);
    ExtArray c0 = ExtArray::const_array(0.0);
    DMGeneralLeakDeriv dml(ExtArray::const_array(drift), ExtArray::const_array(sig2),
                           ExtArray::const_array(blo), ExtArray::const_array(bup),
                           c0, c0, invleak, dt);
    s = sample_stats(dml, n, 1234);
    p = pdf_stats_extrap([&](double h) {
        return std::unique_ptr<DMBase>(new DMGeneralLeakDeriv(
            ExtArray::const_array(drift), ExtArray::const_array(sig2),
            ExtArray::const_array(blo - em_sig), ExtArray::const_array(bup + em_sig),
            c0, c0, invleak, h)); },
        dt, t_max, {0.5});
    check_samples("DMGeneralLeakDeriv", s, p.p_up, p.t_mean);
    check_sample_cum_up("DMGeneralLeakDeriv", s, 0.5, p.cum_up[0]);
}


int main()
{
    test_extarray();
    std::cout << std::endl;
    test_factory();
    std::cout << std::endl;
    test_pdfseq_diff();
    std::cout << std::endl;
    test_pdfseq_varying();
    std::cout << std::endl;
    test_pdfseq_zero_weights();
    std::cout << std::endl;
    test_pdfu_pdfl();
    std::cout << std::endl;
    test_mnorm();
    std::cout << std::endl;
    test_rand();
    std::cout << std::endl;
    test_rand_fast();
    std::cout << std::endl;
    test_rand_varying();
    std::cout << std::endl;
    test_rand_weighted_leaky();
    std::cout << std::endl;

    std::cout << n_checks - n_failed << " of " << n_checks << " checks passed" << std::endl;
    return n_failed > 0 ? 1 : 0;
}

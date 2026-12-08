#include <iostream>
#include <memory>
#include <cmath>
#include <algorithm>

#include "ddm_fpt_lib.h"

double max_pdfseq_diff(DMBase& dm1, DMBase& dm2, int n)
{
    ExtArray g11(n);
    ExtArray g12(n);
    ExtArray g21(n);
    ExtArray g22(n);
    dm1.pdfseq(n, g11, g12);
    dm2.pdfseq(n, g21, g22);
    double max_diff = 0.0;
    for (int i = 0; i < n; ++i) {
        max_diff = std::max(max_diff, std::fabs(g11[i] - g21[i]));
        max_diff = std::max(max_diff, std::fabs(g12[i] - g22[i]));
    }
    return max_diff;
}

void test_pdfseq_diff()
{
    const double drift = 0.9;
    const double bound = 1.1;
    const double dt = 0.005;
    const int n = static_cast<int>(std::ceil(2.0 / dt));

    DMConstDriftConstBound dmconstsym(drift, bound, dt);
    DMConstDriftConstABound dmconstasym(drift, -bound, bound, dt);
    DMConstDriftVarBound dmvarbound(drift, ExtArray::const_array(bound), dt);
    DMVarDriftVarBound dmvar(ExtArray::const_array(drift), ExtArray::const_array(bound), dt);
    DMGeneralDeriv dmgeneral(ExtArray::const_array(drift), ExtArray::const_array(1.0), 
                             ExtArray::const_array(-bound), ExtArray::const_array(bound),
                             ExtArray::const_array(0.0), ExtArray::const_array(0.0), dt);

    std::cout << "-- Testing consistency of pdf across classes:" << std::endl <<
        "Reported value is maximum absolute difference between pdf's" << std::endl;
    std::cout << "DMConstDriftConstBound vs. DMConstDriftConstABound: " << 
        max_pdfseq_diff(dmconstsym, dmconstasym, n) << std::endl; 
    std::cout << "DMConstDriftConstBound vs. DMConstDriftVarBound:    " << 
        max_pdfseq_diff(dmconstsym, dmvarbound, n) << std::endl; 
    std::cout << "DMConstDriftConstBound vs. DMVarDriftVarBound:      " << 
        max_pdfseq_diff(dmconstsym, dmvar, n) << std::endl;
    std::cout << "DMConstDriftConstBound vs. DMGeneralDeriv:          " << 
        max_pdfseq_diff(dmconstsym, dmgeneral, n) << std::endl;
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
    dm.mnorm(g1, g2);
    double gsum = 0.0;
    for (int i = 0; i < n; ++i)
        gsum += g1[i] + g2[i];
    std::cout << "-- Testing probability density normalisation" << std::endl;
    std::cout << "Total probability mass after normalisation: " << gsum * dt << std::endl;
}


void avg_t_bound_sym(DMBase& dm, int n, double& et, double& eb)
{
    std::mt19937 rngeng(1234);
    et = 0.0;  eb = 0.0;
    for (int i = 0; i < n; ++i) {
        DMSample s = dm.rand(rngeng);
        et += s.t();
        if (s.upper_bound()) eb += 1.0;
    }
    et /= n;
    eb /= n;
}


void avg_t_bound_asym(DMBase& dm, int n, double& et_up, double& et_lo, double& eb)
{
    std::mt19937 rngeng(1234);
    et_up = 0.0;  et_lo = 0.0;
    int up_count = 0;
    for (int i = 0; i < n; ++i) {
        DMSample s = dm.rand(rngeng);
        if (s.upper_bound()) {
            ++up_count;
            et_up += s.t();
        } else {
            et_lo += s.t();
        }
    }
    eb = static_cast<double>(up_count) / n;
    et_up /= up_count;
    et_lo /= n - up_count;
}


double coth(double x)
{
    const double exp2x = std::exp(2 * x);
    return (exp2x + 1) / (exp2x - 1);
}


void test_rand()
{
    const double drift = 0.9;
    const double bound = 1.1;
    const double blo = -1.5;
    const double bup = 1.1;
    const double dt = 0.001;
    const int n = 10000;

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

    double et, eb, et_up, et_lo;
    std::cout << "-- Testing sampling from diffusion models" << std::endl
        << "symmetric case" << std::endl;
    std::cout << "Expected                <T> = " << bound / drift * std::tanh(bound * drift) 
        << ",  <B> = " << 1 / (1 + std::exp(-2 * drift * bound)) << std::endl;
    avg_t_bound_sym(dmconstsym, n, et, eb);
    std::cout << "DMConstDriftConstBound  <T> = " << et << ",  <B> = " << eb << std::endl;
    avg_t_bound_sym(dmconstasym1, n, et, eb);
    std::cout << "DMConstDriftConstABound <T> = " << et << ",  <B> = " << eb << std::endl;
    avg_t_bound_sym(dmvarbound1, n, et, eb);
    std::cout << "DMConstDriftVarBound    <T> = " << et << ",  <B> = " << eb << std::endl;
    avg_t_bound_sym(dmvar1, n, et, eb);
    std::cout << "DMVarDriftVarBound      <T> = " << et << ",  <B> = " << eb << std::endl;
    avg_t_bound_sym(dmgeneral1, n, et, eb);
    std::cout << "DMGeneralDeriv          <T> = " << et << ",  <B> = " << eb << std::endl;

    std::cout << "asymmetric case" << std::endl;
    std::cout << "Expected                <T|up> = " << 
        (bup - blo) / drift * coth((bup - blo) * drift) + blo / drift * coth(- blo * drift) <<
        ",  <T|lo> = " <<
        (bup - blo) / drift * coth((bup - blo) * drift) - bup / drift * coth(bup * drift) << 
        ",  <B> = " <<
        (std::exp(-2 * drift * blo) - 1) / (std::exp(-2 * drift * blo) - std::exp(-2 * drift * bup)) << std::endl;

    avg_t_bound_asym(dmconstasym2, n, et_up, et_lo, eb);
    std::cout << "DMConstDriftConstABound <T|up> = " << et_up << ",  <T|lo> = " << 
        et_lo << ",  <B> = " << eb << std::endl;
    avg_t_bound_asym(dmgeneral2, n, et_up, et_lo, eb);
    std::cout << "DMGeneralDeriv          <T|up> = " << et_up << ",  <T|lo> = " << 
        et_lo << ",  <B> = " << eb << std::endl;
}


/**
 * Tests the fast sampler for drift * bound >= 1 (inverse-normal proposal).
 *
 * Compares the mean first-passage time to its analytical value, and the
 * probability of long first-passage times (handled by the long-time series)
 * to that computed from the first-passage time density. Returns true if both
 * are within 4 standard errors.
 **/
bool test_rand_fast_invnorm()
{
    const int n = 1000000;
    const double dt = 0.001;
    const double drifts[] = {1.0, 1.5, 2.0};
    const double bounds[] = {1.0, 1.0, 0.8};
    bool passed = true;

    std::cout << "-- Testing fast sampling for drift * bound >= 1" << std::endl;
    for (int c = 0; c < 3; ++c) {
        const double drift = drifts[c], bound = bounds[c];
        // long-time series used for normalised times t / bound^2 >= 2.5
        const double t_long = 2.5 * bound * bound;
        DMConstDriftConstBound dm(drift, bound, dt);

        // sample mean, its standard error, and fraction of long times
        std::mt19937 rngeng(1234);
        double t_sum = 0.0, t2_sum = 0.0, long_frac = 0.0;
        for (int i = 0; i < n; ++i) {
            const double t = dm.rand(rngeng).t();
            t_sum += t;
            t2_sum += t * t;
            if (t > t_long) long_frac += 1.0;
        }
        const double t_mean = t_sum / n;
        const double t_se = std::sqrt((t2_sum / n - t_mean * t_mean) / n);
        long_frac /= n;

        // expected values, long-time probability from density up to 20 * t_long
        const double t_mean_exp = bound / drift * std::tanh(bound * drift);
        const int n_pdf = static_cast<int>(std::ceil(20 * t_long / dt));
        ExtArray g1(n_pdf), g2(n_pdf);
        dm.pdfseq(n_pdf, g1, g2);
        double long_frac_exp = 0.0;
        for (int i = 0; i < n_pdf; ++i)
            if ((i + 1) * dt > t_long) long_frac_exp += (g1[i] + g2[i]) * dt;
        const double long_frac_se =
            std::sqrt(long_frac_exp * (1 - long_frac_exp) / n);

        const bool ok = std::fabs(t_mean - t_mean_exp) < 4 * t_se &&
                        std::fabs(long_frac - long_frac_exp) < 4 * long_frac_se;
        passed = passed && ok;
        std::cout << "drift = " << drift << ", bound = " << bound
            << ":  <T> = " << t_mean << " (expected " << t_mean_exp << ")"
            << ",  P(T > " << t_long << ") = " << long_frac
            << " (expected " << long_frac_exp << ")"
            << (ok ? "  PASSED" : "  FAILED") << std::endl;
    }
    return passed;
}


int main()
{
    test_pdfseq_diff();
    std::cout << std::endl;
    test_mnorm();
    std::cout << std::endl;
    test_rand();
    std::cout << std::endl;
    const bool passed = test_rand_fast_invnorm();
    return passed ? 0 : 1;
}
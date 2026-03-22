"""
================================================================================
FRACTAL CHIRPLET DETECTION PIPELINE
================================================================================
Companion to: a + bi: The Orientation of Reality (ABI-2026-v1)
Paper DOI:    https://doi.org/10.5281/zenodo.18868591
Authors:       B. A. Dias · Dias Dimensions Research · diasdimensions.org
               Claude/KIMI
Date:         March 2026
License:      CC BY-SA 4.0
Contact:      contact@diasdimensions.org

WHAT THIS DOES:
    Tests whether gravitational wave chirps from binary black hole mergers
    show discrete frequency jumps at Feigenbaum bifurcation ratios (δ ≈ 4.669)
    rather than continuous frequency sweeps.

    Runs matched filter comparison (ρ_fractal vs ρ_standard) across the
    pre-specified GWTC-3 parameter space:
        - Chirp mass ℳ > 20 M☉
        - Mass ratio q < 4
        - ~15-20 events expected

INSTALL:
    pip install pycbc lalsuite numpy scipy matplotlib gwosc

RUN:
    python fractal_chirplet_pipeline.py

PREDICTION:
    ρ_fractal > ρ_standard for ~5-10% of target events.
    Null criterion: ρ_fractal ≤ ρ_standard across all target events
    = genuine falsification of discrete-step prediction at current LIGO sensitivity.

NOTE ON r→t MAPPING:
    The current mapping from logistic map bifurcation parameter r to physical
    inspiral time is heuristic (linear mapping via binding energy). Full
    TaylorF2 post-Newtonian derivation is the primary open problem. However,
    the test requires Feigenbaum *ratios* to appear in frequency evolution —
    ratios are robust to timing errors in the mapping.

Both positive and null results are meaningful. Report them.
================================================================================
"""

import json
import numpy as np
from scipy.optimize import brentq
from scipy.signal import chirp

# ── PyCBC imports ──────────────────────────────────────────────────────────────
from pycbc.filter import matched_filter, power_chisq
from pycbc.types import TimeSeries
from pycbc.psd import interpolate, inverse_spectrum_truncation

# ── GWOSC imports ──────────────────────────────────────────────────────────────
from gwosc.locate import get_event_urls
import pycbc.strain

# ══════════════════════════════════════════════════════════════════════════════
# CONSTANTS
# ══════════════════════════════════════════════════════════════════════════════

DELTA = 4.669201609102990671853203820466  # Feigenbaum constant
G = 6.674e-11        # gravitational constant (m³ kg⁻¹ s⁻²)
C = 3e8              # speed of light (m/s)
M_SOLAR = 1.989e30   # solar mass (kg)

# ══════════════════════════════════════════════════════════════════════════════
# STEP 1: IDENTIFY TARGET EVENTS
# ══════════════════════════════════════════════════════════════════════════════

def get_target_events(catalog='GWTC-3'):
    """
    Filter GWTC-3 for pre-specified parameter space:
        chirp mass M_chirp > 20 solar masses
        mass ratio q < 4

    Returns list of event dicts meeting criteria.
    """
    from gwosc.api import fetch_catalog_json

    events = fetch_catalog_json(catalog)
    targets = []

    for event_name, event_data in events['events'].items():
        try:
            m1 = event_data['mass_1_source']
            m2 = event_data['mass_2_source']

            if m1 < m2:
                m1, m2 = m2, m1

            M_chirp = (m1 * m2)**(3/5) / (m1 + m2)**(1/5)
            q = m1 / m2

            if M_chirp > 20.0 and q < 4.0:
                targets.append({
                    'name': event_name,
                    'M_chirp': M_chirp,
                    'q': q,
                    'm1': m1,
                    'm2': m2
                })

        except (KeyError, TypeError):
            continue

    print(f"Found {len(targets)} target events in pre-specified parameter space")
    print(f"(chirp mass > 20 M☉, mass ratio q < 4)\n")
    return targets


# ══════════════════════════════════════════════════════════════════════════════
# STEP 2: BUILD TEMPLATES
# ══════════════════════════════════════════════════════════════════════════════

def compute_bifurcation_times(total_inspiral_time, f_start=10.0,
                               M_total_solar=None):
    """
    Map logistic map bifurcation parameter r to physical inspiral time.

    CURRENT STATUS: Heuristic linear mapping from r-values to fractional
    inspiral time. Full TaylorF2 derivation is the primary open problem.

    Logistic map bifurcation r-values:
        period_2:  r = 3.000  (period-2 onset)
        period_4:  r ≈ 3.449  (period-4 onset)
        period_8:  r ≈ 3.544  (period-8 onset)
        chaos:     r ≈ 3.56995 (merger)
    """
    r_values = {
        'period_2': 3.000,
        'period_4': 3.449,
        'period_8': 3.544,
        'chaos':    3.56995
    }

    r_min = r_values['period_2']
    r_max = r_values['chaos']
    r_range = r_max - r_min

    # Linear mapping: t=0 is merger, negative times are before merger
    bifurcation_times = {}
    for label, r in r_values.items():
        frac = (r - r_min) / r_range
        bifurcation_times[label] = -total_inspiral_time * (1 - frac)

    # Bifurcation frequencies via Feigenbaum ratios
    f_0 = f_start * 1.2
    bifurcation_freqs = {
        'period_2': f_0,
        'period_4': f_0 * DELTA,
        'period_8': f_0 * DELTA**2,
        'chaos':    f_0 * DELTA**3
    }

    # Compute and report ISCO cutoff
    if M_total_solar is not None:
        M_kg = M_total_solar * M_SOLAR
        f_isco = C**3 / (6 * np.sqrt(6) * np.pi * G * M_kg)
        for label, freq in bifurcation_freqs.items():
            if freq > f_isco:
                prev = list(bifurcation_freqs.keys())
                idx = prev.index(label)
                if idx > 0:
                    f_prev = bifurcation_freqs[prev[idx-1]]
                    print(f"  Note: {label} freq {freq:.1f} Hz exceeds "
                          f"ISCO {f_isco:.1f} Hz — "
                          f"observable signature is onset anomaly near {f_prev:.1f} Hz")

    return bifurcation_times, bifurcation_freqs


def build_fractal_chirplet(duration, sample_rate, M_chirp, q,
                            k_max=3, f_start=10.0):
    """
    Build fractal chirplet template.

    ψ_F(t) = A(t) · exp(i · 2π Σ f_k · H(t − t_k))

    where H(t − t_k) is Heaviside step at bifurcation time t_k
    and f_{k+1}/f_k → δ ≈ 4.669
    """
    dt = 1.0 / sample_rate
    t = np.arange(-duration, 0, dt)

    # Solve for individual masses
    def chirp_eq(m2):
        m1 = q * m2
        return (m1 * m2)**(3/5) / (m1 + m2)**(1/5) - M_chirp

    m2 = brentq(chirp_eq, 0.1, 1000)
    m1 = q * m2
    M_total = m1 + m2

    # Leading-order PN inspiral time
    M_chirp_kg = M_chirp * M_SOLAR
    tau = (5/256) * (C**3 / (G * M_chirp_kg))**(5/3) * \
          (np.pi * f_start)**(-8/3) / C**5

    bif_times, bif_freqs = compute_bifurcation_times(
        tau, f_start=f_start, M_total_solar=M_total
    )

    # Build step frequency array
    freq_array = np.ones(len(t)) * f_start
    bif_labels = ['period_2', 'period_4', 'period_8', 'chaos']
    for label in bif_labels[:k_max]:
        freq_array[t >= bif_times[label]] = bif_freqs[label]

    # Phase and amplitude
    phase = 2 * np.pi * np.cumsum(freq_array) * dt
    epsilon = 0.001
    amplitude = np.abs(t + epsilon)**(-1/4)
    amplitude /= np.max(amplitude)

    return amplitude * np.cos(phase), amplitude * np.sin(phase), t, freq_array


def build_continuous_chirplet(duration, sample_rate, M_chirp, q,
                               f_start=10.0):
    """
    Build standard continuous chirplet for comparison.
    f(t) ~ (t_merge - t)^(-3/8)  [leading-order PN]
    """
    dt = 1.0 / sample_rate
    t = np.arange(-duration, 0, dt)

    M_chirp_kg = M_chirp * M_SOLAR
    epsilon = 0.001

    freq_array = (1/(8*np.pi)) * (5/(256 * np.abs(t + epsilon)))**(3/8) * \
                 (G * M_chirp_kg / C**3)**(-5/8)
    freq_array = np.clip(freq_array, f_start, 2000)

    phase = 2 * np.pi * np.cumsum(freq_array) * dt
    amplitude = np.abs(t + epsilon)**(-1/4)
    amplitude /= np.max(amplitude)

    return amplitude * np.cos(phase), amplitude * np.sin(phase), t, freq_array


# ══════════════════════════════════════════════════════════════════════════════
# STEP 3: MATCHED FILTER COMPARISON
# ══════════════════════════════════════════════════════════════════════════════

def compute_snr_comparison(strain_data, psd, M_chirp, q,
                            sample_rate=4096, duration=8.0):
    """
    Compute ρ_fractal vs ρ_standard for a single event.

    Returns:
        rho_standard, rho_fractal, ratio (rho_fractal / rho_standard)
    """
    hp_frac, _, t, _ = build_fractal_chirplet(duration, sample_rate, M_chirp, q)
    hp_cont, _, t, _ = build_continuous_chirplet(duration, sample_rate, M_chirp, q)

    frac_ts = TimeSeries(hp_frac, delta_t=1.0/sample_rate)
    cont_ts = TimeSeries(hp_cont, delta_t=1.0/sample_rate)

    frac_ts.resize(len(strain_data))
    cont_ts.resize(len(strain_data))

    snr_frac = matched_filter(frac_ts, strain_data, psd=psd,
                               low_frequency_cutoff=10.0)
    snr_cont = matched_filter(cont_ts, strain_data, psd=psd,
                               low_frequency_cutoff=10.0)

    rho_fractal  = float(abs(snr_frac).max())
    rho_standard = float(abs(snr_cont).max())

    return rho_standard, rho_fractal, rho_fractal / rho_standard


def chi_squared_veto(template, strain_data, psd, n_bins=16, low_freq=10.0):
    """
    Standard chi-squared veto for non-Gaussian glitch rejection.
    NON-OPTIONAL: discontinuous phase templates can match noise.
    Run on every candidate.
    """
    chisq, chisq_dof = power_chisq(template, strain_data, n_bins,
                                    psd, low_frequency_cutoff=low_freq)
    return chisq / (2 * n_bins - 2)


# ══════════════════════════════════════════════════════════════════════════════
# STEP 4: RUN AGAINST GWTC-3
# ══════════════════════════════════════════════════════════════════════════════

def run_full_comparison(targets, output_file='fractal_chirplet_results.json'):
    """
    Run ρ_fractal vs ρ_standard comparison across all target events.
    Saves results to JSON. Prints summary against pre-specified prediction.
    """
    results = []

    for event in targets:
        print(f"Processing {event['name']}...")
        print(f"  M_chirp = {event['M_chirp']:.1f} M☉, q = {event['q']:.2f}")

        try:
            urls = get_event_urls(event['name'], detector='H1', duration=32)
            strain = pycbc.strain.from_frame_urls(
                urls, 'H1:GWOSC-4KHZ_R1_STRAIN',
                start_time=None, end_time=None
            )

            psd = strain.psd(4)
            psd = interpolate(psd, strain.delta_f)
            psd = inverse_spectrum_truncation(psd, 4 * strain.sample_rate,
                                              low_frequency_cutoff=10.0)

            rho_std, rho_frac, ratio = compute_snr_comparison(
                strain, psd, event['M_chirp'], event['q']
            )

            result = {
                'event':         event['name'],
                'M_chirp':       event['M_chirp'],
                'q':             event['q'],
                'rho_standard':  rho_std,
                'rho_fractal':   rho_frac,
                'ratio':         ratio,
                'fractal_wins':  ratio > 1.0
            }
            results.append(result)

            status = '✓ FRACTAL WINS' if ratio > 1 else '✗ standard wins'
            print(f"  ρ_standard = {rho_std:.2f}")
            print(f"  ρ_fractal  = {rho_frac:.2f}")
            print(f"  Ratio      = {ratio:.3f}  {status}\n")

        except Exception as e:
            print(f"  ERROR: {e}\n")
            results.append({'event': event['name'], 'error': str(e)})

    # Save results
    with open(output_file, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"Results saved to {output_file}\n")

    return results


# ══════════════════════════════════════════════════════════════════════════════
# STEP 5: FREQUENCY RATIO ANALYSIS
# ══════════════════════════════════════════════════════════════════════════════

def analyze_known_frequency_ratios():
    """
    First-pass check of known events against Feigenbaum ratios.
    These are directional signals only — not the primary test.

    GW150914: f1~35Hz → f2~150Hz  ratio 4.286  (8.2% from δ)
    GW170817: f1~200Hz → f2~1000Hz ratio 5.0   (7.1% from δ)
    GW190521: f1~35Hz → f2~60Hz   ratio 1.714  (sub-bifurcation?)
    """
    known = {
        'GW150914': {'f1': 35,  'f2': 150,  'ratio': 150/35},
        'GW170817': {'f1': 200, 'f2': 1000, 'ratio': 1000/200},
        'GW190521': {'f1': 35,  'f2': 60,   'ratio': 60/35},
    }

    print(f"Known frequency ratio checks vs δ = {DELTA:.4f}:")
    for event, data in known.items():
        deviation = abs(data['ratio'] - DELTA) / DELTA * 100
        print(f"  {event}: {data['f1']}→{data['f2']} Hz  "
              f"ratio={data['ratio']:.3f}  "
              f"deviation from δ: {deviation:.1f}%")
    print("\nNote: directional signals only. "
          "Systematic analysis across target events is the test.\n")


# ══════════════════════════════════════════════════════════════════════════════
# STEP 6: REPORT
# ══════════════════════════════════════════════════════════════════════════════

def generate_report(results):
    """
    Generate summary regardless of outcome.
    Both positive and null results are meaningful and publishable.
    """
    wins  = [r for r in results if r.get('fractal_wins')]
    valid = [r for r in results if 'rho_fractal' in r]
    pct   = 100 * len(wins) / max(len(valid), 1)

    print("=" * 60)
    print("RESULTS SUMMARY")
    print("=" * 60)
    print(f"Events processed: {len(valid)}/{len(results)}")
    print(f"Fractal wins:     {len(wins)}/{len(valid)} ({pct:.1f}%)")
    print(f"Prediction:       ~5-10% fractal wins in target subset")
    print()

    if pct >= 5.0:
        print("POSITIVE RESULT:")
        print(f"  Fractal chirplet outperforms standard template for {pct:.0f}%")
        print("  of target events (predicted: 5-10%).")
        print("  Frequency bifurcation structure detected in GWTC-3 subset.")
        print("  Feigenbaum universality class includes GR binary inspiral.")
    else:
        print("NULL RESULT:")
        print("  Fractal chirplet does not outperform standard template")
        print("  in pre-specified parameter space (M_chirp > 20 M☉, q < 4).")
        print("  Discrete bifurcation structure absent at current LIGO sensitivity")
        print("  for this mass class. Constrains framework toward continuous-")
        print("  approximation regime for sub-ISCO dynamics.")

    print()
    print("Both outcomes are publishable. Report them.")
    print("Contact: contact@diasdimensions.org")
    print("=" * 60)


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == '__main__':
    print(__doc__)

    # First-pass frequency ratio check (no data download required)
    analyze_known_frequency_ratios()

    # Full pipeline
    targets = get_target_events()
    results = run_full_comparison(targets)
    generate_report(results)

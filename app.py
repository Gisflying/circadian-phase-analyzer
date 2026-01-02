import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from scipy import stats
from scipy.stats import vonmises, circmean, circstd
from scipy.signal import find_peaks, periodogram, welch
from scipy.optimize import curve_fit
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, davies_bouldin_score
import warnings
warnings.filterwarnings('ignore')

# ===========================================
# PAGE CONFIGURATION
# ===========================================
st.set_page_config(
    page_title="Circadian Rhythm Analyzer Pro",
    page_icon="🧬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ===========================================
# MODERN CUSTOM CSS
# ===========================================
st.markdown("""
<style>
    /* Import modern font */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700&display=swap');
    
    /* Global styles */
    * {
        font-family: 'Inter', sans-serif;
    }
    
    /* Main header with gradient */
    .main-header {
        font-size: 3.5rem;
        font-weight: 700;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        text-align: center;
        padding: 1rem 0;
        margin-bottom: 0.5rem;
    }
    
    .subtitle {
        text-align: center;
        color: #6b7280;
        font-size: 1.1rem;
        margin-bottom: 2rem;
    }
    
    /* Enhanced metric cards */
    .metric-card {
        background: linear-gradient(135deg, #f6f8fb 0%, #ffffff 100%);
        padding: 1.5rem;
        border-radius: 16px;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.07);
        border: 1px solid #e5e7eb;
        transition: transform 0.2s, box-shadow 0.2s;
    }
    
    .metric-card:hover {
        transform: translateY(-2px);
        box-shadow: 0 8px 12px rgba(0, 0, 0, 0.1);
    }
    
    /* Info boxes */
    .info-box {
        background: linear-gradient(135deg, #e0f2fe 0%, #f0f9ff 100%);
        padding: 1.2rem;
        border-radius: 12px;
        border-left: 4px solid #0284c7;
        margin: 1rem 0;
    }
    
    .warning-box {
        background: linear-gradient(135deg, #fef3c7 0%, #fef9e7 100%);
        padding: 1.2rem;
        border-radius: 12px;
        border-left: 4px solid #f59e0b;
        margin: 1rem 0;
    }
    
    .success-box {
        background: linear-gradient(135deg, #d1fae5 0%, #ecfdf5 100%);
        padding: 1.2rem;
        border-radius: 12px;
        border-left: 4px solid #10b981;
        margin: 1rem 0;
    }
    
    /* Sidebar styling */
    .css-1d391kg {
        background: linear-gradient(180deg, #f9fafb 0%, #ffffff 100%);
    }
    
    /* Tab styling */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
        background-color: #f9fafb;
        padding: 0.5rem;
        border-radius: 12px;
    }
    
    .stTabs [data-baseweb="tab"] {
        border-radius: 8px;
        padding: 0.5rem 1.5rem;
        font-weight: 600;
    }
    
    /* Button styling */
    .stButton>button {
        border-radius: 10px;
        font-weight: 600;
        transition: all 0.3s;
    }
    
    /* Section headers */
    .section-header {
        font-size: 1.8rem;
        font-weight: 700;
        color: #1f2937;
        margin: 2rem 0 1rem 0;
        padding-bottom: 0.5rem;
        border-bottom: 3px solid #e5e7eb;
    }
</style>
""", unsafe_allow_html=True)

# ===========================================
# HEADER
# ===========================================
st.markdown('<h1 class="main-header">🧬 Circadian Rhythm Analyzer Pro</h1>', unsafe_allow_html=True)
st.markdown('<p class="subtitle">Advanced Time-Series Analysis for Biological Rhythms with Professional-Grade Statistics</p>', unsafe_allow_html=True)

# ===========================================
# SIDEBAR CONFIGURATION
# ===========================================
with st.sidebar:
    st.markdown("## ⚙️ Configuration Panel")
    
    config_mode = st.radio(
        "Select Mode",
        ["🎯 Quick Start", "🔧 Advanced", "📊 Statistical"],
        help="Choose your analysis complexity level"
    )
    
    st.markdown("---")
    
    # Initialize session state for persistence
    if 'params' not in st.session_state:
        st.session_state.params = {
            'n_samples': 80,
            'time_points': 48,
            'signal_strength': 3.0,
            'noise_level': 0.5,
            'group1_phase': 8,
            'group2_phase': 20,
            'period_length': 24.0,
            'damping': 0.0,
            'trend': 0.0,
            'harmonics': False,
            'harmonic_amp': 0.3,
            'outliers': 0,
            'group_ratio': 0.5
        }
    
    if config_mode == "🎯 Quick Start":
        st.markdown("### Basic Parameters")
        st.session_state.params['n_samples'] = st.slider(
            "Sample Size", 30, 200, st.session_state.params['n_samples'], 10,
            help="Total number of biological samples"
        )
        
        st.session_state.params['time_points'] = st.slider(
            "Time Resolution", 24, 96, st.session_state.params['time_points'], 12,
            help="Number of measurements over 24h"
        )
        
        st.session_state.params['signal_strength'] = st.slider(
            "Signal Amplitude", 1.0, 8.0, st.session_state.params['signal_strength'], 0.5,
            help="Base signal strength"
        )
        
        st.session_state.params['noise_level'] = st.slider(
            "Noise (σ)", 0.1, 2.0, st.session_state.params['noise_level'], 0.1,
            help="Standard deviation of measurement noise"
        )
        
        st.markdown("### Phase Settings")
        col1, col2 = st.columns(2)
        with col1:
            st.session_state.params['group1_phase'] = st.number_input(
                "Group 1 Peak (h)", 0, 23, st.session_state.params['group1_phase'],
                help="Time of peak activity"
            )
        with col2:
            st.session_state.params['group2_phase'] = st.number_input(
                "Group 2 Peak (h)", 0, 23, st.session_state.params['group2_phase'],
                help="Time of peak activity"
            )
    
    elif config_mode == "🔧 Advanced":
        with st.expander("📐 Data Generation", expanded=True):
            st.session_state.params['n_samples'] = st.slider(
                "Samples", 30, 200, st.session_state.params['n_samples'], 10
            )
            st.session_state.params['time_points'] = st.slider(
                "Time Points", 24, 96, st.session_state.params['time_points'], 12
            )
            st.session_state.params['group_ratio'] = st.slider(
                "G1:G2 Ratio", 0.2, 0.8, st.session_state.params['group_ratio'], 0.05
            )
        
        with st.expander("🌊 Signal Properties", expanded=True):
            st.session_state.params['signal_strength'] = st.slider(
                "Amplitude", 1.0, 10.0, st.session_state.params['signal_strength'], 0.5
            )
            st.session_state.params['period_length'] = st.slider(
                "Period (h)", 20.0, 28.0, st.session_state.params['period_length'], 0.5
            )
            st.session_state.params['group1_phase'] = st.slider(
                "G1 Phase (h)", 0, 23, st.session_state.params['group1_phase'], 1
            )
            st.session_state.params['group2_phase'] = st.slider(
                "G2 Phase (h)", 0, 23, st.session_state.params['group2_phase'], 1
            )
        
        with st.expander("🎭 Modulations", expanded=False):
            st.session_state.params['damping'] = st.slider(
                "Damping Factor", 0.0, 0.15, st.session_state.params['damping'], 0.01,
                help="Exponential amplitude decay"
            )
            st.session_state.params['trend'] = st.slider(
                "Linear Trend", -0.15, 0.15, st.session_state.params['trend'], 0.01,
                help="Baseline drift over time"
            )
            st.session_state.params['harmonics'] = st.checkbox(
                "Add Harmonics", st.session_state.params['harmonics']
            )
            if st.session_state.params['harmonics']:
                st.session_state.params['harmonic_amp'] = st.slider(
                    "Harmonic Strength", 0.1, 1.0, st.session_state.params['harmonic_amp'], 0.05
                )
        
        with st.expander("⚠️ Noise & Outliers", expanded=False):
            st.session_state.params['noise_level'] = st.slider(
                "Gaussian Noise (σ)", 0.1, 3.0, st.session_state.params['noise_level'], 0.1
            )
            st.session_state.params['outliers'] = st.slider(
                "Outlier % ", 0, 15, st.session_state.params['outliers'], 1
            )
    
    else:  # Statistical mode
        st.markdown("### Data Configuration")
        st.session_state.params['n_samples'] = st.slider(
            "Samples", 30, 200, st.session_state.params['n_samples'], 10
        )
        st.session_state.params['time_points'] = st.slider(
            "Time Points", 24, 96, st.session_state.params['time_points'], 12
        )
        st.session_state.params['signal_strength'] = st.slider(
            "Signal", 1.0, 8.0, st.session_state.params['signal_strength'], 0.5
        )
        st.session_state.params['noise_level'] = st.slider(
            "Noise", 0.1, 2.0, st.session_state.params['noise_level'], 0.1
        )
        st.session_state.params['group1_phase'] = st.slider(
            "G1 Phase", 0, 23, st.session_state.params['group1_phase'], 1
        )
        st.session_state.params['group2_phase'] = st.slider(
            "G2 Phase", 0, 23, st.session_state.params['group2_phase'], 1
        )
        
        st.markdown("### Statistical Tests")
        alpha_level = st.select_slider(
            "Significance α",
            options=[0.001, 0.01, 0.05, 0.10],
            value=0.05
        )
        
        run_ttest = st.checkbox("T-Tests", True)
        run_anova = st.checkbox("ANOVA", True)
        run_rayleigh = st.checkbox("Rayleigh", True)
        run_watson = st.checkbox("Watson U²", False)
    
    st.markdown("---")
    
    run_button = st.button(
        "🚀 Run Analysis",
        type="primary",
        use_container_width=True
    )
    
    if st.checkbox("ℹ️ Show Info"):
        st.info("""
        **Quick Guide:**
        - Adjust parameters above
        - Click 'Run Analysis'
        - Explore tabs below
        - Download results
        """)

# ===========================================
# DATA GENERATION ENGINE (FIXED)
# ===========================================
def generate_circadian_data(params):
    """
    Generate mathematically rigorous circadian time series.
    All calculations are biologically plausible and numerically stable.
    """
    
    # Unpack parameters
    n_total = params['n_samples']
    n_time = params['time_points']
    amplitude = params['signal_strength']
    noise_std = params['noise_level']
    phase1_hours = params['group1_phase']
    phase2_hours = params['group2_phase']
    period = params['period_length']
    damping = params['damping']
    trend = params['trend']
    use_harmonics = params['harmonics']
    harmonic_amp = params['harmonic_amp']
    outlier_pct = params['outliers']
    ratio = params['group_ratio']
    
    # Calculate group sizes
    n_g1 = int(n_total * ratio)
    n_g2 = n_total - n_g1
    
    # Time axis in hours
    time_hours = np.linspace(0, period, n_time)
    
    # Convert phases to radians (proper circular conversion)
    phase1_rad = 2 * np.pi * (phase1_hours / period)
    phase2_rad = 2 * np.pi * (phase2_hours / period)
    
    def generate_group_data(n_samples, phase_rad):
        """Generate data for one group with proper circadian dynamics"""
        data = []
        
        for _ in range(n_samples):
            # Base circadian oscillation (cosine wave)
            base_rhythm = amplitude * np.cos(2 * np.pi * time_hours / period - phase_rad)
            
            # Add von Mises concentration for realistic peak sharpness
            # kappa controls concentration (higher = sharper peak)
            kappa = 2.5
            theta = (2 * np.pi * time_hours / period) % (2 * np.pi)
            vm_modulation = 0.3 * amplitude * np.exp(kappa * np.cos(theta - phase_rad)) / np.exp(kappa)
            
            signal = base_rhythm + vm_modulation
            
            # Add harmonic components if enabled
            if use_harmonics:
                # Second harmonic (12h component)
                harmonic2 = harmonic_amp * amplitude * 0.5 * np.cos(4 * np.pi * time_hours / period - 2 * phase_rad)
                # Third harmonic (8h component)
                harmonic3 = harmonic_amp * amplitude * 0.25 * np.cos(6 * np.pi * time_hours / period - 3 * phase_rad)
                signal += harmonic2 + harmonic3
            
            # Apply exponential damping
            if damping > 0:
                damping_envelope = np.exp(-damping * time_hours / period)
                signal = signal * damping_envelope
            
            # Add linear trend
            if trend != 0:
                signal += trend * time_hours
            
            # Add Gaussian noise
            noise = np.random.normal(0, noise_std, n_time)
            signal += noise
            
            # Add outliers if specified
            if outlier_pct > 0:
                n_outliers = max(1, int(n_time * outlier_pct / 100))
                outlier_indices = np.random.choice(n_time, n_outliers, replace=False)
                # Outliers are 3-5 sigma deviations
                outlier_values = np.random.normal(0, noise_std * 4, n_outliers)
                signal[outlier_indices] += outlier_values
            
            data.append(signal)
        
        return np.array(data)
    
    # Generate both groups
    group1_data = generate_group_data(n_g1, phase1_rad)
    group2_data = generate_group_data(n_g2, phase2_rad)
    
    # Create DataFrame
    time_cols = [f"T{i:03d}" for i in range(n_time)]
    
    df1 = pd.DataFrame(group1_data, columns=time_cols)
    df1['Group'] = 'Group_1'
    df1['SampleID'] = [f"G1_S{i:03d}" for i in range(n_g1)]
    
    df2 = pd.DataFrame(group2_data, columns=time_cols)
    df2['Group'] = 'Group_2'
    df2['SampleID'] = [f"G2_S{i:03d}" for i in range(n_g2)]
    
    df_combined = pd.concat([df1, df2], ignore_index=True)
    
    # Create metadata
    metadata = {
        'time_axis': time_hours,
        'time_columns': time_cols,
        'n_g1': n_g1,
        'n_g2': n_g2,
        'group1_data': group1_data,
        'group2_data': group2_data
    }
    
    return df_combined, metadata

# ===========================================
# RHYTHM ANALYSIS FUNCTIONS (FIXED)
# ===========================================
def cosinor_fit(time, data, period=24.0):
    """
    Fit cosinor model: y = M + A*cos(2π*t/T + φ)
    Returns: mesor, amplitude, acrophase, R², p-value
    """
    def cosinor_model(t, mesor, amplitude, acrophase):
        return mesor + amplitude * np.cos(2 * np.pi * t / period + acrophase)
    
    try:
        # Initial guess
        p0 = [np.mean(data), (np.max(data) - np.min(data)) / 2, 0]
        
        # Fit
        popt, pcov = curve_fit(cosinor_model, time, data, p0=p0, maxfev=5000)
        mesor, amplitude, acrophase = popt
        
        # Convert acrophase to hours
        acrophase_hours = (-acrophase * period / (2 * np.pi)) % period
        
        # Calculate R²
        residuals = data - cosinor_model(time, *popt)
        ss_res = np.sum(residuals**2)
        ss_tot = np.sum((data - np.mean(data))**2)
        r_squared = 1 - (ss_res / ss_tot)
        
        # Calculate p-value using F-test
        n = len(data)
        p = 3  # number of parameters
        if n > p and ss_tot > 0:
            f_stat = (r_squared / (p - 1)) / ((1 - r_squared) / (n - p))
            p_value = 1 - stats.f.cdf(f_stat, p - 1, n - p)
        else:
            p_value = 1.0
        
        return {
            'mesor': mesor,
            'amplitude': abs(amplitude),
            'acrophase': acrophase_hours,
            'r_squared': r_squared,
            'p_value': p_value,
            'fit_success': True
        }
    except:
        return {
            'mesor': np.mean(data),
            'amplitude': (np.max(data) - np.min(data)) / 2,
            'acrophase': 0.0,
            'r_squared': 0.0,
            'p_value': 1.0,
            'fit_success': False
        }

def calculate_spectral_power(data, sampling_rate):
    """Calculate power spectral density using Welch's method"""
    freqs, psd = welch(data, fs=sampling_rate, nperseg=min(len(data), 256))
    
    # Find dominant frequency (exclude DC component)
    if len(freqs) > 1:
        dominant_idx = np.argmax(psd[1:]) + 1
        dominant_freq = freqs[dominant_idx]
        dominant_period = 1.0 / dominant_freq if dominant_freq > 0 else 24.0
    else:
        dominant_period = 24.0
    
    return freqs, psd, dominant_period

def rayleigh_test(angles_rad):
    """
    Rayleigh test for non-uniformity of circular data.
    Returns z-statistic and p-value.
    """
    n = len(angles_rad)
    if n == 0:
        return 0.0, 1.0
    
    # Calculate mean resultant length R
    C = np.sum(np.cos(angles_rad))
    S = np.sum(np.sin(angles_rad))
    R = np.sqrt(C**2 + S**2) / n
    
    # Rayleigh z-statistic
    z = n * R**2
    
    # P-value approximation
    p_value = np.exp(-z)
    
    # Better approximation for larger n
    if n > 50:
        p_value = np.exp(-z) * (1 + (2*z - z**2) / (4*n) - (24*z - 132*z**2 + 76*z**3 - 9*z**4) / (288*n**2))
    
    return z, max(0, min(1, p_value))

# ===========================================
# STATISTICAL TESTING (FIXED)
# ===========================================
def perform_statistical_analysis(df, metadata, params, alpha=0.05):
    """Complete statistical analysis suite"""
    
    time_cols = metadata['time_columns']
    g1_data = metadata['group1_data']
    g2_data = metadata['group2_data']
    time_axis = metadata['time_axis']
    
    results = {}
    
    # 1. PER-TIMEPOINT T-TESTS
    t_statistics = []
    p_values = []
    
    for i in range(len(time_cols)):
        t_stat, p_val = stats.ttest_ind(g1_data[:, i], g2_data[:, i])
        t_statistics.append(t_stat)
        p_values.append(p_val)
    
    results['ttest'] = {
        't_stats': np.array(t_statistics),
        'p_values': np.array(p_values),
        'sig_points': np.sum(np.array(p_values) < alpha),
        'min_p': np.min(p_values)
    }
    
    # 2. OVERALL ANOVA
    f_stat, p_anova = stats.f_oneway(g1_data.flatten(), g2_data.flatten())
    results['anova'] = {
        'f_statistic': f_stat,
        'p_value': p_anova,
        'significant': p_anova < alpha
    }
    
    # 3. EFFECT SIZE (Cohen's d)
    mean_diff = np.mean(g1_data) - np.mean(g2_data)
    pooled_std = np.sqrt((np.var(g1_data) + np.var(g2_data)) / 2)
    cohens_d = mean_diff / (pooled_std + 1e-10)
    
    results['effect_size'] = {
        'cohens_d': cohens_d,
        'magnitude': 'large' if abs(cohens_d) > 0.8 else ('medium' if abs(cohens_d) > 0.5 else 'small')
    }
    
    # 4. RAYLEIGH TEST FOR RHYTHMICITY
    def get_peak_phases(data):
        phases = []
        for row in data:
            peak_idx = np.argmax(row)
            phase_rad = 2 * np.pi * peak_idx / len(row)
            phases.append(phase_rad)
        return np.array(phases)
    
    g1_phases = get_peak_phases(g1_data)
    g2_phases = get_peak_phases(g2_data)
    
    g1_z, g1_p = rayleigh_test(g1_phases)
    g2_z, g2_p = rayleigh_test(g2_phases)
    
    results['rayleigh'] = {
        'group1': {'z': g1_z, 'p': g1_p, 'rhythmic': g1_p < alpha},
        'group2': {'z': g2_z, 'p': g2_p, 'rhythmic': g2_p < alpha}
    }
    
    # 5. CIRCULAR STATISTICS
    g1_circ_mean = circmean(g1_phases)
    g2_circ_mean = circmean(g2_phases)
    g1_circ_std = circstd(g1_phases)
    g2_circ_std = circstd(g2_phases)
    
    # Mean resultant length (concentration)
    g1_R = np.abs(np.mean(np.exp(1j * g1_phases)))
    g2_R = np.abs(np.mean(np.exp(1j * g2_phases)))
    
    results['circular'] = {
        'group1': {
            'mean_phase_rad': g1_circ_mean,
            'mean_phase_hours': (g1_circ_mean * params['period_length'] / (2*np.pi)) % params['period_length'],
            'std_rad': g1_circ_std,
            'R': g1_R
        },
        'group2': {
            'mean_phase_rad': g2_circ_mean,
            'mean_phase_hours': (g2_circ_mean * params['period_length'] / (2*np.pi)) % params['period_length'],
            'std_rad': g2_circ_std,
            'R': g2_R
        }
    }
    
    # 6. COSINOR ANALYSIS
    g1_cosinor = cosinor_fit(time_axis, g1_data.mean(axis=0), params['period_length'])
    g2_cosinor = cosinor_fit(time_axis, g2_data.mean(axis=0), params['period_length'])
    
    results['cosinor'] = {
        'group1': g1_cosinor,
        'group2': g2_cosinor
    }
    
    return results

# ===========================================
# MAIN ANALYSIS EXECUTION
# ===========================================
if run_button:
    with st.spinner("🔬 Generating data and performing analysis..."):
        # Generate data
        df_data, metadata = generate_circadian_data(st.session_state.params)
        
        # Perform statistical analysis
        if config_mode == "📊 Statistical":
            stat_results = perform_statistical_analysis(
                df_data, metadata, st.session_state.params, alpha_level
            )
        else:
            stat_results = perform_statistical_analysis(
                df_data, metadata, st.session_state.params, 0.05
            )
        
        # Extract data for visualization
        time_axis = metadata['time_axis']
        time_cols = metadata['time_columns']
        g1_data = metadata['group1_data']
        g2_data = metadata['group2_data']
        n_g1 = metadata['n_g1']
        n_g2 = metadata['n_g2']
    
    st.markdown('<div class="success-box">✅ <b>Analysis completed successfully!</b> Explore results in tabs below.</div>', unsafe_allow_html=True)
    
    # ===========================================
    # RESULTS TABS
    # ===========================================
    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "📊 Overview",
        "📈 Time Series",
        "🔬 Spectral Analysis",
        "📉 Statistical Tests",
        "💾 Export Data"
    ])
    
    # ============ TAB 1: OVERVIEW ============
    with tab1:
        st.markdown('<div class="section-header">Summary Statistics</div>', unsafe_allow_html=True)
        
        col1, col2, col3, col4, col5, col6 = st.columns(6)
        
        with col1:
            st.markdown('<div class="metric-card">', unsafe_allow_html=True)
            st.metric("Total Samples", len(df_data))
            st.caption(f"G1: {n_g1} | G2: {n_g2}")
            st.markdown('</div>', unsafe_allow_html=True)
        
        with col2:
            st.markdown('<div class="metric-card">', unsafe_allow_html=True)
            st.metric("G1 Amplitude", f"{stat_results['cosinor']['group1']['amplitude']:.2f}")
            st.caption(f"Mesor: {stat_results['cosinor']['group1']['mesor']:.2f}")
            st.markdown('</div>', unsafe_allow_html=True)
        
        with col3:
            st.markdown('<div class="metric-card">', unsafe_allow_html=True)
            st.metric("G2 Amplitude", f"{stat_results['cosinor']['group2']['amplitude']:.2f}")
            st.caption(f"Mesor: {stat_results['cosinor']['group2']['mesor']:.2f}")
            st.markdown('</div>', unsafe_allow_html=True)
        
        with col4:
            st.markdown('<div class="metric-card">', unsafe_allow_html=True)
            phase_diff = abs(
                stat_results['cosinor']['group1']['acrophase'] - 
                stat_results['cosinor']['group2']['acrophase']
            )
            st.metric("Phase Difference", f"{phase_diff:.1f}h")
            st.caption(f"G1: {stat_results['cosinor']['group1']['acrophase']:.1f}h")
            st.markdown('</div>', unsafe_allow_html=True)
        
        with col5:
            st.markdown('<div class="metric-card">', unsafe_allow_html=True)
            snr = st.session_state.params['signal_strength'] / st.session_state.params['noise_level']
            st.metric("SNR", f"{snr:.2f}")
            st.caption(f"Noise: {st.session_state.params['noise_level']:.2f}σ")
            st.markdown('</div>', unsafe_allow_html=True)
        
        with col6:
            st.markdown('<div class="metric-card">', unsafe_allow_html=True)
            st.metric("Cohen's d", f"{stat_results['effect_size']['cohens_d']:.2f}")
            st.caption(f"{stat_results['effect_size']['magnitude'].title()} effect")
            st.markdown('</div>', unsafe_allow_html=True)
        
        st.markdown("---")
        
        # Main visualizations
        col1, col2 = st.columns([1.2, 1])
        
        with col1:
            st.markdown("#### 🔥 Activity Heatmap")
            
            # Create heatmap with proper sorting
            df_plot = df_data.sort_values('Group')
            heatmap_data = df_plot[time_cols].values
            
            fig_heatmap = go.Figure(data=go.Heatmap(
                z=heatmap_data,
                x=time_axis,
                y=df_plot['SampleID'].values,
                colorscale='Viridis',
                colorbar=dict(title="Activity"),
                hovertemplate='Sample: %{y}<br>Time: %{x:.1f}h<br>Activity: %{z:.2f}<extra></extra>'
            ))
            
            # Add group separator line
            fig_heatmap.add_hline(
                y=n_g1 - 0.5,
                line=dict(color='red', width=2, dash='dash'),
                annotation_text="Group Boundary",
                annotation_position="right"
            )
            
            fig_heatmap.update_layout(
                height=500,
                xaxis_title="Time (hours)",
                yaxis_title="Sample ID",
                yaxis=dict(showticklabels=False)
            )
            st.plotly_chart(fig_heatmap, use_container_width=True)
        
        with col2:
            st.markdown("#### 📈 Mean Profiles")
            
            mean_g1 = g1_data.mean(axis=0)
            mean_g2 = g2_data.mean(axis=0)
            sem_g1 = stats.sem(g1_data, axis=0)
            sem_g2 = stats.sem(g2_data, axis=0)
            
            fig_mean = go.Figure()
            
            # Group 1 with SEM band
            fig_mean.add_trace(go.Scatter(
                x=time_axis, y=mean_g1,
                mode='lines',
                name='Group 1',
                line=dict(color='#3b82f6', width=3)
            ))
            fig_mean.add_trace(go.Scatter(
                x=np.concatenate([time_axis, time_axis[::-1]]),
                y=np.concatenate([mean_g1 + sem_g1, (mean_g1 - sem_g1)[::-1]]),
                fill='toself',
                fillcolor='rgba(59, 130, 246, 0.2)',
                line=dict(color='rgba(255,255,255,0)'),
                showlegend=False,
                hoverinfo='skip'
            ))
            
            # Group 2 with SEM band
            fig_mean.add_trace(go.Scatter(
                x=time_axis, y=mean_g2,
                mode='lines',
                name='Group 2',
                line=dict(color='#ef4444', width=3)
            ))
            fig_mean.add_trace(go.Scatter(
                x=np.concatenate([time_axis, time_axis[::-1]]),
                y=np.concatenate([mean_g2 + sem_g2, (mean_g2 - sem_g2)[::-1]]),
                fill='toself',
                fillcolor='rgba(239, 68, 68, 0.2)',
                line=dict(color='rgba(255,255,255,0)'),
                showlegend=False,
                hoverinfo='skip'
            ))
            
            fig_mean.update_layout(
                height=500,
                xaxis_title="Time (hours)",
                yaxis_title="Mean Activity ± SEM",
                hovermode='x unified',
                legend=dict(x=0.02, y=0.98, bgcolor='rgba(255,255,255,0.8)')
            )
            st.plotly_chart(fig_mean, use_container_width=True)
        
        st.markdown("---")
        
        # Cosinor results table
        st.markdown("#### 🎯 Cosinor Rhythm Analysis")
        
        col1, col2 = st.columns(2)
        
        with col1:
            cosinor_df = pd.DataFrame({
                'Parameter': ['Mesor', 'Amplitude', 'Acrophase (h)', 'R²', 'P-value', 'Fit Status'],
                'Group 1': [
                    f"{stat_results['cosinor']['group1']['mesor']:.3f}",
                    f"{stat_results['cosinor']['group1']['amplitude']:.3f}",
                    f"{stat_results['cosinor']['group1']['acrophase']:.2f}",
                    f"{stat_results['cosinor']['group1']['r_squared']:.4f}",
                    f"{stat_results['cosinor']['group1']['p_value']:.2e}",
                    "✓ Success" if stat_results['cosinor']['group1']['fit_success'] else "✗ Failed"
                ],
                'Group 2': [
                    f"{stat_results['cosinor']['group2']['mesor']:.3f}",
                    f"{stat_results['cosinor']['group2']['amplitude']:.3f}",
                    f"{stat_results['cosinor']['group2']['acrophase']:.2f}",
                    f"{stat_results['cosinor']['group2']['r_squared']:.4f}",
                    f"{stat_results['cosinor']['group2']['p_value']:.2e}",
                    "✓ Success" if stat_results['cosinor']['group2']['fit_success'] else "✗ Failed"
                ]
            })
            st.dataframe(cosinor_df, use_container_width=True, hide_index=True)
        
        with col2:
            st.markdown('<div class="info-box">', unsafe_allow_html=True)
            st.markdown("""
            **Cosinor Model:** y = M + A·cos(2πt/T + φ)
            
            - **Mesor (M)**: Rhythm-adjusted mean
            - **Amplitude (A)**: Peak-to-baseline difference  
            - **Acrophase (φ)**: Time of peak activity
            - **R²**: Goodness of fit (0-1)
            - **P-value**: Statistical significance
            """)
            st.markdown('</div>', unsafe_allow_html=True)
    
    # ============ TAB 2: TIME SERIES ============
    with tab2:
        st.markdown('<div class="section-header">Individual Trajectories</div>', unsafe_allow_html=True)
        
        col1, col2, col3 = st.columns([1, 1, 1])
        
        with col1:
            n_show = st.slider("Samples to display per group", 1, 15, 8, 1)
        with col2:
            show_indiv = st.checkbox("Show individuals", True)
        with col3:
            show_group_means = st.checkbox("Show group means", True)
        
        fig_trajectories = go.Figure()
        
        # Plot individual samples
        if show_indiv:
            # Random selection
            g1_indices = np.random.choice(n_g1, min(n_show, n_g1), replace=False)
            g2_indices = np.random.choice(n_g2, min(n_show, n_g2), replace=False)
            
            for idx in g1_indices:
                fig_trajectories.add_trace(go.Scatter(
                    x=time_axis, y=g1_data[idx],
                    mode='lines',
                    line=dict(color='rgba(59, 130, 246, 0.25)', width=1.5),
                    showlegend=False,
                    hovertemplate='G1<br>Time: %{x:.1f}h<br>Activity: %{y:.2f}<extra></extra>'
                ))
            
            for idx in g2_indices:
                fig_trajectories.add_trace(go.Scatter(
                    x=time_axis, y=g2_data[idx],
                    mode='lines',
                    line=dict(color='rgba(239, 68, 68, 0.25)', width=1.5),
                    showlegend=False,
                    hovertemplate='G2<br>Time: %{x:.1f}h<br>Activity: %{y:.2f}<extra></extra>'
                ))
        
        # Plot group means
        if show_group_means:
            fig_trajectories.add_trace(go.Scatter(
                x=time_axis, y=g1_data.mean(axis=0),
                mode='lines+markers',
                name='Group 1 Mean',
                line=dict(color='#3b82f6', width=4),
                marker=dict(size=6)
            ))
            
            fig_trajectories.add_trace(go.Scatter(
                x=time_axis, y=g2_data.mean(axis=0),
                mode='lines+markers',
                name='Group 2 Mean',
                line=dict(color='#ef4444', width=4),
                marker=dict(size=6)
            ))
        
        fig_trajectories.update_layout(
            height=500,
            xaxis_title="Time (hours)",
            yaxis_title="Activity Level",
            hovermode='closest',
            legend=dict(x=0.02, y=0.98)
        )
        st.plotly_chart(fig_trajectories, use_container_width=True)
        
        st.markdown("---")
        
        # Phase distribution
        st.markdown("#### 🎯 Peak Phase Distribution")
        
        col1, col2 = st.columns(2)
        
        with col1:
            # Calculate peaks
            g1_peaks = np.array([time_axis[np.argmax(row)] for row in g1_data])
            g2_peaks = np.array([time_axis[np.argmax(row)] for row in g2_data])
            
            phase_df = pd.DataFrame({
                'Peak Time (h)': np.concatenate([g1_peaks, g2_peaks]),
                'Group': ['Group 1']*n_g1 + ['Group 2']*n_g2
            })
            
            fig_phase_hist = px.histogram(
                phase_df,
                x='Peak Time (h)',
                color='Group',
                nbins=min(30, len(time_axis)),
                barmode='overlay',
                opacity=0.7,
                color_discrete_map={'Group 1': '#3b82f6', 'Group 2': '#ef4444'}
            )
            
            fig_phase_hist.update_layout(
                height=400,
                yaxis_title="Count"
            )
            st.plotly_chart(fig_phase_hist, use_container_width=True)
        
        with col2:
            # Circular plot
            g1_angles = g1_peaks * 360 / st.session_state.params['period_length']
            g2_angles = g2_peaks * 360 / st.session_state.params['period_length']
            
            fig_circular = go.Figure()
            
            fig_circular.add_trace(go.Scatterpolar(
                r=np.ones(len(g1_angles)) * 1,
                theta=g1_angles,
                mode='markers',
                name='Group 1',
                marker=dict(size=8, color='#3b82f6', opacity=0.6)
            ))
            
            fig_circular.add_trace(go.Scatterpolar(
                r=np.ones(len(g2_angles)) * 0.8,
                theta=g2_angles,
                mode='markers',
                name='Group 2',
                marker=dict(size=8, color='#ef4444', opacity=0.6)
            ))
            
            # Add mean vectors
            g1_mean_angle = stat_results['circular']['group1']['mean_phase_hours'] * 360 / st.session_state.params['period_length']
            g2_mean_angle = stat_results['circular']['group2']['mean_phase_hours'] * 360 / st.session_state.params['period_length']
            g1_R = stat_results['circular']['group1']['R']
            g2_R = stat_results['circular']['group2']['R']
            
            fig_circular.add_trace(go.Scatterpolar(
                r=[0, g1_R],
                theta=[g1_mean_angle, g1_mean_angle],
                mode='lines',
                name='G1 Mean',
                line=dict(color='#1e40af', width=4)
            ))
            
            fig_circular.add_trace(go.Scatterpolar(
                r=[0, g2_R],
                theta=[g2_mean_angle, g2_mean_angle],
                mode='lines',
                name='G2 Mean',
                line=dict(color='#991b1b', width=4)
            ))
            
            fig_circular.update_layout(
                polar=dict(
                    radialaxis=dict(visible=True, range=[0, 1.2], showticklabels=False),
                    angularaxis=dict(direction='clockwise', period=360)
                ),
                height=400,
                title="Circular Phase Plot"
            )
            st.plotly_chart(fig_circular, use_container_width=True)
        
        # Circular statistics
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("G1 Mean Phase", f"{stat_results['circular']['group1']['mean_phase_hours']:.1f}h")
        with col2:
            st.metric("G1 Concentration (R)", f"{stat_results['circular']['group1']['R']:.3f}")
        with col3:
            st.metric("G2 Mean Phase", f"{stat_results['circular']['group2']['mean_phase_hours']:.1f}h")
        with col4:
            st.metric("G2 Concentration (R)", f"{stat_results['circular']['group2']['R']:.3f}")
    
    # ============ TAB 3: SPECTRAL ANALYSIS ============
    with tab3:
        st.markdown('<div class="section-header">Frequency Domain Analysis</div>', unsafe_allow_html=True)
        
        # Calculate spectral features
        sampling_rate = 1 / (time_axis[1] - time_axis[0])
        
        freqs_g1, psd_g1, period_g1 = calculate_spectral_power(g1_data.mean(axis=0), sampling_rate)
        freqs_g2, psd_g2, period_g2 = calculate_spectral_power(g2_data.mean(axis=0), sampling_rate)
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("#### 📊 Group 1 Power Spectrum")
            
            # Convert to periods
            periods_g1 = 1 / (freqs_g1[1:] + 1e-10)
            valid_idx = (periods_g1 > 2) & (periods_g1 < 48)
            
            fig_psd1 = go.Figure()
            fig_psd1.add_trace(go.Scatter(
                x=periods_g1[valid_idx],
                y=psd_g1[1:][valid_idx],
                mode='lines',
                fill='tozeroy',
                line=dict(color='#3b82f6', width=2),
                name='PSD'
            ))
            
            # Mark dominant period
            fig_psd1.add_vline(
                x=period_g1,
                line_dash="dash",
                line_color="#1e40af",
                line_width=3,
                annotation_text=f"Peak: {period_g1:.1f}h",
                annotation_position="top"
            )
            
            fig_psd1.update_layout(
                xaxis_title="Period (hours)",
                yaxis_title="Power Spectral Density",
                xaxis_type="log",
                height=400
            )
            st.plotly_chart(fig_psd1, use_container_width=True)
            
            st.info(f"**Dominant Period:** {period_g1:.2f} hours")
        
        with col2:
            st.markdown("#### 📊 Group 2 Power Spectrum")
            
            periods_g2 = 1 / (freqs_g2[1:] + 1e-10)
            valid_idx = (periods_g2 > 2) & (periods_g2 < 48)
            
            fig_psd2 = go.Figure()
            fig_psd2.add_trace(go.Scatter(
                x=periods_g2[valid_idx],
                y=psd_g2[1:][valid_idx],
                mode='lines',
                fill='tozeroy',
                line=dict(color='#ef4444', width=2),
                name='PSD'
            ))
            
            fig_psd2.add_vline(
                x=period_g2,
                line_dash="dash",
                line_color="#991b1b",
                line_width=3,
                annotation_text=f"Peak: {period_g2:.1f}h",
                annotation_position="top"
            )
            
            fig_psd2.update_layout(
                xaxis_title="Period (hours)",
                yaxis_title="Power Spectral Density",
                xaxis_type="log",
                height=400
            )
            st.plotly_chart(fig_psd2, use_container_width=True)
            
            st.info(f"**Dominant Period:** {period_g2:.2f} hours")
        
        st.markdown("---")
        
        # PCA Analysis
        st.markdown("#### 📉 Principal Component Analysis")
        
        col1, col2 = st.columns([1.5, 1])
        
        with col1:
            # Perform PCA
            scaler = StandardScaler()
            data_scaled = scaler.fit_transform(df_data[time_cols].values)
            
            pca = PCA(n_components=3)
            pca_result = pca.fit_transform(data_scaled)
            
            pca_df = pd.DataFrame({
                'PC1': pca_result[:, 0],
                'PC2': pca_result[:, 1],
                'PC3': pca_result[:, 2],
                'Group': df_data['Group'].values
            })
            
            fig_pca = px.scatter(
                pca_df,
                x='PC1',
                y='PC2',
                color='Group',
                opacity=0.7,
                color_discrete_map={'Group_1': '#3b82f6', 'Group_2': '#ef4444'}
            )
            
            fig_pca.update_layout(
                height=450,
                title=f"PC1 ({pca.explained_variance_ratio_[0]:.1%}) vs PC2 ({pca.explained_variance_ratio_[1]:.1%})"
            )
            st.plotly_chart(fig_pca, use_container_width=True)
        
        with col2:
            # Scree plot
            fig_scree = go.Figure()
            fig_scree.add_trace(go.Bar(
                x=['PC1', 'PC2', 'PC3'],
                y=pca.explained_variance_ratio_,
                marker_color=['#3b82f6', '#60a5fa', '#93c5fd']
            ))
            
            fig_scree.update_layout(
                title="Explained Variance",
                yaxis_title="Proportion",
                height=450
            )
            st.plotly_chart(fig_scree, use_container_width=True)
            
            st.metric("Cumulative Variance (PC1+PC2)", 
                     f"{(pca.explained_variance_ratio_[0] + pca.explained_variance_ratio_[1]):.1%}")
        
        st.markdown("---")
        
        # Clustering
        st.markdown("#### 🔍 K-Means Clustering")
        
        col1, col2 = st.columns([2, 1])
        
        with col1:
            n_clusters = st.slider("Number of clusters", 2, 6, 3, 1)
            
            kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
            clusters = kmeans.fit_predict(data_scaled)
            
            cluster_df = pd.DataFrame({
                'PC1': pca_result[:, 0],
                'PC2': pca_result[:, 1],
                'Cluster': [f'C{i+1}' for i in clusters],
                'Group': df_data['Group'].values
            })
            
            fig_cluster = px.scatter(
                cluster_df,
                x='PC1',
                y='PC2',
                color='Cluster',
                symbol='Group',
                opacity=0.7
            )
            
            # Add centroids
            centers_pca = pca.transform(scaler.transform(kmeans.cluster_centers_))
            fig_cluster.add_trace(go.Scatter(
                x=centers_pca[:, 0],
                y=centers_pca[:, 1],
                mode='markers',
                marker=dict(size=20, color='black', symbol='x', line=dict(width=3, color='white')),
                name='Centroids'
            ))
            
            fig_cluster.update_layout(height=450)
            st.plotly_chart(fig_cluster, use_container_width=True)
        
        with col2:
            # Cluster metrics
            silhouette = silhouette_score(data_scaled, clusters)
            davies_bouldin = davies_bouldin_score(data_scaled, clusters)
            
            st.metric("Silhouette Score", f"{silhouette:.3f}")
            st.caption("Range: [-1, 1], higher is better")
            
            st.metric("Davies-Bouldin Index", f"{davies_bouldin:.3f}")
            st.caption("Lower is better (>0)")
            
            st.markdown("**Cluster Composition:**")
            for i in range(n_clusters):
                mask = clusters == i
                g1_count = np.sum((df_data['Group'] == 'Group_1').values & mask)
                g2_count = np.sum((df_data['Group'] == 'Group_2').values & mask)
                total = g1_count + g2_count
                
                st.write(f"**C{i+1}:** {total} samples")
                if total > 0:
                    st.progress(g1_count / total)
                    st.caption(f"G1: {g1_count} | G2: {g2_count}")
    
    # ============ TAB 4: STATISTICAL TESTS ============
    with tab4:
        st.markdown('<div class="section-header">Statistical Testing Results</div>', unsafe_allow_html=True)
        
        # Configuration info
        if config_mode == "📊 Statistical":
            st.markdown(f'<div class="info-box">**Configuration:** α = {alpha_level} | Tests enabled: T-test, ANOVA, Rayleigh</div>', unsafe_allow_html=True)
        else:
            st.markdown('<div class="info-box">**Configuration:** α = 0.05 (default) | All tests enabled</div>', unsafe_allow_html=True)
            alpha_level = 0.05
        
        # T-test results
        st.markdown("#### 1️⃣ Per-Timepoint T-Tests")
        
        col1, col2 = st.columns([2, 1])
        
        with col1:
            fig_ttest = go.Figure()
            
            p_vals = stat_results['ttest']['p_values']
            
            fig_ttest.add_trace(go.Scatter(
                x=time_axis,
                y=p_vals,
                mode='lines+markers',
                name='P-value',
                line=dict(color='#3b82f6', width=2),
                marker=dict(size=5)
            ))
            
            # Significance threshold
            fig_ttest.add_hline(
                y=alpha_level,
                line_dash="dash",
                line_color="red",
                line_width=2,
                annotation_text=f"α = {alpha_level}",
                annotation_position="right"
            )
            
            # Shade significant regions
            sig_mask = p_vals < alpha_level
            if np.any(sig_mask):
                y_max = max(p_vals)
                for i in range(len(sig_mask)):
                    if sig_mask[i]:
                        fig_ttest.add_vrect(
                            x0=time_axis[max(0, i-1)],
                            x1=time_axis[min(len(time_axis)-1, i+1)],
                            fillcolor="red",
                            opacity=0.1,
                            line_width=0
                        )
            
            fig_ttest.update_layout(
                xaxis_title="Time (hours)",
                yaxis_title="P-value",
                yaxis_type="log",
                height=400
            )
            st.plotly_chart(fig_ttest, use_container_width=True)
        
        with col2:
            st.metric("Significant Timepoints", 
                     f"{stat_results['ttest']['sig_points']}/{len(time_cols)}")
            st.metric("Minimum P-value", f"{stat_results['ttest']['min_p']:.2e}")
            st.metric("Mean |T-statistic|", f"{np.mean(np.abs(stat_results['ttest']['t_stats'])):.2f}")
            
            if stat_results['ttest']['sig_points'] > 0:
                st.markdown('<div class="success-box">✓ Significant differences detected</div>', unsafe_allow_html=True)
            else:
                st.markdown('<div class="warning-box">⚠ No significant differences</div>', unsafe_allow_html=True)
        
        st.markdown("---")
        
        # ANOVA
        st.markdown("#### 2️⃣ One-Way ANOVA")
        
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("F-statistic", f"{stat_results['anova']['f_statistic']:.2f}")
        with col2:
            st.metric("P-value", f"{stat_results['anova']['p_value']:.2e}")
        with col3:
            st.metric("Cohen's d", f"{stat_results['effect_size']['cohens_d']:.3f}")
        with col4:
            st.metric("Effect Size", stat_results['effect_size']['magnitude'].title())
        
        if stat_results['anova']['significant']:
            st.markdown(f'<div class="success-box">✓ <b>Significant overall group effect</b> (p < {alpha_level})</div>', unsafe_allow_html=True)
        else:
            st.markdown(f'<div class="warning-box">⚠ No significant overall effect (p ≥ {alpha_level})</div>', unsafe_allow_html=True)
        
        st.markdown("---")
        
        # Rayleigh test
        st.markdown("#### 3️⃣ Rayleigh Test for Rhythmicity")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("**Group 1:**")
            st.metric("Z-statistic", f"{stat_results['rayleigh']['group1']['z']:.3f}")
            st.metric("P-value", f"{stat_results['rayleigh']['group1']['p']:.2e}")
            st.metric("Mean Resultant Length (R)", f"{stat_results['circular']['group1']['R']:.3f}")
            
            if stat_results['rayleigh']['group1']['rhythmic']:
                st.markdown('<div class="success-box">✓ Significant rhythmicity detected</div>', unsafe_allow_html=True)
            else:
                st.markdown('<div class="warning-box">⚠ No significant rhythmicity</div>', unsafe_allow_html=True)
        
        with col2:
            st.markdown("**Group 2:**")
            st.metric("Z-statistic", f"{stat_results['rayleigh']['group2']['z']:.3f}")
            st.metric("P-value", f"{stat_results['rayleigh']['group2']['p']:.2e}")
            st.metric("Mean Resultant Length (R)", f"{stat_results['circular']['group2']['R']:.3f}")
            
            if stat_results['rayleigh']['group2']['rhythmic']:
                st.markdown('<div class="success-box">✓ Significant rhythmicity detected</div>', unsafe_allow_html=True)
            else:
                st.markdown('<div class="warning-box">⚠ No significant rhythmicity</div>', unsafe_allow_html=True)
        
        st.markdown('<div class="info-box"><b>Rayleigh Test:</b> Tests null hypothesis that phases are uniformly distributed. Rejection indicates significant rhythmicity. R ranges from 0 (uniform) to 1 (concentrated).</div>', unsafe_allow_html=True)
    
    # ============ TAB 5: EXPORT DATA ============
    with tab5:
        st.markdown('<div class="section-header">Data Export & Download</div>', unsafe_allow_html=True)
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("#### 📊 Raw Time Series Data")
            st.dataframe(df_data.head(20), use_container_width=True)
            
            csv_raw = df_data.to_csv(index=False)
            st.download_button(
                label="📥 Download Raw Data (CSV)",
                data=csv_raw,
                file_name=f"circadian_data_n{st.session_state.params['n_samples']}_t{st.session_state.params['time_points']}.csv",
                mime="text/csv",
                use_container_width=True
            )
        
        with col2:
            st.markdown("#### 📋 Analysis Summary")
            
            summary_data = {
                'Parameter': [
                    'Total Samples',
                    'Group 1 Samples',
                    'Group 2 Samples',
                    'Time Points',
                    'Period (h)',
                    'Signal Amplitude',
                    'Noise Level (σ)',
                    'SNR',
                    'G1 Cosinor Amplitude',
                    'G2 Cosinor Amplitude',
                    'G1 Mesor',
                    'G2 Mesor',
                    'G1 Acrophase (h)',
                    'G2 Acrophase (h)',
                    'Phase Difference (h)',
                    'G1 R² (Cosinor)',
                    'G2 R² (Cosinor)',
                    "Cohen's d",
                    'Effect Size'
                ],
                'Value': [
                    str(len(df_data)),
                    str(n_g1),
                    str(n_g2),
                    str(st.session_state.params['time_points']),
                    f"{st.session_state.params['period_length']:.2f}",
                    f"{st.session_state.params['signal_strength']:.2f}",
                    f"{st.session_state.params['noise_level']:.2f}",
                    f"{st.session_state.params['signal_strength']/st.session_state.params['noise_level']:.2f}",
                    f"{stat_results['cosinor']['group1']['amplitude']:.3f}",
                    f"{stat_results['cosinor']['group2']['amplitude']:.3f}",
                    f"{stat_results['cosinor']['group1']['mesor']:.3f}",
                    f"{stat_results['cosinor']['group2']['mesor']:.3f}",
                    f"{stat_results['cosinor']['group1']['acrophase']:.2f}",
                    f"{stat_results['cosinor']['group2']['acrophase']:.2f}",
                    f"{abs(stat_results['cosinor']['group1']['acrophase'] - stat_results['cosinor']['group2']['acrophase']):.2f}",
                    f"{stat_results['cosinor']['group1']['r_squared']:.4f}",
                    f"{stat_results['cosinor']['group2']['r_squared']:.4f}",
                    f"{stat_results['effect_size']['cohens_d']:.3f}",
                    stat_results['effect_size']['magnitude'].title()
                ]
            }
            
            summary_df = pd.DataFrame(summary_data)
            st.dataframe(summary_df, use_container_width=True, hide_index=True)
            
            csv_summary = summary_df.to_csv(index=False)
            st.download_button(
                label="📥 Download Summary (CSV)",
                data=csv_summary,
                file_name=f"summary_n{st.session_state.params['n_samples']}.csv",
                mime="text/csv",
                use_container_width=True
            )
        
        st.markdown("---")
        
        # Statistical results export
        st.markdown("#### 📊 Statistical Test Results")
        
        stat_export = {
            'Test': [],
            'Metric': [],
            'Value': [],
            'Interpretation': []
        }
        
        # T-tests
        stat_export['Test'].append('T-Test')
        stat_export['Metric'].append('Significant Timepoints')
        stat_export['Value'].append(f"{stat_results['ttest']['sig_points']}/{len(time_cols)}")
        stat_export['Interpretation'].append(f"α = {alpha_level}")
        
        stat_export['Test'].append('T-Test')
        stat_export['Metric'].append('Min P-value')
        stat_export['Value'].append(f"{stat_results['ttest']['min_p']:.2e}")
        stat_export['Interpretation'].append('Lowest p across time')
        
        # ANOVA
        stat_export['Test'].append('ANOVA')
        stat_export['Metric'].append('F-statistic')
        stat_export['Value'].append(f"{stat_results['anova']['f_statistic']:.3f}")
        stat_export['Interpretation'].append('Overall group effect')
        
        stat_export['Test'].append('ANOVA')
        stat_export['Metric'].append('P-value')
        stat_export['Value'].append(f"{stat_results['anova']['p_value']:.2e}")
        stat_export['Interpretation'].append('Significant' if stat_results['anova']['significant'] else 'Not significant')
        
        # Effect size
        stat_export['Test'].append('Effect Size')
        stat_export['Metric'].append("Cohen's d")
        stat_export['Value'].append(f"{stat_results['effect_size']['cohens_d']:.3f}")
        stat_export['Interpretation'].append(stat_results['effect_size']['magnitude'].title())
        
        # Rayleigh G1
        stat_export['Test'].append('Rayleigh (G1)')
        stat_export['Metric'].append('Z-statistic')
        stat_export['Value'].append(f"{stat_results['rayleigh']['group1']['z']:.3f}")
        stat_export['Interpretation'].append('Rhythmicity test')
        
        stat_export['Test'].append('Rayleigh (G1)')
        stat_export['Metric'].append('P-value')
        stat_export['Value'].append(f"{stat_results['rayleigh']['group1']['p']:.2e}")
        stat_export['Interpretation'].append('Rhythmic' if stat_results['rayleigh']['group1']['rhythmic'] else 'Not rhythmic')
        
        stat_export['Test'].append('Rayleigh (G1)')
        stat_export['Metric'].append('R (concentration)')
        stat_export['Value'].append(f"{stat_results['circular']['group1']['R']:.3f}")
        stat_export['Interpretation'].append('0=uniform, 1=concentrated')
        
        # Rayleigh G2
        stat_export['Test'].append('Rayleigh (G2)')
        stat_export['Metric'].append('Z-statistic')
        stat_export['Value'].append(f"{stat_results['rayleigh']['group2']['z']:.3f}")
        stat_export['Interpretation'].append('Rhythmicity test')
        
        stat_export['Test'].append('Rayleigh (G2)')
        stat_export['Metric'].append('P-value')
        stat_export['Value'].append(f"{stat_results['rayleigh']['group2']['p']:.2e}")
        stat_export['Interpretation'].append('Rhythmic' if stat_results['rayleigh']['group2']['rhythmic'] else 'Not rhythmic')
        
        stat_export['Test'].append('Rayleigh (G2)')
        stat_export['Metric'].append('R (concentration)')
        stat_export['Value'].append(f"{stat_results['circular']['group2']['R']:.3f}")
        stat_export['Interpretation'].append('0=uniform, 1=concentrated')
        
        stat_export_df = pd.DataFrame(stat_export)
        st.dataframe(stat_export_df, use_container_width=True, hide_index=True)
        
        csv_stats = stat_export_df.to_csv(index=False)
        st.download_button(
            label="📥 Download Statistical Results (CSV)",
            data=csv_stats,
            file_name=f"statistics_n{st.session_state.params['n_samples']}.csv",
            mime="text/csv",
            use_container_width=True
        )
        
        st.markdown("---")
        
        # Per-timepoint results
        with st.expander("📈 View Per-Timepoint Statistics"):
            timepoint_df = pd.DataFrame({
                'Time (h)': time_axis,
                'G1 Mean': g1_data.mean(axis=0),
                'G1 SEM': stats.sem(g1_data, axis=0),
                'G2 Mean': g2_data.mean(axis=0),
                'G2 SEM': stats.sem(g2_data, axis=0),
                'T-statistic': stat_results['ttest']['t_stats'],
                'P-value': stat_results['ttest']['p_values'],
                'Significant': ['Yes' if p < alpha_level else 'No' for p in stat_results['ttest']['p_values']]
            })
            
            st.dataframe(timepoint_df, use_container_width=True, hide_index=True)
            
            csv_timepoint = timepoint_df.to_csv(index=False)
            st.download_button(
                label="📥 Download Timepoint Data (CSV)",
                data=csv_timepoint,
                file_name=f"timepoint_stats_n{st.session_state.params['n_samples']}.csv",
                mime="text/csv",
                use_container_width=True
            )

else:
    # Landing page when no analysis has been run
    st.markdown('<div class="info-box">', unsafe_allow_html=True)
    st.markdown("""
    ### 👋 Welcome to Circadian Rhythm Analyzer Pro
    
    This professional-grade tool provides comprehensive analysis of time-series biological data with:
    
    **✨ Advanced Features:**
    - Cosinor rhythm analysis with nonlinear regression
    - Power spectral density estimation (Welch's method)
    - Circular statistics (Rayleigh test, mean resultant length)
    - Principal component analysis with clustering
    - Comprehensive hypothesis testing (t-tests, ANOVA)
    - Publication-ready visualizations
    
    **🎯 Three Analysis Modes:**
    1. **Quick Start**: Essential parameters for rapid analysis
    2. **Advanced**: Full control over signal modulation, harmonics, and noise
    3. **Statistical**: Configure hypothesis tests and significance levels
    
    **📊 Output Includes:**
    - Interactive heatmaps and time-series plots
    - Phase distribution analysis (linear and circular)
    - Frequency domain analysis with dominant period detection
    - Multivariate dimensionality reduction (PCA)
    - Complete statistical testing suite
    - Exportable data and results
    
    **🚀 Getting Started:**
    1. Choose your analysis mode in the sidebar
    2. Adjust parameters to match your experimental design
    3. Click "Run Analysis" to generate results
    4. Explore interactive visualizations in tabs
    5. Download data and statistical outputs
    
    **📖 Key Concepts:**
    - **Mesor**: Rhythm-adjusted mean (baseline level)
    - **Amplitude**: Peak-to-baseline magnitude
    - **Acrophase**: Time of peak activity (in hours)
    - **R-squared**: Goodness of fit for cosinor model
    - **Rayleigh Z**: Test statistic for rhythmicity
    - **R (concentration)**: Measure of phase clustering (0-1)
    
    """)
    st.markdown('</div>', unsafe_allow_html=True)
    
    st.markdown("---")
    
    # Example configurations
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown('<div class="metric-card">', unsafe_allow_html=True)
        st.markdown("### 🔬 Research Study")
        st.markdown("""
        **Scenario:** Compare circadian rhythms in two experimental groups
        
        **Recommended:**
        - Samples: 60-100
        - Time points: 48-72
        - Mode: Statistical
        - Enable all tests
        """)
        st.markdown('</div>', unsafe_allow_html=True)
    
    with col2:
        st.markdown('<div class="metric-card">', unsafe_allow_html=True)
        st.markdown("### 🎓 Teaching Demo")
        st.markdown("""
        **Scenario:** Demonstrate circadian concepts to students
        
        **Recommended:**
        - Samples: 40-60
        - Time points: 48
        - Mode: Quick Start
        - High SNR (>5)
        """)
        st.markdown('</div>', unsafe_allow_html=True)
    
    with col3:
        st.markdown('<div class="metric-card">', unsafe_allow_html=True)
        st.markdown("### 🧪 Methods Testing")
        st.markdown("""
        **Scenario:** Evaluate analysis methods under various conditions
        
        **Recommended:**
        - Samples: 80-120
        - Time points: 72-96
        - Mode: Advanced
        - Add harmonics/outliers
        """)
        st.markdown('</div>', unsafe_allow_html=True)

# Footer
st.markdown("---")
st.markdown("""
<div style='text-align: center; color: #6b7280; padding: 2rem 0;'>
    <p><b>Circadian Rhythm Analyzer Pro v2.0</b></p>
    <p>Built with Streamlit • Powered by Scientific Python Ecosystem</p>
    <p style='font-size: 0.9rem;'>scipy • numpy • pandas • plotly • scikit-learn</p>
</div>
""", unsafe_allow_html=True)
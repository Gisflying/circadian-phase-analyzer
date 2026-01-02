"""
Circadian Rhythm Analysis Platform
===================================
A comprehensive scientific tool for analyzing biological rhythms.

Features:
- Multiple rhythm detection algorithms (Cosinor, JTK_CYCLE, RAIN, Lomb-Scargle)
- Circular statistics and phase analysis
- Spectral decomposition
- Machine learning clustering
- Interactive visualizations
- Publication-ready exports

Requirements:
    pip install streamlit numpy pandas scipy plotly scikit-learn

Run: 
    streamlit run circadian_analyzer. py
"""
import streamlit as st
import numpy as np
import pandas as pd
import plotly. graph_objects as go
import plotly. express as px
from plotly.subplots import make_subplots
from scipy import stats
from scipy.stats import mannwhitneyu, kruskal
from scipy.signal import welch, detrend, find_peaks, lombscargle
from scipy. optimize import curve_fit, minimize
from scipy.interpolate import CubicSpline
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score
from sklearn.manifold import TSNE
import warnings
from datetime import datetime
from typing import Dict, List, Tuple, Optional, Union
from dataclasses import dataclass
from enum import Enum
import json
import io
import base64

warnings.filterwarnings('ignore')
np.random.seed(42)

# =============================================================================
# CONFIGURATION
# =============================================================================
st.set_page_config(
    page_title="Circadian Analysis",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# =============================================================================
# CONSTANTS
# =============================================================================
PI = np.pi
TWO_PI = 2 * np.pi
HOURS_PER_DAY = 24.0
MINUTES_PER_HOUR = 60.0
SECONDS_PER_MINUTE = 60.0

# Color palette - professional and accessible
COLORS = {
    'primary':  '#4F46E5',
    'secondary':  '#7C3AED',
    'success':  '#059669',
    'warning': '#D97706',
    'danger': '#DC2626',
    'info': '#0284C7',
    'group1': '#3B82F6',
    'group2': '#EF4444',
    'group1_light': 'rgba(59, 130, 246, 0.15)',
    'group2_light': 'rgba(239, 68, 68, 0.15)',
    'gray': '#6B7280',
    'light_gray': '#F3F4F6',
    'dark':  '#1F2937',
    'white': '#FFFFFF'
}

# =============================================================================
# ENUMS AND DATA CLASSES
# =============================================================================
class WaveformType(Enum):
    COSINE = "cosine"
    SINE = "sine"
    SQUARE = "square"
    SAWTOOTH = "sawtooth"
    BIMODAL = "bimodal"
    ASYMMETRIC = "asymmetric"


class AlgorithmType(Enum):
    COSINOR = "Cosinor"
    JTK_CYCLE = "JTK_CYCLE"
    RAIN = "RAIN"
    LOMB_SCARGLE = "Lomb-Scargle"
    ARSER = "ARSER"


@dataclass
class CosinorResult: 
    """Results from cosinor regression analysis."""
    mesor: float
    amplitude: float
    acrophase_rad:  float
    acrophase_hours: float
    r_squared: float
    p_value: float
    f_statistic: float
    fitted_values: np. ndarray
    residuals: np.ndarray
    confidence_intervals: Dict[str, Tuple[float, float]]
    success: bool


@dataclass
class RhythmParameters: 
    """Parameters describing a circadian rhythm."""
    period:  float
    amplitude:  float
    phase:  float
    mesor: float
    robustness: float


@dataclass
class StatisticalResult: 
    """Container for statistical test results."""
    test_name:  str
    statistic: float
    p_value: float
    effect_size:  Optional[float]
    confidence_interval:  Optional[Tuple[float, float]]
    significant: bool
    interpretation: str


# =============================================================================
# CLEAN MODERN CSS THEME
# =============================================================================
st.markdown("""
<style>
    /* Google Fonts */
    @import url('https://fonts.googleapis.com/css2? family=Inter:wght@300;400;500;600;700&display=swap');
    @import url('https://fonts.googleapis.com/css2?family=Fira+Code:wght@400;500&display=swap');
    
    /* CSS Variables */
    : root {
        --font-sans: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
        --font-mono:  'Fira Code', 'Consolas', monospace;
        
        --color-primary: #4F46E5;
        --color-primary-hover: #4338CA;
        --color-secondary: #7C3AED;
        
        --color-success: #059669;
        --color-warning: #D97706;
        --color-error: #DC2626;
        --color-info: #0284C7;
        
        --color-bg: #FAFBFC;
        --color-bg-secondary: #FFFFFF;
        --color-bg-tertiary: #F3F4F6;
        
        --color-text: #1F2937;
        --color-text-secondary: #4B5563;
        --color-text-muted: #9CA3AF;
        
        --color-border: #E5E7EB;
        --color-border-hover: #D1D5DB;
        
        --shadow-sm: 0 1px 2px 0 rgba(0, 0, 0, 0.05);
        --shadow-md: 0 4px 6px -1px rgba(0, 0, 0, 0.1), 0 2px 4px -1px rgba(0, 0, 0, 0.06);
        --shadow-lg:  0 10px 15px -3px rgba(0, 0, 0, 0.1), 0 4px 6px -2px rgba(0, 0, 0, 0.05);
        
        --radius-sm: 6px;
        --radius-md: 8px;
        --radius-lg: 12px;
        --radius-xl: 16px;
        
        --space-1: 0.25rem;
        --space-2: 0.5rem;
        --space-3: 0.75rem;
        --space-4: 1rem;
        --space-5: 1.25rem;
        --space-6: 1.5rem;
        --space-8: 2rem;
    }
    
    /* Global Styles */
    . stApp {
        background-color: var(--color-bg);
        font-family: var(--font-sans);
        color: var(--color-text);
    }
    
    /* Hide Streamlit branding */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}
    
    /* Main container */
    . main . block-container {
        padding: 2rem 2. 5rem;
        max-width: 1600px;
    }
    
    /* Typography */
    h1, h2, h3, h4, h5, h6 {
        font-family: var(--font-sans);
        font-weight: 600;
        color: var(--color-text);
    }
    
    /* Page Header */
    .page-header {
        text-align: center;
        padding: 1. 5rem 0 2rem 0;
        margin-bottom: 1rem;
    }
    
    . page-title {
        font-size: 2.25rem;
        font-weight: 700;
        color: var(--color-text);
        margin-bottom: 0.5rem;
        letter-spacing: -0.025em;
    }
    
    . page-subtitle {
        font-size:  1rem;
        color:  var(--color-text-secondary);
        font-weight: 400;
        max-width: 600px;
        margin: 0 auto;
        line-height: 1.6;
    }
    
    /* Cards */
    .card {
        background:  var(--color-bg-secondary);
        border: 1px solid var(--color-border);
        border-radius: var(--radius-lg);
        padding: var(--space-5);
        box-shadow: var(--shadow-sm);
        transition:  all 0.2s ease;
    }
    
    .card:hover {
        box-shadow: var(--shadow-md);
        border-color: var(--color-border-hover);
    }
    
    .card-header {
        font-size: 0.875rem;
        font-weight:  600;
        color:  var(--color-text-secondary);
        text-transform: uppercase;
        letter-spacing: 0.05em;
        margin-bottom: var(--space-3);
    }
    
    .card-value {
        font-size: 1.75rem;
        font-weight: 700;
        color:  var(--color-text);
        font-family: var(--font-mono);
    }
    
    . card-footer {
        font-size: 0.8rem;
        color: var(--color-text-muted);
        margin-top: var(--space-2);
    }
    
    /* Metric Grid */
    .metric-grid {
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
        gap: var(--space-4);
        margin:  var(--space-6) 0;
    }
    
    /* Section Headers */
    . section-title {
        font-size: 1.25rem;
        font-weight: 600;
        color:  var(--color-text);
        margin:  var(--space-8) 0 var(--space-4) 0;
        padding-bottom: var(--space-3);
        border-bottom: 2px solid var(--color-border);
        display: flex;
        align-items:  center;
        gap: var(--space-2);
    }
    
    .section-title::before {
        content:  '';
        width: 4px;
        height: 1. 25rem;
        background: linear-gradient(180deg, var(--color-primary), var(--color-secondary));
        border-radius: 2px;
    }
    
    /* Alert Boxes */
    .alert {
        padding: var(--space-4) var(--space-5);
        border-radius: var(--radius-md);
        margin: var(--space-4) 0;
        display: flex;
        align-items: flex-start;
        gap: var(--space-3);
    }
    
    .alert-info {
        background:  #EFF6FF;
        border: 1px solid #BFDBFE;
        color: #1E40AF;
    }
    
    .alert-success {
        background: #ECFDF5;
        border: 1px solid #A7F3D0;
        color: #065F46;
    }
    
    .alert-warning {
        background: #FFFBEB;
        border:  1px solid #FDE68A;
        color: #92400E;
    }
    
    . alert-error {
        background: #FEF2F2;
        border: 1px solid #FECACA;
        color: #991B1B;
    }
    
    /* Math Display */
    .math-container {
        background:  var(--color-bg-secondary);
        border: 1px solid var(--color-border);
        border-radius: var(--radius-md);
        padding: var(--space-5);
        margin: var(--space-4) 0;
        overflow-x: auto;
    }
    
    .math-title {
        font-size: 0.875rem;
        font-weight:  600;
        color: var(--color-text-secondary);
        margin-bottom: var(--space-3);
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }
    
    /* Tables */
    .styled-table {
        width: 100%;
        border-collapse: collapse;
        font-size: 0.875rem;
    }
    
    .styled-table th {
        background:  var(--color-bg-tertiary);
        padding: var(--space-3) var(--space-4);
        text-align: left;
        font-weight: 600;
        color:  var(--color-text-secondary);
        border-bottom: 2px solid var(--color-border);
    }
    
    .styled-table td {
        padding: var(--space-3) var(--space-4);
        border-bottom: 1px solid var(--color-border);
    }
    
    . styled-table tr: hover {
        background: var(--color-bg-tertiary);
    }
    
    /* Sidebar */
    section[data-testid="stSidebar"] {
        background:  var(--color-bg-secondary);
        border-right: 1px solid var(--color-border);
    }
    
    section[data-testid="stSidebar"] . block-container {
        padding: var(--space-4);
    }
    
    /* Tabs */
    .stTabs [data-baseweb="tab-list"] {
        gap:  var(--space-1);
        background: var(--color-bg-tertiary);
        padding: var(--space-2);
        border-radius: var(--radius-lg);
    }
    
    .stTabs [data-baseweb="tab"] {
        border-radius: var(--radius-md);
        padding: var(--space-3) var(--space-5);
        font-weight: 500;
        font-size: 0.875rem;
    }
    
    . stTabs [aria-selected="true"] {
        background:  var(--color-bg-secondary);
        box-shadow: var(--shadow-sm);
    }
    
    /* Buttons */
    . stButton > button {
        border-radius: var(--radius-md);
        font-weight: 500;
        font-size: 0.875rem;
        padding: var(--space-3) var(--space-5);
        transition:  all 0.15s ease;
        border: 1px solid transparent;
    }
    
    .stButton > button:hover {
        transform: translateY(-1px);
        box-shadow: var(--shadow-md);
    }
    
    .stButton > button[kind="primary"] {
        background: linear-gradient(135deg, var(--color-primary), var(--color-secondary));
        color: white;
        border: none;
    }
    
    /* Input Elements */
    .stTextInput > div > div > input,
    .stNumberInput > div > div > input,
    .stSelectbox > div > div {
        border-radius: var(--radius-md);
        border-color: var(--color-border);
        font-size: 0.875rem;
    }
    
    . stTextInput > div > div > input: focus,
    . stNumberInput > div > div > input: focus {
        border-color: var(--color-primary);
        box-shadow: 0 0 0 3px rgba(79, 70, 229, 0.1);
    }
    
    /* Slider */
    .stSlider > div > div > div > div {
        background: var(--color-primary);
    }
    
    /* Expander */
    . streamlit-expanderHeader {
        font-weight: 500;
        font-size: 0.875rem;
        background: var(--color-bg-tertiary);
        border-radius: var(--radius-md);
    }
    
    /* DataFrames */
    .stDataFrame {
        border-radius: var(--radius-md);
        overflow: hidden;
        border: 1px solid var(--color-border);
    }
    
    /* Progress */
    .stProgress > div > div {
        background: linear-gradient(90deg, var(--color-primary), var(--color-secondary));
    }
    
    /* Code Blocks */
    code {
        font-family: var(--font-mono);
        font-size: 0.8rem;
        background: var(--color-bg-tertiary);
        padding: 0.15rem 0.4rem;
        border-radius: var(--radius-sm);
    }
    
    /* Dividers */
    hr {
        border:  none;
        height: 1px;
        background: var(--color-border);
        margin: var(--space-6) 0;
    }
    
    /* Tooltips */
    [data-tooltip] {
        position: relative;
    }
    
    /* Download buttons */
    .download-btn {
        display: inline-flex;
        align-items: center;
        gap: var(--space-2);
        padding: var(--space-3) var(--space-4);
        background: var(--color-bg-secondary);
        border: 1px solid var(--color-border);
        border-radius: var(--radius-md);
        font-size: 0.875rem;
        font-weight: 500;
        color: var(--color-text);
        cursor: pointer;
        transition: all 0.15s ease;
        text-decoration: none;
    }
    
    .download-btn:hover {
        background: var(--color-bg-tertiary);
        border-color: var(--color-border-hover);
    }
    
    /* Statistics Badge */
    .stat-badge {
        display: inline-flex;
        align-items: center;
        padding: var(--space-1) var(--space-3);
        border-radius: 9999px;
        font-size: 0.75rem;
        font-weight: 600;
    }
    
    . stat-badge-success {
        background:  #ECFDF5;
        color: #059669;
    }
    
    . stat-badge-warning {
        background:  #FFFBEB;
        color: #D97706;
    }
    
    .stat-badge-error {
        background: #FEF2F2;
        color: #DC2626;
    }
    
    /* Algorithm Cards */
    .algo-card {
        background: var(--color-bg-secondary);
        border: 1px solid var(--color-border);
        border-radius: var(--radius-lg);
        padding: var(--space-5);
        margin: var(--space-3) 0;
    }
    
    .algo-card-title {
        font-size: 1rem;
        font-weight: 600;
        color: var(--color-text);
        margin-bottom: var(--space-2);
    }
    
    .algo-card-desc {
        font-size: 0.875rem;
        color: var(--color-text-secondary);
        line-height: 1.5;
    }
    
    /* Footer */
    . app-footer {
        text-align: center;
        padding:  var(--space-8) var(--space-4);
        color: var(--color-text-muted);
        font-size: 0.8rem;
        border-top: 1px solid var(--color-border);
        margin-top: var(--space-8);
    }
    
    /* Responsive */
    @media (max-width: 768px) {
        .main .block-container {
            padding: var(--space-4);
        }
        
        .page-title {
            font-size: 1.75rem;
        }
        
        . metric-grid {
            grid-template-columns: repeat(2, 1fr);
        }
    }
</style>
""", unsafe_allow_html=True)


# =============================================================================
# ENUMS AND DATA CLASSES
# =============================================================================
class WaveformType(Enum):
    COSINE = "cosine"
    SINE = "sine"
    SQUARE = "square"
    SAWTOOTH = "sawtooth"
    BIMODAL = "bimodal"
    ASYMMETRIC = "asymmetric"


class AlgorithmType(Enum):
    COSINOR = "Cosinor"
    JTK_CYCLE = "JTK_CYCLE"
    RAIN = "RAIN"
    LOMB_SCARGLE = "Lomb-Scargle"
    ARSER = "ARSER"


@dataclass
class CosinorResult:
    """Results from cosinor regression analysis."""
    mesor: float
    amplitude: float
    acrophase_rad: float
    acrophase_hours: float
    r_squared: float
    p_value: float
    f_statistic: float
    fitted_values: np. ndarray
    residuals: np.ndarray
    confidence_intervals: Dict[str, Tuple[float, float]]
    success: bool


@dataclass
class RhythmParameters:
    """Parameters describing a circadian rhythm."""
    period:  float
    amplitude:  float
    phase:  float
    mesor: float
    robustness: float


@dataclass
class StatisticalResult:
    """Container for statistical test results."""
    test_name: str
    statistic: float
    p_value: float
    effect_size: Optional[float]
    confidence_interval: Optional[Tuple[float, float]]
    significant: bool
    interpretation: str


# =============================================================================
# UTILITY FUNCTIONS
# =============================================================================
def format_pvalue(p: float, threshold:  float = 0.001) -> str:
    """Format p-value for display."""
    if p < threshold:
        return f"< {threshold}"
    elif p < 0.01:
        return f"{p:.4f}"
    elif p < 0.05:
        return f"{p:.3f}"
    else:
        return f"{p:.2f}"


def format_number(x: float, decimals: int = 3) -> str:
    """Format number with appropriate precision."""
    if abs(x) < 0.001 and x != 0:
        return f"{x:.2e}"
    return f"{x:.{decimals}f}"


def calculate_snr(signal: np.ndarray, noise_std: float) -> float:
    """Calculate signal-to-noise ratio."""
    signal_power = np.var(signal)
    noise_power = noise_std ** 2
    if noise_power == 0:
        return float('inf')
    return 10 * np. log10(signal_power / noise_power)


def circular_mean(angles: np.ndarray) -> float:
    """Compute circular mean of angles in radians."""
    return np.arctan2(np. mean(np.sin(angles)), np.mean(np.cos(angles)))


def circular_std(angles: np. ndarray) -> float:
    """Compute circular standard deviation."""
    R = np.sqrt(np.mean(np.cos(angles))**2 + np. mean(np.sin(angles))**2)
    return np.sqrt(-2 * np.log(max(R, 1e-10)))


def circular_r(angles: np.ndarray) -> float:
    """Compute mean resultant length."""
    C = np.mean(np.cos(angles))
    S = np.mean(np.sin(angles))
    return np.sqrt(C**2 + S**2)


def rad_to_hours(radians: float, period: float = 24.0) -> float:
    """Convert radians to hours."""
    hours = (radians * period / TWO_PI) % period
    return hours


def hours_to_rad(hours: float, period: float = 24.0) -> float:
    """Convert hours to radians."""
    return (hours * TWO_PI / period) % TWO_PI


def cohens_d(group1: np.ndarray, group2: np.ndarray) -> float:
    """Calculate Cohen's d effect size."""
    n1, n2 = len(group1), len(group2)
    var1, var2 = np.var(group1, ddof=1), np.var(group2, ddof=1)
    pooled_std = np.sqrt(((n1 - 1) * var1 + (n2 - 1) * var2) / (n1 + n2 - 2))
    if pooled_std == 0:
        return 0.0
    return (np.mean(group1) - np.mean(group2)) / pooled_std


def interpret_effect_size(d: float) -> str:
    """Interpret Cohen's d effect size."""
    d = abs(d)
    if d < 0.2:
        return "negligible"
    elif d < 0.5:
        return "small"
    elif d < 0.8:
        return "medium"
    else: 
        return "large"


# =============================================================================
# DATA GENERATION
# =============================================================================
def generate_waveform(t:  np.ndarray, waveform_type: str, phase:  float = 0) -> np.ndarray:
    """
    Generate different waveform shapes. 
    
    Parameters
    ----------
    t : np.ndarray
        Time points in radians (0 to 2π)
    waveform_type :  str
        Type of waveform: 'cosine', 'sine', 'square', 'sawtooth', 'bimodal', 'asymmetric'
    phase : float
        Phase shift in radians
        
    Returns
    -------
    np. ndarray
        Waveform values normalized to [-1, 1]
    """
    theta = (t - phase) % TWO_PI
    
    if waveform_type == 'cosine': 
        return np. cos(theta)
    
    elif waveform_type == 'sine': 
        return np.sin(theta)
    
    elif waveform_type == 'square':
        return np.sign(np.cos(theta))
    
    elif waveform_type == 'sawtooth':
        return 2 * (theta / TWO_PI) - 1
    
    elif waveform_type == 'bimodal':
        # Two peaks per cycle
        return 0.6 * np.cos(theta) + 0.4 * np.cos(2 * theta)
    
    elif waveform_type == 'asymmetric':
        # Slow rise, fast fall
        x = theta / TWO_PI
        return np.where(x < 0.7, np.sin(PI * x / 0.7) ** 2, -np.sin(PI * (x - 0.7) / 0.3) ** 2)
    
    else: 
        return np.cos(theta)

@st.cache_data
def generate_circadian_data(params: dict) -> Tuple[pd.DataFrame, dict]:
    """
    Generate synthetic circadian rhythm data with realistic biological properties.
    
    Mathematical Model
    ------------------
    For each sample i in group g:
    
    $$y_i(t) = M + A_i \\cdot f(\\omega t - \\phi_i) \\cdot D(t) + \\beta t + \\varepsilon_i(t)$$
    
    Where: 
    - $M$ :  Mesor (rhythm-adjusted mean)
    - $A_i$ :  Individual amplitude (log-normal distributed)
    - $f$ : Waveform function
    - $\\omega = 2\\pi/\\tau$ : Angular frequency
    - $\\phi_i$ : Individual phase (normally distributed around group mean)
    - $D(t) = e^{-\\lambda t}$ : Damping envelope
    - $\\beta$ : Linear trend coefficient
    - $\\varepsilon_i(t) \\sim N(0, \\sigma^2)$ : Measurement noise
    
    Parameters
    ----------
    params : dict
        Dictionary containing all generation parameters
        
    Returns
    -------
    Tuple[pd.DataFrame, dict]
        Generated data and metadata
    """
    # Extract parameters
    n_total = params['n_samples']
    n_time = params['time_points']
    amplitude = params['signal_strength']
    noise_std = params['noise_level']
    phase1 = params['group1_phase']
    phase2 = params['group2_phase']
    period = params['period_length']
    damping = params['damping']
    trend = params['trend']
    use_harmonics = params['harmonics']
    harmonic_amp = params['harmonic_amp']
    outlier_pct = params['outliers']
    group_ratio = params['group_ratio']
    waveform = params['waveform']
    amp_cv = params['amplitude_variability']
    phase_jitter = params['phase_variability']
    baseline = params['baseline']
    
    # Calculate group sizes
    n_g1 = max(1, int(n_total * group_ratio))
    n_g2 = max(1, n_total - n_g1)
    
    # Time axis
    time_hours = np.linspace(0, period, n_time, endpoint=False)
    omega = TWO_PI / period
    
    def generate_group(n_samples: int, phase_hours: float) -> Tuple[np.ndarray, List[dict]]:
        """Generate data for one group."""
        data = np.zeros((n_samples, n_time))
        sample_info = []
        
        phase_rad = hours_to_rad(phase_hours, period)
        
        for i in range(n_samples):
            # Individual amplitude variation (log-normal)
            if amp_cv > 0:
                ind_amp = amplitude * np.exp(np.random.normal(0, amp_cv))
            else: 
                ind_amp = amplitude
            
            # Individual phase jitter (normal)
            if phase_jitter > 0:
                ind_phase = phase_rad + np.random.normal(0, hours_to_rad(phase_jitter, period))
            else:
                ind_phase = phase_rad
            
            # Generate base rhythm
            theta = omega * time_hours
            rhythm = ind_amp * generate_waveform(theta, waveform, ind_phase)
            
            # Add harmonics (ultradian components)
            if use_harmonics: 
                # 12-hour component
                rhythm += harmonic_amp * ind_amp * 0.4 * np.cos(2 * theta - 2 * ind_phase)
                # 8-hour component  
                rhythm += harmonic_amp * ind_amp * 0.2 * np.cos(3 * theta - 3 * ind_phase)
            
            # Apply damping
            if damping > 0:
                decay = np.exp(-damping * time_hours / period)
                rhythm *= decay
            
            # Add baseline and trend
            signal = baseline + rhythm + trend * time_hours
            
            # Add measurement noise
            noise = np.random.normal(0, noise_std, n_time)
            signal += noise
            
            # Inject outliers
            if outlier_pct > 0:
                n_outliers = max(1, int(n_time * outlier_pct / 100))
                outlier_idx = np.random. choice(n_time, n_outliers, replace=False)
                outlier_signs = np.random. choice([-1, 1], n_outliers)
                outlier_magnitudes = np.random.uniform(3, 5, n_outliers) * noise_std
                signal[outlier_idx] += outlier_signs * outlier_magnitudes
            
            data[i] = signal
            sample_info.append({
                'amplitude': ind_amp,
                'phase_rad': ind_phase % TWO_PI,
                'phase_hours': rad_to_hours(ind_phase, period)
            })
        
        return data, sample_info
    
    # Generate both groups
    g1_data, g1_info = generate_group(n_g1, phase1)
    g2_data, g2_info = generate_group(n_g2, phase2)
    
    # Create column names
    time_cols = [f"T{i: 03d}" for i in range(n_time)]
    
    # Build DataFrames
    df1 = pd.DataFrame(g1_data, columns=time_cols)
    df1['Group'] = 'Group_1'
    df1['SampleID'] = [f"G1_{i:04d}" for i in range(n_g1)]
    
    df2 = pd.DataFrame(g2_data, columns=time_cols)
    df2['Group'] = 'Group_2'
    df2['SampleID'] = [f"G2_{i:04d}" for i in range(n_g2)]
    
    df = pd.concat([df1, df2], ignore_index=True)
    
    # Metadata
    metadata = {
        'time_hours': time_hours,
        'time_columns': time_cols,
        'n_g1': n_g1,
        'n_g2':  n_g2,
        'n_total': n_g1 + n_g2,
        'n_timepoints': n_time,
        'group1_data': g1_data,
        'group2_data': g2_data,
        'group1_info': g1_info,
        'group2_info': g2_info,
        'period': period,
        'sampling_interval': time_hours[1] - time_hours[0] if n_time > 1 else 1.0,
        'generation_params': params. copy(),
        'generated_at': datetime.now().isoformat()
    }
    
    return df, metadata


# =============================================================================
# COSINOR ANALYSIS
# =============================================================================
def cosinor_regression(time:  np.ndarray, data: np.ndarray, period: float = 24.0) -> CosinorResult: 
    """
    Perform single-component cosinor regression. 
    
    Mathematical Framework
    ----------------------
    The cosinor model is: 
    
    $$y(t) = M + A \\cos(\\omega t - \\phi) + \\varepsilon$$
    
    This can be linearized as:
    
    $$y(t) = M + \\beta \\cos(\\omega t) + \\gamma \\sin(\\omega t) + \\varepsilon$$
    
    Where: 
    - $M$ = Mesor (intercept)
    - $\\beta = A \\cos(\\phi)$
    - $\\gamma = A \\sin(\\phi)$
    - $A = \\sqrt{\\beta^2 + \\gamma^2}$ (Amplitude)
    - $\\phi = \\arctan(-\\gamma / \\beta)$ (Acrophase)
    
    The rhythm is tested using an F-test: 
    
    $$F = \\frac{(SS_{reg}/2)}{(SS_{res}/(n-3))} \\sim F_{2, n-3}$$
    
    Parameters
    ----------
    time : np.ndarray
        Time points in hours
    data : np.ndarray
        Observed values
    period : float
        Expected period in hours (default: 24.0)
        
    Returns
    -------
    CosinorResult
        Complete cosinor analysis results
    """
    n = len(data)
    omega = TWO_PI / period
    
    # Design matrix:  [1, cos(ωt), sin(ωt)]
    X = np.column_stack([
        np.ones(n),
        np.cos(omega * time),
        np.sin(omega * time)
    ])
    
    try:
        # Least squares solution
        beta_hat, residuals_sum, rank, s = np.linalg.lstsq(X, data, rcond=None)
        
        mesor = beta_hat[0]
        beta = beta_hat[1]  # cos coefficient
        gamma = beta_hat[2]  # sin coefficient
        
        # Amplitude and acrophase
        amplitude = np.sqrt(beta**2 + gamma**2)
        acrophase_rad = np.arctan2(-gamma, beta)  # Standard convention
        acrophase_hours = rad_to_hours(-acrophase_rad, period)
        
        # Fitted values
        fitted = X @ beta_hat
        residuals = data - fitted
        
        # Sum of squares
        ss_total = np.sum((data - np.mean(data))**2)
        ss_residual = np.sum(residuals**2)
        ss_regression = ss_total - ss_residual
        
        # R-squared
        r_squared = 1 - (ss_residual / ss_total) if ss_total > 0 else 0.0
        r_squared = max(0.0, min(1.0, r_squared))
        
        # F-test for rhythm significance
        df_reg = 2
        df_res = n - 3
        
        if df_res > 0 and ss_residual > 0:
            mse = ss_residual / df_res
            msr = ss_regression / df_reg
            f_stat = msr / mse
            p_value = 1 - stats.f.cdf(f_stat, df_reg, df_res)
        else:
            f_stat = 0.0
            p_value = 1.0
        
        # Confidence intervals (using delta method)
        try:
            XtX_inv = np.linalg.inv(X.T @ X)
            mse = ss_residual / max(1, df_res)
            
            # Standard errors
            se_beta = np.sqrt(mse * XtX_inv[1, 1])
            se_gamma = np.sqrt(mse * XtX_inv[2, 2])
            
            # Amplitude CI (approximate)
            if amplitude > 0:
                se_amp = np.sqrt((beta**2 * se_beta**2 + gamma**2 * se_gamma**2) / amplitude**2)
            else:
                se_amp = 0.0
            
            ci_amp = (max(0, amplitude - 1.96 * se_amp), amplitude + 1.96 * se_amp)
            
            # Mesor CI
            se_mesor = np.sqrt(mse * XtX_inv[0, 0])
            ci_mesor = (mesor - 1.96 * se_mesor, mesor + 1.96 * se_mesor)
            
            confidence_intervals = {
                'amplitude':  ci_amp,
                'mesor':  ci_mesor
            }
        except: 
            confidence_intervals = {
                'amplitude':  (amplitude, amplitude),
                'mesor': (mesor, mesor)
            }
        
        return CosinorResult(
            mesor=mesor,
            amplitude=amplitude,
            acrophase_rad=acrophase_rad,
            acrophase_hours=acrophase_hours,
            r_squared=r_squared,
            p_value=p_value,
            f_statistic=f_stat,
            fitted_values=fitted,
            residuals=residuals,
            confidence_intervals=confidence_intervals,
            success=True
        )
        
    except Exception as e:
        # Return default values on failure
        return CosinorResult(
            mesor=np.mean(data),
            amplitude=(np.max(data) - np.min(data)) / 2,
            acrophase_rad=0.0,
            acrophase_hours=0.0,
            r_squared=0.0,
            p_value=1.0,
            f_statistic=0.0,
            fitted_values=np.full(n, np.mean(data)),
            residuals=data - np.mean(data),
            confidence_intervals={},
            success=False
        )


def population_cosinor(individual_results: List[CosinorResult], period: float = 24.0) -> dict:
    """
    Population-mean cosinor analysis using vector averaging.
    
    Mathematical Framework
    ----------------------
    For a population of N individuals with parameters $(A_i, \\phi_i)$:
    
    Mean vector components:
    $$\\bar{X} = \\frac{1}{N} \\sum_{i=1}^{N} A_i \\cos(\\phi_i)$$
    $$\\bar{Y} = \\frac{1}{N} \\sum_{i=1}^{N} A_i \\sin(\\phi_i)$$
    
    Population amplitude:
    $$A_{pop} = \\sqrt{\\bar{X}^2 + \\bar{Y}^2}$$
    
    Population acrophase: 
    $$\\phi_{pop} = \\arctan(\\bar{Y} / \\bar{X})$$
    """
    valid = [r for r in individual_results if r.success]
    n = len(valid)
    
    if n == 0:
        return None
    
    # Extract parameters
    mesors = np.array([r. mesor for r in valid])
    amplitudes = np.array([r.amplitude for r in valid])
    acrophases = np.array([r.acrophase_rad for r in valid])
    
    # Vector averaging
    X_bar = np.mean(amplitudes * np.cos(acrophases))
    Y_bar = np.mean(amplitudes * np.sin(acrophases))
    
    pop_amplitude = np.sqrt(X_bar**2 + Y_bar**2)
    pop_acrophase_rad = np.arctan2(Y_bar, X_bar)
    
    # Circular concentration
    R = pop_amplitude / np.mean(amplitudes) if np.mean(amplitudes) > 0 else 0.0
    
    return {
        'n':  n,
        'mesor_mean': np.mean(mesors),
        'mesor_std': np.std(mesors, ddof=1) if n > 1 else 0.0,
        'amplitude_population': pop_amplitude,
        'amplitude_mean': np.mean(amplitudes),
        'amplitude_std':  np.std(amplitudes, ddof=1) if n > 1 else 0.0,
        'acrophase_rad':  pop_acrophase_rad,
        'acrophase_hours': rad_to_hours(pop_acrophase_rad, period),
        'concentration_R': R
    }


# =============================================================================
# JTK_CYCLE ALGORITHM
# =============================================================================
def jtk_cycle(data: np.ndarray, periods: List[float] = None, 
              time_step: float = 1.0) -> dict:
    """
    JTK_CYCLE:  Non-parametric test for rhythmic components.
    
    Reference: Hughes et al. (2010) JTK_CYCLE
    
    Mathematical Framework
    ----------------------
    JTK_CYCLE uses Kendall's τ correlation between the data and reference
    waveforms at various phases and periods.
    
    For a reference waveform $R$ and data $Y$:
    $$\\tau = \\frac{(\\text{concordant pairs}) - (\\text{discordant pairs})}{n(n-1)/2}$$
    
    The test statistic is based on the maximum |τ| across all phases.
    
    P-values are computed using permutation testing.
    
    Parameters
    ----------
    data : np.ndarray
        Time series data (1D array)
    periods : List[float]
        Periods to test (default: [20, 24, 28] hours)
    time_step : float
        Time step between measurements in hours
        
    Returns
    -------
    dict
        JTK_CYCLE results including tau, period, phase, and p-value
    """
    if periods is None:
        periods = [20.0, 24.0, 28.0]
    
    n = len(data)
    time = np.arange(n) * time_step
    
    best_tau = 0.0
    best_period = 24.0
    best_phase = 0.0
    
    # Test each period
    for period in periods: 
        n_phases = int(period / time_step)
        
        for phase_idx in range(n_phases):
            phase = phase_idx * time_step
            
            # Reference waveform
            ref = np.cos(TWO_PI * (time - phase) / period)
            
            # Kendall's tau
            tau, _ = stats.kendalltau(data, ref)
            
            if abs(tau) > abs(best_tau):
                best_tau = tau
                best_period = period
                best_phase = phase
    
    # Permutation test for p-value
    n_permutations = 1000
    perm_taus = np.zeros(n_permutations)
    
    for i in range(n_permutations):
        perm_data = np.random.permutation(data)
        ref = np.cos(TWO_PI * (time - best_phase) / best_period)
        perm_taus[i], _ = stats.kendalltau(perm_data, ref)
    
    p_value = np.mean(np.abs(perm_taus) >= np.abs(best_tau))
    
    # Amplitude estimate (robust)
    amplitude = (np.percentile(data, 90) - np.percentile(data, 10)) / 2
    
    return {
        'tau': best_tau,
        'period':  best_period,
        'phase_hours': best_phase,
        'amplitude': amplitude,
        'p_value':  max(p_value, 1e-10),
        'significant': p_value < 0.05,
        'n_permutations': n_permutations
    }


# =============================================================================
# RAIN ALGORITHM
# =============================================================================
def rain_test(data: np.ndarray, period:  float = 24.0) -> dict:
    """
    RAIN: Rhythmicity Analysis Incorporating Non-parametric methods.
    
    Reference: Thaben & Westermark (2014)
    
    Mathematical Framework
    ----------------------
    RAIN tests for rhythmicity without assuming waveform symmetry.
    It uses umbrella alternatives for both rising and falling phases.
    
    The test statistic combines Mann-Kendall trend statistics for
    the rising and falling portions of the waveform: 
    
    $$S = |S_{rise}| + |S_{fall}|$$
    
    Where the Mann-Kendall statistic is: 
    $$S = \\sum_{i<j} \\text{sign}(x_j - x_i)$$
    
    Parameters
    ----------
    data : np.ndarray
        Time series data
    period : float
        Expected period in hours
        
    Returns
    -------
    dict
        RAIN test results
    """
    n = len(data)
    
    # Find peak and trough
    peak_idx = np.argmax(data)
    trough_idx = np.argmin(data)
    
    def mann_kendall_s(x):
        """Calculate Mann-Kendall S statistic."""
        n_x = len(x)
        if n_x < 2:
            return 0
        s = 0
        for i in range(n_x - 1):
            for j in range(i + 1, n_x):
                s += np.sign(x[j] - x[i])
        return s
    
    # Split into rising and falling phases
    if peak_idx > trough_idx: 
        rising = data[trough_idx:peak_idx + 1]
        falling = np.concatenate([data[peak_idx:], data[: trough_idx + 1]])
    else:
        rising = data[peak_idx:trough_idx + 1][: :-1]  # Reverse for falling
        falling = np.concatenate([data[trough_idx:], data[: peak_idx + 1]])
    
    # Mann-Kendall statistics
    s_rise = mann_kendall_s(rising) if len(rising) > 2 else 0
    s_fall = mann_kendall_s(falling[: :-1]) if len(falling) > 2 else 0  # Reverse for expected decline
    
    # Combined statistic
    s_combined = abs(s_rise) + abs(s_fall)
    
    # Permutation test
    n_permutations = 1000
    perm_stats = np.zeros(n_permutations)
    
    for i in range(n_permutations):
        perm = np.random.permutation(data)
        p_peak = np.argmax(perm)
        p_trough = np.argmin(perm)
        
        if p_peak > p_trough: 
            p_rise = perm[p_trough:p_peak + 1]
            p_fall = np.concatenate([perm[p_peak:], perm[: p_trough + 1]])
        else:
            p_rise = perm[p_peak: p_trough + 1][::-1]
            p_fall = np.concatenate([perm[p_trough:], perm[: p_peak + 1]])
        
        ps_rise = mann_kendall_s(p_rise) if len(p_rise) > 2 else 0
        ps_fall = mann_kendall_s(p_fall[: :-1]) if len(p_fall) > 2 else 0
        perm_stats[i] = abs(ps_rise) + abs(ps_fall)
    
    p_value = np.mean(perm_stats >= s_combined)
    
    # Phase estimate
    time_axis = np.linspace(0, period, n, endpoint=False)
    phase_hours = time_axis[peak_idx]
    
    # Asymmetry measure
    asymmetry = abs(len(rising) - len(falling)) / n if n > 0 else 0.0
    
    return {
        'statistic': s_combined,
        's_rise': s_rise,
        's_fall': s_fall,
        'p_value': max(p_value, 1e-10),
        'peak_idx': peak_idx,
        'trough_idx':  trough_idx,
        'phase_hours': phase_hours,
        'asymmetry': asymmetry,
        'significant': p_value < 0.05
    }


# =============================================================================
# LOMB-SCARGLE PERIODOGRAM
# =============================================================================
def lomb_scargle_analysis(time: np.ndarray, data: np.ndarray,
                          min_period: float = 16.0, max_period: float = 32.0,
                          samples_per_peak: int = 10) -> dict:
    """
    Lomb-Scargle periodogram for period estimation.
    
    Mathematical Framework
    ----------------------
    The Lomb-Scargle periodogram handles unevenly sampled data: 
    
    $$P(\\omega) = \\frac{1}{2} \\left[ 
        \\frac{(\\sum_j X_j \\cos\\omega(t_j - \\tau))^2}{\\sum_j \\cos^2\\omega(t_j - \\tau)} +
        \\frac{(\\sum_j X_j \\sin\\omega(t_j - \\tau))^2}{\\sum_j \\sin^2\\omega(t_j - \\tau)}
    \\right]$$
    
    Where τ is defined such that:
    $$\\tan(2\\omega\\tau) = \\frac{\\sum_j \\sin 2\\omega t_j}{\\sum_j \\cos 2\\omega t_j}$$
    """
    # Frequency grid
    min_freq = 1.0 / max_period
    max_freq = 1.0 / min_period
    
    n_freqs = int((max_freq - min_freq) * len(data) * samples_per_peak / (max_freq - min_freq + 1e-10))
    n_freqs = max(100, min(10000, n_freqs))
    
    frequencies = np.linspace(min_freq, max_freq, n_freqs)
    angular_freqs = TWO_PI * frequencies
    
    # Normalize data
    data_centered = data - np.mean(data)
    
    # Compute Lomb-Scargle periodogram
    power = lombscargle(time, data_centered, angular_freqs, normalize=True)
    
    # Find peaks
    peak_indices, properties = find_peaks(power, height=0.1 * np.max(power))
    
    # Dominant period
    if len(peak_indices) > 0:
        best_idx = peak_indices[np.argmax(power[peak_indices])]
    else:
        best_idx = np.argmax(power)
    
    dominant_freq = frequencies[best_idx]
    dominant_period = 1.0 / dominant_freq if dominant_freq > 0 else 24.0
    
    # False alarm probability
    n = len(data)
    max_power = np.max(power)
    fap = 1 - (1 - np.exp(-max_power)) ** n_freqs
    
    return {
        'frequencies': frequencies,
        'periods': 1.0 / frequencies,
        'power': power,
        'dominant_period': dominant_period,
        'dominant_frequency': dominant_freq,
        'max_power': max_power,
        'false_alarm_probability':  fap,
        'significant': fap < 0.05
    }


# =============================================================================
# CIRCULAR STATISTICS
# =============================================================================
def rayleigh_test(angles: np.ndarray) -> StatisticalResult:
    """
    Rayleigh test for circular uniformity.
    
    Mathematical Framework
    ----------------------
    Tests H₀:  Phases are uniformly distributed on the circle.
    
    Mean resultant length:
    $$R = \\frac{1}{n} \\sqrt{\\left(\\sum \\cos\\theta_i\\right)^2 + \\left(\\sum \\sin\\theta_i\\right)^2}$$
    
    Test statistic:
    $$Z = nR^2$$
    
    For large n, under H₀: 
    $$P(Z > z) \\approx e^{-z}$$
    """
    n = len(angles)
    if n == 0:
        return StatisticalResult(
            test_name="Rayleigh",
            statistic=0.0,
            p_value=1.0,
            effect_size=0.0,
            confidence_interval=None,
            significant=False,
            interpretation="No data"
        )
    
    # Mean resultant length
    C = np.sum(np.cos(angles))
    S = np.sum(np.sin(angles))
    R = np.sqrt(C**2 + S**2) / n
    
    # Test statistic
    Z = n * R**2
    
    # P-value
    if n < 50: 
        # Exact formula for small samples
        p_value = np.exp(-Z) * (1 + (2*Z - Z**2)/(4*n) - 
                                (24*Z - 132*Z**2 + 76*Z**3 - 9*Z**4)/(288*n**2))
    else:
        p_value = np.exp(-Z)
    
    p_value = max(0.0, min(1.0, p_value))
    
    # Interpretation
    if p_value < 0.001:
        interpretation = "Very strong evidence of non-uniformity (rhythmicity)"
    elif p_value < 0.01:
        interpretation = "Strong evidence of rhythmicity"
    elif p_value < 0.05:
        interpretation = "Moderate evidence of rhythmicity"
    else:
        interpretation = "No significant rhythmicity detected"
    
    return StatisticalResult(
        test_name="Rayleigh",
        statistic=Z,
        p_value=p_value,
        effect_size=R,
        confidence_interval=None,
        significant=p_value < 0.05,
        interpretation=interpretation
    )


def watson_williams_test(angles1: np.ndarray, angles2: np.ndarray) -> StatisticalResult: 
    """
    Watson-Williams test for comparing two circular means.
    
    Mathematical Framework
    ----------------------
    Tests H₀: The two samples have the same mean direction.
    
    Uses an F-approximation based on the concentration parameter κ:
    
    $$F = \\frac{g(N-2)(R_1 + R_2 - R_p)}{N - R_1 - R_2}$$
    
    Where: 
    - $R_1, R_2$ = resultant lengths of each sample
    - $R_p$ = resultant length of pooled sample
    - $g$ = correction factor depending on κ
    """
    n1, n2 = len(angles1), len(angles2)
    N = n1 + n2
    
    if n1 == 0 or n2 == 0:
        return StatisticalResult(
            test_name="Watson-Williams",
            statistic=0.0,
            p_value=1.0,
            effect_size=None,
            confidence_interval=None,
            significant=False,
            interpretation="Insufficient data"
        )
    
    # Individual resultant lengths
    C1, S1 = np.sum(np.cos(angles1)), np.sum(np.sin(angles1))
    C2, S2 = np.sum(np.cos(angles2)), np.sum(np.sin(angles2))
    R1 = np.sqrt(C1**2 + S1**2)
    R2 = np.sqrt(C2**2 + S2**2)
    
    # Pooled
    Cp, Sp = C1 + C2, S1 + S2
    Rp = np.sqrt(Cp**2 + Sp**2)
    
    # Mean resultant length for concentration estimate
    Rbar = (R1 + R2) / N
    
    # Estimate concentration parameter κ
    if Rbar < 0.53:
        kappa = 2 * Rbar + Rbar**3 + 5 * Rbar**5 / 6
    elif Rbar < 0.85:
        kappa = -0.4 + 1.39 * Rbar + 0.43 / (1 - Rbar)
    else: 
        kappa = 1 / (Rbar**3 - 4*Rbar**2 + 3*Rbar + 1e-10)
    
    # Correction factor
    g = 1 - 3 / (8 * kappa) if kappa > 2 else 1.0
    
    # F-statistic
    denom = N - R1 - R2
    if denom > 0:
        F = g * (N - 2) * (R1 + R2 - Rp) / denom
        p_value = 1 - stats.f.cdf(F, 1, N - 2)
    else:
        F = 0.0
        p_value = 1.0
    
    # Mean directions
    mean1 = np.arctan2(S1, C1)
    mean2 = np.arctan2(S2, C2)
    phase_diff = rad_to_hours(abs(mean1 - mean2))
    
    # Interpretation
    if p_value < 0.001:
        interpretation = f"Highly significant phase difference ({phase_diff:.1f}h)"
    elif p_value < 0.05:
        interpretation = f"Significant phase difference ({phase_diff:.1f}h)"
    else:
        interpretation = "No significant phase difference"
    
    return StatisticalResult(
        test_name="Watson-Williams",
        statistic=F,
        p_value=p_value,
        effect_size=phase_diff,
        confidence_interval=None,
        significant=p_value < 0.05,
        interpretation=interpretation
    )


# =============================================================================
# SPECTRAL ANALYSIS
# =============================================================================
def spectral_analysis(data: np.ndarray, sampling_rate: float) -> dict:
    """
    Spectral analysis using Welch's method. 
    
    Mathematical Framework
    ----------------------
    The power spectral density is estimated by:
    
    $$S_{xx}(f) = \\frac{1}{K} \\sum_{k=1}^{K} |X_k(f)|^2$$
    
    Where K is the number of overlapping segments and X_k is the DFT
    of the k-th windowed segment.
    
    Spectral entropy:
    $$H = -\\sum_i p_i \\log(p_i)$$
    
    Where $p_i = S_{xx}(f_i) / \\sum_j S_{xx}(f_j)$
    """
    # Detrend
    data_detrended = detrend(data)
    
    # Welch's method
    n = len(data)
    nperseg = min(n, 256)
    
    freqs, psd = welch(data_detrended, fs=sampling_rate, nperseg=nperseg)
    
    # Dominant frequency (exclude DC)
    valid_mask = freqs > 0.01
    if np.any(valid_mask):
        valid_freqs = freqs[valid_mask]
        valid_psd = psd[valid_mask]
        
        dom_idx = np.argmax(valid_psd)
        dominant_freq = valid_freqs[dom_idx]
        dominant_period = 1.0 / dominant_freq if dominant_freq > 0 else 24.0
        dominant_power = valid_psd[dom_idx]
    else:
        dominant_freq = 0.0
        dominant_period = 24.0
        dominant_power = 0.0
    
    # Spectral entropy
    psd_norm = psd / (np.sum(psd) + 1e-10)
    spectral_entropy = -np.sum(psd_norm * np.log(psd_norm + 1e-10))
    
    # Band powers (circadian, ultradian)
    circadian_mask = (freqs >= 1/28) & (freqs <= 1/20)
    ultradian_mask = (freqs > 1/12) & (freqs <= 1/4)
    
    circadian_power =    np.sum(psd[circadian_mask]) if np.any(circadian_mask) else 0.0
    ultradian_power =    np.sum(psd[ultradian_mask]) if np.any(ultradian_mask) else 0.0
    
    total_power = np.sum(psd)
    circadian_fraction = circadian_power / total_power if total_power > 0 else 0.0
    
    return {
        'frequencies': freqs,
        'psd':  psd,
        'dominant_frequency': dominant_freq,
        'dominant_period': dominant_period,
        'dominant_power':  dominant_power,
        'spectral_entropy': spectral_entropy,
        'circadian_power': circadian_power,
        'ultradian_power':  ultradian_power,
        'circadian_fraction': circadian_fraction,
        'total_power': total_power
    }


# =============================================================================
# COMPREHENSIVE STATISTICAL ANALYSIS
# =============================================================================
def run_comprehensive_analysis(df: pd.DataFrame, metadata: dict, 
                                alpha: float = 0.05,
                                run_cosinor: bool = True,
                                run_jtk: bool = True,
                                run_rain: bool = True,
                                run_lomb_scargle: bool = True) -> dict:
    """
    Run complete statistical analysis suite. 
    
    Parameters
    ----------
    df : pd.DataFrame
        Data with time columns and Group column
    metadata :  dict
        Metadata from data generation
    alpha : float
        Significance level
    run_* : bool
        Flags for which analyses to run
        
    Returns
    -------
    dict
        Complete analysis results
    """
    time_cols = metadata['time_columns']
    time_hours = metadata['time_hours']
    g1_data = metadata['group1_data']
    g2_data = metadata['group2_data']
    period = metadata['period']
    sampling_interval = metadata['sampling_interval']
    sampling_rate = 1.0 / sampling_interval if sampling_interval > 0 else 1.0
    
    results = {
        'alpha': alpha,
        'n_g1': metadata['n_g1'],
        'n_g2': metadata['n_g2'],
        'n_timepoints': metadata['n_timepoints']
    }
    
    # =========================================================================
    # 1. DESCRIPTIVE STATISTICS
    # =========================================================================
    g1_means = g1_data.mean(axis=0)
    g2_means = g2_data.mean(axis=0)
    g1_sems = stats.sem(g1_data, axis=0)
    g2_sems = stats.sem(g2_data, axis=0)
    
    results['descriptive'] = {
        'group1':  {
            'mean_profile': g1_means,
            'sem_profile': g1_sems,
            'global_mean': np.mean(g1_data),
            'global_std': np.std(g1_data),
            'min':  np.min(g1_data),
            'max': np.max(g1_data)
        },
        'group2': {
            'mean_profile': g2_means,
            'sem_profile': g2_sems,
            'global_mean': np.mean(g2_data),
            'global_std':  np.std(g2_data),
            'min': np.min(g2_data),
            'max': np.max(g2_data)
        }
    }
    
    # =========================================================================
    # 2. COSINOR ANALYSIS
    # =========================================================================
    if run_cosinor: 
        # Individual fits
        g1_cosinor_individual = [
            cosinor_regression(time_hours, row, period) for row in g1_data
        ]
        g2_cosinor_individual = [
            cosinor_regression(time_hours, row, period) for row in g2_data
        ]
        
        # Population cosinor
        g1_population = population_cosinor(g1_cosinor_individual, period)
        g2_population = population_cosinor(g2_cosinor_individual, period)
        
        # Mean profile fits
        g1_mean_cosinor = cosinor_regression(time_hours, g1_means, period)
        g2_mean_cosinor = cosinor_regression(time_hours, g2_means, period)
        
        results['cosinor'] = {
            'group1': {
                'individual': g1_cosinor_individual,
                'population': g1_population,
                'mean_fit': g1_mean_cosinor
            },
            'group2': {
                'individual': g2_cosinor_individual,
                'population': g2_population,
                'mean_fit':  g2_mean_cosinor
            }
        }
    
    # =========================================================================
    # 3. JTK_CYCLE
    # =========================================================================
    if run_jtk: 
        g1_jtk = jtk_cycle(g1_means, time_step=sampling_interval)
        g2_jtk = jtk_cycle(g2_means, time_step=sampling_interval)
        
        results['jtk_cycle'] = {
            'group1':  g1_jtk,
            'group2': g2_jtk
        }
    
    # =========================================================================
    # 4. RAIN
    # =========================================================================
    if run_rain:
        g1_rain = rain_test(g1_means, period)
        g2_rain = rain_test(g2_means, period)
        
        results['rain'] = {
            'group1':  g1_rain,
            'group2':  g2_rain
        }
    
    # =========================================================================
    # 5. LOMB-SCARGLE
    # =========================================================================
    if run_lomb_scargle:
        g1_ls = lomb_scargle_analysis(time_hours, g1_means)
        g2_ls = lomb_scargle_analysis(time_hours, g2_means)
        
        results['lomb_scargle'] = {
            'group1': g1_ls,
            'group2':  g2_ls
        }
    
    # =========================================================================
    # 6. CIRCULAR STATISTICS
    # =========================================================================
    # Extract phases from peak times
    g1_phases = np.array([time_hours[np.argmax(row)] for row in g1_data])
    g2_phases = np.array([time_hours[np.argmax(row)] for row in g2_data])
    
    g1_phases_rad = np.array([hours_to_rad(p, period) for p in g1_phases])
    g2_phases_rad = np.array([hours_to_rad(p, period) for p in g2_phases])
    
    # Rayleigh tests
    g1_rayleigh = rayleigh_test(g1_phases_rad)
    g2_rayleigh = rayleigh_test(g2_phases_rad)
    
    # Watson-Williams test
    ww_test = watson_williams_test(g1_phases_rad, g2_phases_rad)
    
    # Circular statistics
    results['circular'] = {
        'group1': {
            'phases_hours': g1_phases,
            'phases_rad': g1_phases_rad,
            'mean_phase_rad': circular_mean(g1_phases_rad),
            'mean_phase_hours': rad_to_hours(circular_mean(g1_phases_rad), period),
            'circular_std': circular_std(g1_phases_rad),
            'concentration_R': circular_r(g1_phases_rad),
            'rayleigh':  g1_rayleigh
        },
        'group2': {
            'phases_hours': g2_phases,
            'phases_rad': g2_phases_rad,
            'mean_phase_rad': circular_mean(g2_phases_rad),
            'mean_phase_hours': rad_to_hours(circular_mean(g2_phases_rad), period),
            'circular_std':  circular_std(g2_phases_rad),
            'concentration_R': circular_r(g2_phases_rad),
            'rayleigh': g2_rayleigh
        },
        'watson_williams': ww_test
    }
    
    # =========================================================================
    # 7. SPECTRAL ANALYSIS
    # =========================================================================
    g1_spectral = spectral_analysis(g1_means, sampling_rate)
    g2_spectral = spectral_analysis(g2_means, sampling_rate)
    
    results['spectral'] = {
        'group1': g1_spectral,
        'group2': g2_spectral
    }
    
    # =========================================================================
    # 8. GROUP COMPARISON TESTS
    # =========================================================================
    # Per-timepoint t-tests
    t_stats = []
    p_values = []
    
    for i in range(len(time_cols)):
        t, p = stats.ttest_ind(g1_data[:, i], g2_data[:, i])
        t_stats.append(t)
        p_values.append(p)
    
    t_stats = np.array(t_stats)
    p_values = np.array(p_values)
    
    # Multiple testing correction (Benjamini-Hochberg)
    sorted_idx = np.argsort(p_values)
    n_tests = len(p_values)
    bh_threshold = np.arange(1, n_tests + 1) * alpha / n_tests
    
    p_sorted = p_values[sorted_idx]
    reject_sorted = p_sorted <= bh_threshold
    
    # Find the largest k where p_(k) <= k*alpha/m
    if np.any(reject_sorted):
        max_k = np.max(np.where(reject_sorted)[0])
        reject = np.zeros(n_tests, dtype=bool)
        reject[sorted_idx[:max_k + 1]] = True
    else:
        reject = np.zeros(n_tests, dtype=bool)
    
    # Overall ANOVA
    f_stat, p_anova = stats.f_oneway(g1_data. flatten(), g2_data.flatten())
    
    # Effect size
    effect_d = cohens_d(g1_data.flatten(), g2_data.flatten())
    effect_interpretation = interpret_effect_size(effect_d)
    
    # Mann-Whitney U (non-parametric)
    u_stat, p_mannwhitney = mannwhitneyu(g1_data. flatten(), g2_data.flatten(), alternative='two-sided')
    
    results['group_comparison'] = {
        'ttest_per_timepoint': {
            't_statistics': t_stats,
            'p_values': p_values,
            'significant_uncorrected': np.sum(p_values < alpha),
            'significant_bh': np.sum(reject),
            'reject_bh': reject
        },
        'anova': {
            'f_statistic': f_stat,
            'p_value': p_anova,
            'significant':  p_anova < alpha
        },
        'effect_size': {
            'cohens_d':  effect_d,
            'interpretation': effect_interpretation
        },
        'mann_whitney': {
            'u_statistic':  u_stat,
            'p_value': p_mannwhitney,
            'significant': p_mannwhitney < alpha
        }
    }
    
    return results


# =============================================================================
# MACHINE LEARNING ANALYSIS
# =============================================================================
def run_ml_analysis(df: pd.DataFrame, metadata: dict, 
                    n_clusters: int = 3,
                    run_pca: bool = True,
                    run_tsne: bool = True,
                    run_clustering: bool = True) -> dict:
    """
    Machine learning analysis including dimensionality reduction and clustering.
    """
    time_cols = metadata['time_columns']
    data = df[time_cols].values
    groups = df['Group'].values
    
    # Standardize
    scaler = StandardScaler()
    data_scaled = scaler.fit_transform(data)
    
    results = {}
    
    # =========================================================================
    # PCA
    # =========================================================================
    if run_pca:
        pca = PCA(n_components=min(10, data_scaled.shape[1]))
        pca_result = pca. fit_transform(data_scaled)
        
        results['pca'] = {
            'coordinates': pca_result,
            'explained_variance_ratio': pca. explained_variance_ratio_,
            'cumulative_variance': np.cumsum(pca.explained_variance_ratio_),
            'n_components_95': np.argmax(np.cumsum(pca.explained_variance_ratio_) >= 0.95) + 1,
            'loadings': pca. components_
        }
    
    # =========================================================================
    # t-SNE
    # =========================================================================
    if run_tsne and len(data) >= 30:
        perplexity = min(30, len(data) - 1)
        tsne = TSNE(n_components=2, perplexity=perplexity, random_state=42)
        tsne_result = tsne. fit_transform(data_scaled)
        
        results['tsne'] = {
            'coordinates': tsne_result
        }
    
    # =========================================================================
    # CLUSTERING
    # =========================================================================
    if run_clustering: 
        # K-Means
        kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        kmeans_labels = kmeans.fit_predict(data_scaled)
        
        # Hierarchical
        hier = AgglomerativeClustering(n_clusters=n_clusters)
        hier_labels = hier.fit_predict(data_scaled)
        
        # Metrics
        if len(np.unique(kmeans_labels)) > 1:
            silhouette = silhouette_score(data_scaled, kmeans_labels)
            davies_bouldin = davies_bouldin_score(data_scaled, kmeans_labels)
            calinski = calinski_harabasz_score(data_scaled, kmeans_labels)
        else:
            silhouette = 0
            davies_bouldin = 0
            calinski = 0
        
        # Cluster composition
        cluster_composition = {}
        for c in range(n_clusters):
            mask = kmeans_labels == c
            n_g1 = np.sum((groups == 'Group_1') & mask)
            n_g2 = np.sum((groups == 'Group_2') & mask)
            cluster_composition[f'Cluster_{c+1}'] = {
                'total':  np.sum(mask),
                'group1': n_g1,
                'group2': n_g2,
                'purity': max(n_g1, n_g2) / np.sum(mask) if np.sum(mask) > 0 else 0
            }
        
        results['clustering'] = {
            'kmeans': {
                'labels': kmeans_labels,
                'centers': kmeans.cluster_centers_,
                'inertia': kmeans.inertia_
            },
            'hierarchical': {
                'labels': hier_labels
            },
            'metrics': {
                'silhouette': silhouette,
                'davies_bouldin': davies_bouldin,
                'calinski_harabasz': calinski
            },
            'composition': cluster_composition
        }
    
    results['groups'] = groups
    
    return results

# =============================================================================
# VISUALIZATION FUNCTIONS
# =============================================================================
def create_heatmap(df: pd.DataFrame, metadata: dict) -> go.Figure:
    """Create interactive heatmap of all samples."""
    time_cols = metadata['time_columns']
    time_hours = metadata['time_hours']
    
    # Sort by group
    df_sorted = df.sort_values('Group')
    data_matrix = df_sorted[time_cols].values
    sample_ids = df_sorted['SampleID'].values
    groups = df_sorted['Group'].values
    
    # Find group boundary
    n_g1 = np.sum(groups == 'Group_1')
    
    fig = go.Figure()
    
    # Heatmap
    fig.add_trace(go. Heatmap(
        z=data_matrix,
        x=time_hours,
        y=list(range(len(sample_ids))),
        colorscale='RdBu_r',
        colorbar=dict(
            title=dict(text='Activity', side='right'),
            tickfont=dict(size=11)
        ),
        hovertemplate='Time: %{x:.1f}h<br>Sample: %{customdata}<br>Value: %{z:.2f}<extra></extra>',
        customdata=sample_ids
    ))
    
    # Group boundary line using shape instead of add_hline
    fig.add_shape(
        type="line",
        x0=0,
        x1=1,
        y0=n_g1 - 0.5,
        y1=n_g1 - 0.5,
        xref="paper",
        yref="y",
        line=dict(color='#1F2937', width=2, dash='solid')
    )
    
    # Add annotation separately
    fig.add_annotation(
        text="Group Boundary",
        x=1.02,
        y=n_g1 - 0.5,
        xref="paper",
        yref="y",
        showarrow=False,
        font=dict(size=11, color='#1F2937')
    )
    
    fig.update_layout(
        title=dict(text='Sample Activity Heatmap', font=dict(size=16)),
        xaxis=dict(
            title='Time (hours)',
            tickmode='linear',
            dtick=4,
            gridcolor='#E5E7EB'
        ),
        yaxis=dict(
            title='Samples',
            showticklabels=False
        ),
        height=500,
        margin=dict(l=60, r=100, t=50, b=50),
        paper_bgcolor='white',
        plot_bgcolor='white'
    )
    
    return fig


def create_mean_profiles_plot(metadata: dict, results:  dict) -> go.Figure:
    """Create mean profiles with confidence bands."""
    time_hours = metadata['time_hours']
    g1_means = results['descriptive']['group1']['mean_profile']
    g2_means = results['descriptive']['group2']['mean_profile']
    g1_sems = results['descriptive']['group1']['sem_profile']
    g2_sems = results['descriptive']['group2']['sem_profile']
    
    fig = go. Figure()
    
    # Group 1 confidence band
    fig.add_trace(go.Scatter(
        x=np.concatenate([time_hours, time_hours[: :-1]]),
        y=np. concatenate([g1_means + 1.96*g1_sems, (g1_means - 1.96*g1_sems)[::-1]]),
        fill='toself',
        fillcolor=COLORS['group1_light'],
        line=dict(color='rgba(0,0,0,0)'),
        showlegend=False,
        hoverinfo='skip'
    ))
    
    # Group 1 mean line
    fig.add_trace(go. Scatter(
        x=time_hours,
        y=g1_means,
        mode='lines+markers',
        name='Group 1',
        line=dict(color=COLORS['group1'], width=3),
        marker=dict(size=6),
        hovertemplate='Time: %{x:.1f}h<br>Mean: %{y:.2f}<extra>Group 1</extra>'
    ))
    
    # Group 2 confidence band
    fig.add_trace(go.Scatter(
        x=np.concatenate([time_hours, time_hours[::-1]]),
        y=np.concatenate([g2_means + 1.96*g2_sems, (g2_means - 1.96*g2_sems)[::-1]]),
        fill='toself',
        fillcolor=COLORS['group2_light'],
        line=dict(color='rgba(0,0,0,0)'),
        showlegend=False,
        hoverinfo='skip'
    ))
    
    # Group 2 mean line
    fig.add_trace(go.Scatter(
        x=time_hours,
        y=g2_means,
        mode='lines+markers',
        name='Group 2',
        line=dict(color=COLORS['group2'], width=3),
        marker=dict(size=6),
        hovertemplate='Time: %{x:.1f}h<br>Mean:  %{y:.2f}<extra>Group 2</extra>'
    ))
    
    fig.update_layout(
        title=dict(text='Mean Activity Profiles (±95% CI)', font=dict(size=16)),
        xaxis=dict(
            title='Time (hours)',
            tickmode='linear',
            dtick=4,
            gridcolor='#E5E7EB',
            showgrid=True
        ),
        yaxis=dict(
            title='Activity Level',
            gridcolor='#E5E7EB',
            showgrid=True
        ),
        legend=dict(
            x=0.02,
            y=0.98,
            bgcolor='rgba(255,255,255,0.9)',
            bordercolor='#E5E7EB',
            borderwidth=1
        ),
        height=450,
        margin=dict(l=60, r=30, t=50, b=50),
        paper_bgcolor='white',
        plot_bgcolor='white',
        hovermode='x unified'
    )
    
    return fig


def create_cosinor_fit_plot(metadata:  dict, results: dict) -> go.Figure:
    """Create cosinor fit visualization."""
    time_hours = metadata['time_hours']
    period = metadata['period']
    
    g1_means = results['descriptive']['group1']['mean_profile']
    g2_means = results['descriptive']['group2']['mean_profile']
    
    g1_fit = results['cosinor']['group1']['mean_fit']
    g2_fit = results['cosinor']['group2']['mean_fit']
    
    fig = make_subplots(
        rows=1, cols=2,
        subplot_titles=('Group 1: Cosinor Fit', 'Group 2: Cosinor Fit'),
        horizontal_spacing=0.1
    )
    
    # Group 1
    fig.add_trace(go.Scatter(
        x=time_hours, y=g1_means,
        mode='markers',
        name='Data',
        marker=dict(color=COLORS['group1'], size=8, opacity=0.7),
        showlegend=True
    ), row=1, col=1)
    
    fig.add_trace(go.Scatter(
        x=time_hours, y=g1_fit. fitted_values,
        mode='lines',
        name='Cosinor Fit',
        line=dict(color=COLORS['group1'], width=3),
        showlegend=True
    ), row=1, col=1)
    
    # Group 2
    fig.add_trace(go.Scatter(
        x=time_hours, y=g2_means,
        mode='markers',
        name='Data',
        marker=dict(color=COLORS['group2'], size=8, opacity=0.7),
        showlegend=False
    ), row=1, col=2)
    
    fig.add_trace(go.Scatter(
        x=time_hours, y=g2_fit.fitted_values,
        mode='lines',
        name='Cosinor Fit',
        line=dict(color=COLORS['group2'], width=3),
        showlegend=False
    ), row=1, col=2)
    
        # Acrophase markers
    fig. add_vline(x=g1_fit.acrophase_hours, line_dash="dash", line_color=COLORS['group1'],
                  annotation_text=f"φ = {g1_fit.acrophase_hours:.1f}h", row=1, col=1)
    fig.add_vline(x=g2_fit.acrophase_hours, line_dash="dash", line_color=COLORS['group2'],
                  annotation_text=f"φ = {g2_fit.acrophase_hours:.1f}h", row=1, col=2)
    
    fig.update_xaxes(title_text='Time (hours)', gridcolor='#E5E7EB')
    fig.update_yaxes(title_text='Activity', gridcolor='#E5E7EB')
    
    fig.update_layout(
        height=400,
        margin=dict(l=60, r=30, t=60, b=50),
        paper_bgcolor='white',
        plot_bgcolor='white',
        legend=dict(x=0.4, y=1.15, orientation='h')
    )
    
    return fig


def create_phase_distribution_plot(results:  dict, period: float = 24.0) -> go.Figure:
    """Create phase distribution histogram and polar plot."""
    g1_phases = results['circular']['group1']['phases_hours']
    g2_phases = results['circular']['group2']['phases_hours']
    
    fig = make_subplots(
        rows=1, cols=2,
        subplot_titles=('Phase Distribution (Linear)', 'Phase Distribution (Polar)'),
        specs=[[{'type': 'xy'}, {'type':  'polar'}]],
        horizontal_spacing=0.15
    )
    
    # Histogram
    fig. add_trace(go.Histogram(
        x=g1_phases,
        nbinsx=24,
        name='Group 1',
        marker_color=COLORS['group1'],
        opacity=0.7
    ), row=1, col=1)
    
    fig.add_trace(go.Histogram(
        x=g2_phases,
        nbinsx=24,
        name='Group 2',
        marker_color=COLORS['group2'],
        opacity=0.7
    ), row=1, col=1)
    
    # Polar plot
    g1_angles = g1_phases * 360 / period
    g2_angles = g2_phases * 360 / period
    
    fig.add_trace(go.Scatterpolar(
        r=np.ones(len(g1_angles)),
        theta=g1_angles,
        mode='markers',
        name='Group 1',
        marker=dict(color=COLORS['group1'], size=8, opacity=0.6),
        showlegend=False
    ), row=1, col=2)
    
    fig.add_trace(go.Scatterpolar(
        r=np.ones(len(g2_angles)) * 0.85,
        theta=g2_angles,
        mode='markers',
        name='Group 2',
        marker=dict(color=COLORS['group2'], size=8, opacity=0.6),
        showlegend=False
    ), row=1, col=2)
    
    # Mean direction vectors
    g1_mean = results['circular']['group1']['mean_phase_hours'] * 360 / period
    g2_mean = results['circular']['group2']['mean_phase_hours'] * 360 / period
    g1_R = results['circular']['group1']['concentration_R']
    g2_R = results['circular']['group2']['concentration_R']
    
    fig.add_trace(go.Scatterpolar(
        r=[0, g1_R],
        theta=[g1_mean, g1_mean],
        mode='lines',
        line=dict(color=COLORS['group1'], width=4),
        showlegend=False
    ), row=1, col=2)
    
    fig.add_trace(go.Scatterpolar(
        r=[0, g2_R],
        theta=[g2_mean, g2_mean],
        mode='lines',
        line=dict(color=COLORS['group2'], width=4),
        showlegend=False
    ), row=1, col=2)
    
    fig.update_layout(
        height=400,
        barmode='overlay',
        polar=dict(
            radialaxis=dict(visible=True, range=[0, 1.1], showticklabels=False),
            angularaxis=dict(direction='clockwise', period=360)
        ),
        margin=dict(l=60, r=60, t=60, b=50),
        paper_bgcolor='white',
        plot_bgcolor='white'
    )
    
    fig.update_xaxes(title_text='Peak Time (hours)', row=1, col=1)
    fig.update_yaxes(title_text='Count', row=1, col=1)
    
    return fig


def create_spectral_plot(results: dict) -> go.Figure:
    """Create power spectral density plots."""
    g1_spec = results['spectral']['group1']
    g2_spec = results['spectral']['group2']
    
    fig = make_subplots(
        rows=1, cols=2,
        subplot_titles=(
            f'Group 1 (Period: {g1_spec["dominant_period"]:.1f}h)',
            f'Group 2 (Period: {g2_spec["dominant_period"]:.1f}h)'
        ),
        horizontal_spacing=0.1
    )
    
    # Convert to periods
    g1_periods = 1.0 / (g1_spec['frequencies'] + 1e-10)
    g2_periods = 1.0 / (g2_spec['frequencies'] + 1e-10)
    
    # Filter to reasonable period range
    g1_mask = (g1_periods > 4) & (g1_periods < 48)
    g2_mask = (g2_periods > 4) & (g2_periods < 48)
    
    fig.add_trace(go.Scatter(
        x=g1_periods[g1_mask],
        y=g1_spec['psd'][g1_mask],
        mode='lines',
        fill='tozeroy',
        line=dict(color=COLORS['group1'], width=2),
        fillcolor=COLORS['group1_light'],
        name='Group 1'
    ), row=1, col=1)
    
    fig.add_trace(go.Scatter(
        x=g2_periods[g2_mask],
        y=g2_spec['psd'][g2_mask],
        mode='lines',
        fill='tozeroy',
        line=dict(color=COLORS['group2'], width=2),
        fillcolor=COLORS['group2_light'],
        name='Group 2'
    ), row=1, col=2)
    
    # Mark dominant periods
    fig. add_vline(x=g1_spec['dominant_period'], line_dash='dash',
                  line_color=COLORS['primary'], row=1, col=1)
    fig.add_vline(x=g2_spec['dominant_period'], line_dash='dash',
                  line_color=COLORS['primary'], row=1, col=2)
    
    fig.update_xaxes(title_text='Period (hours)', type='log', gridcolor='#E5E7EB')
    fig.update_yaxes(title_text='Power Spectral Density', gridcolor='#E5E7EB')
    
    fig.update_layout(
        height=400,
        margin=dict(l=60, r=30, t=60, b=50),
        paper_bgcolor='white',
        plot_bgcolor='white',
        showlegend=False
    )
    
    return fig


def create_pca_plot(ml_results: dict) -> go.Figure:
    """Create PCA scatter plot."""
    pca_coords = ml_results['pca']['coordinates']
    groups = ml_results['groups']
    var_ratio = ml_results['pca']['explained_variance_ratio']
    
    fig = go.Figure()
    
    for group, color in [('Group_1', COLORS['group1']), ('Group_2', COLORS['group2'])]:
        mask = groups == group
        fig.add_trace(go.Scatter(
            x=pca_coords[mask, 0],
            y=pca_coords[mask, 1],
            mode='markers',
            name=group. replace('_', ' '),
            marker=dict(color=color, size=10, opacity=0.7,
                       line=dict(width=1, color='white'))
        ))
    
    fig.update_layout(
        title=dict(
            text=f'PCA:  PC1 ({var_ratio[0]*100:.1f}%) vs PC2 ({var_ratio[1]*100:.1f}%)',
            font=dict(size=16)
        ),
        xaxis=dict(title=f'PC1 ({var_ratio[0]*100:.1f}%)', gridcolor='#E5E7EB'),
        yaxis=dict(title=f'PC2 ({var_ratio[1]*100:.1f}%)', gridcolor='#E5E7EB'),
        height=450,
        margin=dict(l=60, r=30, t=60, b=50),
        paper_bgcolor='white',
        plot_bgcolor='white',
        legend=dict(x=0.02, y=0.98)
    )
    
    return fig


def create_clustering_plot(ml_results: dict) -> go.Figure:
    """Create clustering visualization."""
    pca_coords = ml_results['pca']['coordinates']
    cluster_labels = ml_results['clustering']['kmeans']['labels']
    groups = ml_results['groups']
    
    n_clusters = len(np.unique(cluster_labels))
    cluster_colors = px.colors.qualitative.Set2[: n_clusters]
    
    fig = go.Figure()
    
    for c in range(n_clusters):
        mask = cluster_labels == c
        fig.add_trace(go.Scatter(
            x=pca_coords[mask, 0],
            y=pca_coords[mask, 1],
            mode='markers',
            name=f'Cluster {c+1}',
            marker=dict(
                color=cluster_colors[c],
                size=10,
                opacity=0.7,
                symbol=['circle' if g == 'Group_1' else 'square' for g in groups[mask]],
                line=dict(width=1, color='white')
            )
        ))
    
    # Cluster centers
    centers = ml_results['clustering']['kmeans']['centers']
    pca_loadings = ml_results['pca']['loadings'][: 2]
    centers_pca = (centers - centers.mean(axis=0)) @ pca_loadings. T
    
    fig.add_trace(go.Scatter(
        x=centers_pca[:, 0],
        y=centers_pca[: , 1],
        mode='markers',
        name='Centroids',
        marker=dict(color='black', size=15, symbol='x',
                   line=dict(width=2, color='white'))
    ))
    
    fig.update_layout(
        title=dict(text='K-Means Clustering (○ = Group 1, □ = Group 2)', font=dict(size=16)),
        xaxis=dict(title='PC1', gridcolor='#E5E7EB'),
        yaxis=dict(title='PC2', gridcolor='#E5E7EB'),
        height=450,
        margin=dict(l=60, r=30, t=60, b=50),
        paper_bgcolor='white',
        plot_bgcolor='white',
        legend=dict(x=1.02, y=0.98)
    )
    
    return fig


def create_ttest_plot(results: dict, time_hours: np.ndarray, alpha: float = 0.05) -> go.Figure:
    """Create per-timepoint t-test results plot."""
    p_values = results['group_comparison']['ttest_per_timepoint']['p_values']
    reject_bh = results['group_comparison']['ttest_per_timepoint']['reject_bh']
    
    fig = go.Figure()
    
    # P-values
    fig.add_trace(go.Scatter(
        x=time_hours,
        y=p_values,
        mode='lines+markers',
        name='P-value',
        line=dict(color=COLORS['primary'], width=2),
        marker=dict(
            size=8,
            color=[COLORS['danger'] if r else COLORS['primary'] for r in reject_bh]
        )
    ))
    
    # Significance threshold
    fig.add_hline(
        y=alpha,
        line_dash='dash',
        line_color=COLORS['danger'],
        annotation=dict(text=f'α = {alpha}', font=dict(size=12))
    )
    
    # Shade significant regions
    for i, (t, p, r) in enumerate(zip(time_hours, p_values, reject_bh)):
        if r: 
            fig.add_vrect(
                x0=t - (time_hours[1] - time_hours[0])/2 if i > 0 else t,
                x1=t + (time_hours[1] - time_hours[0])/2 if i < len(time_hours)-1 else t,
                fillcolor=COLORS['group2_light'],
                line_width=0
            )
    
    fig.update_layout(
        title=dict(text='Per-Timepoint T-Tests (BH Corrected)', font=dict(size=16)),
        xaxis=dict(title='Time (hours)', gridcolor='#E5E7EB'),
        yaxis=dict(title='P-value', type='log', gridcolor='#E5E7EB'),
        height=400,
        margin=dict(l=60, r=30, t=60, b=50),
        paper_bgcolor='white',
        plot_bgcolor='white'
    )
    
    return fig


# =============================================================================
# SESSION STATE INITIALIZATION
# =============================================================================
if 'params' not in st.session_state:
    st.session_state.params = {
        'n_samples': 80,
        'time_points': 48,
        'signal_strength': 3.0,
        'noise_level': 0.5,
        'group1_phase': 8.0,
        'group2_phase': 20.0,
        'period_length': 24.0,
        'damping': 0.0,
        'trend': 0.0,
        'harmonics': False,
        'harmonic_amp': 0.3,
        'outliers': 0,
        'group_ratio': 0.5,
        'waveform':  'cosine',
        'amplitude_variability': 0.1,
        'phase_variability': 0.5,
        'baseline':  5.0
    }

if 'analysis_run' not in st.session_state: 
    st.session_state.analysis_run = False

# =============================================================================
# PAGE HEADER
# =============================================================================
st.markdown('''
<div class="page-header">
    <h1 class="page-title">🔬 Circadian Analysis</h1>
    <p class="page-subtitle">
        Comprehensive statistical analysis for biological rhythm detection using 
        Cosinor regression, JTK_CYCLE, RAIN, and spectral methods.
    </p>
</div>
''', unsafe_allow_html=True)

# =============================================================================
# SIDEBAR
# =============================================================================
with st.sidebar:
    st.markdown("## Configuration")
    
    mode = st.radio(
        "Analysis Mode",
        ["Quick", "Standard", "Advanced"],
        help="Select complexity level"
    )
    
    st.markdown("---")
    
    # Quick Mode
    if mode == "Quick":
        st.markdown("### Data Parameters")
        
        st.session_state.params['n_samples'] = st.slider(
            "Sample Size", 20, 200, st.session_state. params['n_samples'], 10
        )
        
        st.session_state.params['time_points'] = st.slider(
            "Time Points", 12, 96, st.session_state.params['time_points'], 6
        )
        
        st.markdown("### Signal")
        
        st.session_state.params['signal_strength'] = st.slider(
            "Amplitude", 0.5, 10.0, st.session_state.params['signal_strength'], 0.5
        )
        
        st.session_state.params['noise_level'] = st.slider(
            "Noise (σ)", 0.1, 3.0, st.session_state.params['noise_level'], 0.1
        )
        
        st.markdown("### Phase (hours)")
        
        col1, col2 = st.columns(2)
        with col1:
            st.session_state.params['group1_phase'] = st.number_input(
                "Group 1", 0.0, 23.9, st.session_state.params['group1_phase'], 0.5
            )
        with col2:
            st.session_state.params['group2_phase'] = st.number_input(
                "Group 2", 0.0, 23.9, st.session_state.params['group2_phase'], 0.5
            )
    
    # Standard Mode
    elif mode == "Standard":
        with st.expander("Data Generation", expanded=True):
            st.session_state.params['n_samples'] = st.slider(
                "Samples", 20, 300, st.session_state.params['n_samples'], 10
            )
            st.session_state. params['time_points'] = st.slider(
                "Time Points", 12, 144, st.session_state.params['time_points'], 6
            )
            st.session_state. params['group_ratio'] = st.slider(
                "Group 1 Ratio", 0.2, 0.8, st.session_state.params['group_ratio'], 0.05
            )
            st.session_state.params['period_length'] = st.slider(
                "Period (h)", 18.0, 30.0, st.session_state.params['period_length'], 0.5
            )
        
        with st.expander("Signal Properties", expanded=True):
            st.session_state.params['signal_strength'] = st.slider(
                "Amplitude", 0.5, 12.0, st.session_state.params['signal_strength'], 0.5
            )
            st.session_state. params['baseline'] = st.slider(
                "Baseline", 0.0, 20.0, st.session_state.params['baseline'], 0.5
            )
            st.session_state.params['noise_level'] = st.slider(
                "Noise (σ)", 0.1, 4.0, st.session_state.params['noise_level'], 0.1
            )
            
            c1, c2 = st.columns(2)
            with c1:
                st.session_state.params['group1_phase'] = st.slider(
                    "G1 Phase", 0.0, 23.5, st.session_state.params['group1_phase'], 0.5
                )
            with c2:
                st.session_state. params['group2_phase'] = st.slider(
                    "G2 Phase", 0.0, 23.5, st.session_state.params['group2_phase'], 0.5
                )
        
        with st.expander("Variability", expanded=False):
            st.session_state.params['amplitude_variability'] = st.slider(
                "Amplitude CV", 0.0, 0.5, st.session_state.params['amplitude_variability'], 0.05
            )
            st.session_state.params['phase_variability'] = st.slider(
                "Phase Jitter (h)", 0.0, 4.0, st.session_state.params['phase_variability'], 0.25
            )
            st.session_state.params['outliers'] = st.slider(
                "Outliers (%)", 0, 20, st.session_state.params['outliers'], 1
            )
    
    # Advanced Mode
    else: 
        with st.expander("Data", expanded=True):
            st.session_state.params['n_samples'] = st.slider(
                "N", 20, 500, st.session_state.params['n_samples'], 10
            )
            st.session_state.params['time_points'] = st.slider(
                "T", 12, 288, st.session_state.params['time_points'], 6
            )
            st.session_state.params['group_ratio'] = st.slider(
                "Ratio", 0.1, 0.9, st.session_state.params['group_ratio'], 0.05
            )
            st.session_state. params['period_length'] = st.slider(
                "Period", 16.0, 32.0, st.session_state.params['period_length'], 0.5
            )
        
        with st.expander("Signal", expanded=True):
            st.session_state.params['waveform'] = st.selectbox(
                "Waveform", ['cosine', 'sine', 'square', 'sawtooth', 'bimodal', 'asymmetric']
            )
            st.session_state.params['signal_strength'] = st.slider(
                "A", 0.5, 15.0, st.session_state.params['signal_strength'], 0.5
            )
            st.session_state. params['baseline'] = st.slider(
                "M", 0.0, 30.0, st.session_state.params['baseline'], 1.0
            )
            
            c1, c2 = st.columns(2)
            with c1:
                st.session_state.params['group1_phase'] = st.slider(
                    "φ₁", 0.0, 23.5, st.session_state.params['group1_phase'], 0.5
                )
            with c2:
                st.session_state.params['group2_phase'] = st.slider(
                    "φ₂", 0.0, 23.5, st.session_state.params['group2_phase'], 0.5
                )
        
        with st.expander("Modulation", expanded=False):
            st.session_state.params['damping'] = st.slider(
                "Damping (λ)", 0.0, 0.2, st.session_state.params['damping'], 0.01
            )
            st.session_state.params['trend'] = st.slider(
                "Trend (β)", -0.2, 0.2, st.session_state.params['trend'], 0.02
            )
            st.session_state.params['harmonics'] = st.checkbox(
                "Harmonics", st.session_state. params['harmonics']
            )
            if st.session_state.params['harmonics']:
                st.session_state.params['harmonic_amp'] = st.slider(
                    "Harmonic Amp", 0.1, 1.0, st.session_state.params['harmonic_amp'], 0.1
                )
        
        with st.expander("Noise", expanded=False):
            st.session_state.params['noise_level'] = st.slider(
                "σ", 0.05, 5.0, st.session_state.params['noise_level'], 0.05
            )
            st.session_state.params['amplitude_variability'] = st.slider(
                "Amp CV", 0.0, 0.6, st.session_state.params['amplitude_variability'], 0.02
            )
            st.session_state.params['phase_variability'] = st.slider(
                "Phase σ", 0.0, 6.0, st.session_state.params['phase_variability'], 0.1
            )
            st.session_state.params['outliers'] = st.slider(
                "Outliers", 0, 25, st.session_state.params['outliers'], 1
            )
    
    st.markdown("---")
    
    # Statistical settings
    with st.expander("Statistics", expanded=False):
        alpha_level = st.select_slider(
            "α level", [0.001, 0.01, 0.05, 0.10], value=0.05
        )
        
        st.markdown("**Algorithms:**")
        run_cosinor = st.checkbox("Cosinor", True)
        run_jtk = st.checkbox("JTK_CYCLE", True)
        run_rain = st.checkbox("RAIN", True)
        run_ls = st.checkbox("Lomb-Scargle", True)
    
    st.markdown("---")
    
    run_analysis = st.button("🚀 Run Analysis", type="primary", use_container_width=True)
    
    # Info
    with st.expander("ℹ️ Help"):
        st.markdown("""
        **Parameters:**
        - **N**:  Sample size
        - **T**: Time points per cycle
        - **A**: Signal amplitude
        - **σ**: Noise level
        - **φ**: Peak phase (hours)
        - **τ**: Period length
        
        **Algorithms:**
        - **Cosinor**:  Parametric sinusoidal fit
        - **JTK**:  Non-parametric rhythm detection
        - **RAIN**: Asymmetric waveform detection
        - **Lomb-Scargle**: Period estimation
        """)

# =============================================================================
# MAIN ANALYSIS
# =============================================================================
if run_analysis:
    with st.spinner("Generating data and running analysis..."):
        # Generate data
        df, metadata = generate_circadian_data(st.session_state. params)
        
        # Run statistical analysis
        results = run_comprehensive_analysis(
            df, metadata, 
            alpha=alpha_level,
            run_cosinor=run_cosinor,
            run_jtk=run_jtk,
            run_rain=run_rain,
            run_lomb_scargle=run_ls
        )
        
        # Run ML analysis
        ml_results = run_ml_analysis(df, metadata, n_clusters=3)
        
        st.session_state. analysis_run = True
        st.session_state.df = df
        st.session_state. metadata = metadata
        st.session_state. results = results
        st.session_state. ml_results = ml_results
        st.session_state.alpha = alpha_level
    
    st.markdown('''
    <div class="alert alert-success">
        <strong>✓ Analysis Complete</strong> — Explore results in the tabs below. 
    </div>
    ''', unsafe_allow_html=True)

# =============================================================================
# RESULTS DISPLAY
# =============================================================================
if st.session_state. analysis_run: 
    df = st.session_state.df
    metadata = st.session_state.metadata
    results = st.session_state.results
    ml_results = st.session_state.ml_results
    alpha = st.session_state.alpha
    
    # Tabs
    tab1, tab2, tab3, tab4, tab5, tab6, tab7 = st.tabs([
        "📊 Overview",
        "🔬 Cosinor",
        "📈 Algorithms",
        "🔄 Circular",
        "📉 Spectral",
        "🤖 ML",
        "💾 Export"
    ])
    
    # =========================================================================
    # TAB 1: OVERVIEW
    # =========================================================================
    with tab1:
        st.markdown('<div class="section-title">Summary Statistics</div>', unsafe_allow_html=True)
        
        # Metrics row
        col1, col2, col3, col4, col5, col6 = st.columns(6)
        
        with col1:
            st.markdown(f'''
            <div class="card">
                <div class="card-header">Total Samples</div>
                <div class="card-value">{metadata["n_total"]}</div>
                <div class="card-footer">G1:  {metadata["n_g1"]} | G2: {metadata["n_g2"]}</div>
            </div>
            ''', unsafe_allow_html=True)
        
        with col2:
            if 'cosinor' in results:
                amp = results['cosinor']['group1']['mean_fit']. amplitude
                st.markdown(f'''
                <div class="card">
                    <div class="card-header">G1 Amplitude</div>
                    <div class="card-value">{amp:.2f}</div>
                    <div class="card-footer">From cosinor fit</div>
                </div>
                ''', unsafe_allow_html=True)
        
        with col3:
            if 'cosinor' in results: 
                amp = results['cosinor']['group2']['mean_fit'].amplitude
                st.markdown(f'''
                <div class="card">
                    <div class="card-header">G2 Amplitude</div>
                    <div class="card-value">{amp:.2f}</div>
                    <div class="card-footer">From cosinor fit</div>
                </div>
                ''', unsafe_allow_html=True)
        
        with col4:
            if 'cosinor' in results: 
                ph1 = results['cosinor']['group1']['mean_fit']. acrophase_hours
                ph2 = results['cosinor']['group2']['mean_fit']. acrophase_hours
                diff = abs(ph1 - ph2)
                if diff > 12:
                    diff = 24 - diff
                st.markdown(f'''
                <div class="card">
                    <div class="card-header">Phase Difference</div>
                    <div class="card-value">{diff:.1f}h</div>
                    <div class="card-footer">G1: {ph1:.1f}h | G2: {ph2:.1f}h</div>
                </div>
                ''', unsafe_allow_html=True)
        
        with col5:
            snr = st.session_state.params['signal_strength'] / st.session_state. params['noise_level']
            st.markdown(f'''
            <div class="card">
                <div class="card-header">SNR</div>
                <div class="card-value">{snr:.1f}</div>
                <div class="card-footer">Signal / Noise</div>
            </div>
            ''', unsafe_allow_html=True)
        
        with col6:
            d = results['group_comparison']['effect_size']['cohens_d']
            interp = results['group_comparison']['effect_size']['interpretation']
            st.markdown(f'''
            <div class="card">
                <div class="card-header">Effect Size</div>
                <div class="card-value">{d:.2f}</div>
                <div class="card-footer">{interp. title()}</div>
            </div>
            ''', unsafe_allow_html=True)
        
        st.markdown("---")
        
        # Visualizations
        col1, col2 = st.columns([1.2, 1])
        
        with col1:
            st.markdown("#### Activity Heatmap")
            fig_heatmap = create_heatmap(df, metadata)
            st.plotly_chart(fig_heatmap, use_container_width=True)
        
        with col2:
            st.markdown("#### Mean Profiles")
            fig_profiles = create_mean_profiles_plot(metadata, results)
            st.plotly_chart(fig_profiles, use_container_width=True)
        
        # ANOVA results
        st.markdown("---")
        st.markdown("#### Group Comparison")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            f_stat = results['group_comparison']['anova']['f_statistic']
            p_anova = results['group_comparison']['anova']['p_value']
            sig = results['group_comparison']['anova']['significant']
            
            st.markdown(f'''
            <div class="card">
                <div class="card-header">One-Way ANOVA</div>
                <div style="margin-top: 0.5rem;">
                    <strong>F-statistic:</strong> {f_stat:.2f}<br>
                    <strong>P-value:</strong> {format_pvalue(p_anova)}<br>
                    <span class="stat-badge {'stat-badge-success' if sig else 'stat-badge-warning'}">
                        {'Significant' if sig else 'Not Significant'}
                    </span>
                </div>
            </div>
            ''', unsafe_allow_html=True)
        
        with col2:
            u_stat = results['group_comparison']['mann_whitney']['u_statistic']
            p_mw = results['group_comparison']['mann_whitney']['p_value']
            sig = results['group_comparison']['mann_whitney']['significant']
            
            st.markdown(f'''
            <div class="card">
                <div class="card-header">Mann-Whitney U</div>
                <div style="margin-top: 0.5rem;">
                    <strong>U-statistic:</strong> {u_stat:.0f}<br>
                    <strong>P-value:</strong> {format_pvalue(p_mw)}<br>
                    <span class="stat-badge {'stat-badge-success' if sig else 'stat-badge-warning'}">
                        {'Significant' if sig else 'Not Significant'}
                    </span>
                </div>
            </div>
            ''', unsafe_allow_html=True)
        
        with col3:
            n_sig_uc = results['group_comparison']['ttest_per_timepoint']['significant_uncorrected']
            n_sig_bh = results['group_comparison']['ttest_per_timepoint']['significant_bh']
            n_total = metadata['n_timepoints']
            
            st.markdown(f'''
            <div class="card">
                <div class="card-header">Per-Timepoint T-Tests</div>
                <div style="margin-top: 0.5rem;">
                    <strong>Significant (raw):</strong> {n_sig_uc}/{n_total}<br>
                    <strong>Significant (BH):</strong> {n_sig_bh}/{n_total}<br>
                    <strong>α level:</strong> {alpha}
                </div>
            </div>
            ''', unsafe_allow_html=True)
    
    # =========================================================================
    # TAB 2: COSINOR
    # =========================================================================
    with tab2:
        if 'cosinor' not in results:
            st. warning("Cosinor analysis was not run.")
        else:
            st.markdown('<div class="section-title">Cosinor Regression Analysis</div>', unsafe_allow_html=True)
            
            # Mathematical explanation
            st.markdown('''
            <div class="math-container">
                <div class="math-title">Mathematical Model</div>
            ''', unsafe_allow_html=True)
            
            st.latex(r'''
            y(t) = M + A \cos\left(\frac{2\pi t}{\tau} - \phi\right) + \varepsilon
            ''')
            
            st.markdown('''
            <p style="margin-top:  1rem; color: #4B5563; font-size: 0.9rem;">
            Where: <b>M</b> = mesor (rhythm-adjusted mean), <b>A</b> = amplitude, 
            <b>τ</b> = period, <b>φ</b> = acrophase (peak time), <b>ε</b> ~ N(0, σ²)
            </p>
            </div>
            ''', unsafe_allow_html=True)
            
            # Cosinor fit plot
            st.markdown("#### Fitted Models")
            fig_cosinor = create_cosinor_fit_plot(metadata, results)
            st.plotly_chart(fig_cosinor, use_container_width=True)
            
                       # Results table
            st.markdown("#### Parameter Estimates")
            
            g1_fit = results['cosinor']['group1']['mean_fit']
            g2_fit = results['cosinor']['group2']['mean_fit']
            
            cosinor_df = pd.DataFrame({
                'Parameter':  ['Mesor (M)', 'Amplitude (A)', 'Acrophase (φ)', 'R²', 'F-statistic', 'P-value'],
                'Group 1': [
                    f"{g1_fit. mesor:.3f}",
                    f"{g1_fit. amplitude:.3f}",
                    f"{g1_fit.acrophase_hours:.2f} h",
                    f"{g1_fit. r_squared:.4f}",
                    f"{g1_fit.f_statistic:.2f}",
                    format_pvalue(g1_fit. p_value)
                ],
                'Group 2': [
                    f"{g2_fit. mesor:.3f}",
                    f"{g2_fit.amplitude:.3f}",
                    f"{g2_fit.acrophase_hours:.2f} h",
                    f"{g2_fit.r_squared:.4f}",
                    f"{g2_fit.f_statistic:.2f}",
                    format_pvalue(g2_fit.p_value)
                ]
            })
            
            st. dataframe(cosinor_df, use_container_width=True, hide_index=True)
            
            # F-test explanation
            st.markdown('''
            <div class="math-container">
                <div class="math-title">Rhythm Significance Test</div>
            ''', unsafe_allow_html=True)
            
            st.latex(r'''
            F = \frac{SS_{reg}/2}{SS_{res}/(n-3)} \sim F_{2, n-3}
            ''')
            
            st. markdown('''
            <p style="margin-top: 1rem; color: #4B5563; font-size: 0.9rem;">
            The F-test evaluates H₀: β = γ = 0 (no rhythmic component). 
            Rejection indicates significant circadian rhythmicity. 
            </p>
            </div>
            ''', unsafe_allow_html=True)
    
    # =========================================================================
    # TAB 3: ALGORITHMS
    # =========================================================================
    with tab3:
        st.markdown('<div class="section-title">Rhythm Detection Algorithms</div>', unsafe_allow_html=True)
        
        col1, col2 = st.columns(2)
        
        # JTK_CYCLE
        with col1:
            st.markdown("#### JTK_CYCLE")
            
            if 'jtk_cycle' not in results:
                st.info("JTK_CYCLE was not run.")
            else:
                st.markdown('''
                <div class="math-container">
                    <div class="math-title">Algorithm</div>
                ''', unsafe_allow_html=True)
                
                st.latex(r'''
                \tau = \frac{(\text{concordant}) - (\text{discordant})}{n(n-1)/2}
                ''')
                
                st.markdown('''
                <p style="margin-top:  0.5rem; color: #4B5563; font-size: 0.85rem;">
                Non-parametric test using Kendall's τ correlation between data and reference waveforms.
                </p>
                </div>
                ''', unsafe_allow_html=True)
                
                g1_jtk = results['jtk_cycle']['group1']
                g2_jtk = results['jtk_cycle']['group2']
                
                jtk_df = pd.DataFrame({
                    'Metric': ['Kendall τ', 'Period (h)', 'Phase (h)', 'P-value', 'Significant'],
                    'Group 1': [
                        f"{g1_jtk['tau']:.3f}",
                        f"{g1_jtk['period']:.1f}",
                        f"{g1_jtk['phase_hours']:.1f}",
                        format_pvalue(g1_jtk['p_value']),
                        "✓" if g1_jtk['significant'] else "✗"
                    ],
                    'Group 2': [
                        f"{g2_jtk['tau']:.3f}",
                        f"{g2_jtk['period']:.1f}",
                        f"{g2_jtk['phase_hours']:.1f}",
                        format_pvalue(g2_jtk['p_value']),
                        "✓" if g2_jtk['significant'] else "✗"
                    ]
                })
                
                st.dataframe(jtk_df, use_container_width=True, hide_index=True)
        
        # RAIN
        with col2:
            st.markdown("#### RAIN")
            
            if 'rain' not in results:
                st.info("RAIN was not run.")
            else: 
                st.markdown('''
                <div class="math-container">
                    <div class="math-title">Algorithm</div>
                ''', unsafe_allow_html=True)
                
                st.latex(r'''
                S = |S_{rise}| + |S_{fall}|
                ''')
                
                st.markdown('''
                <p style="margin-top: 0.5rem; color: #4B5563; font-size: 0.85rem;">
                Detects rhythms without assuming waveform symmetry using Mann-Kendall statistics.
                </p>
                </div>
                ''', unsafe_allow_html=True)
                
                g1_rain = results['rain']['group1']
                g2_rain = results['rain']['group2']
                
                rain_df = pd.DataFrame({
                    'Metric': ['Statistic', 'Phase (h)', 'Asymmetry', 'P-value', 'Significant'],
                    'Group 1': [
                        f"{g1_rain['statistic']:.0f}",
                        f"{g1_rain['phase_hours']:.1f}",
                        f"{g1_rain['asymmetry']:.2f}",
                        format_pvalue(g1_rain['p_value']),
                        "✓" if g1_rain['significant'] else "✗"
                    ],
                    'Group 2': [
                        f"{g2_rain['statistic']:.0f}",
                        f"{g2_rain['phase_hours']:.1f}",
                        f"{g2_rain['asymmetry']:.2f}",
                        format_pvalue(g2_rain['p_value']),
                        "✓" if g2_rain['significant'] else "✗"
                    ]
                })
                
                st.dataframe(rain_df, use_container_width=True, hide_index=True)
        
        st.markdown("---")
        
        # Lomb-Scargle
        st.markdown("#### Lomb-Scargle Periodogram")
        
        if 'lomb_scargle' not in results: 
            st.info("Lomb-Scargle analysis was not run.")
        else:
            st.markdown('''
            <div class="math-container">
                <div class="math-title">Lomb-Scargle Periodogram</div>
            ''', unsafe_allow_html=True)
            
            st.latex(r'''
            P(\omega) = \frac{1}{2} \left[ 
                \frac{\left(\sum_j X_j \cos\omega(t_j - \tau)\right)^2}{\sum_j \cos^2\omega(t_j - \tau)} +
                \frac{\left(\sum_j X_j \sin\omega(t_j - \tau)\right)^2}{\sum_j \sin^2\omega(t_j - \tau)}
            \right]
            ''')
            
            st.markdown('''
            <p style="margin-top: 0.5rem; color:  #4B5563; font-size:  0.85rem;">
            Spectral analysis method suitable for unevenly sampled data.  Identifies dominant periodicities.
            </p>
            </div>
            ''', unsafe_allow_html=True)
            
            g1_ls = results['lomb_scargle']['group1']
            g2_ls = results['lomb_scargle']['group2']
            
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                st.metric("G1 Dominant Period", f"{g1_ls['dominant_period']:.2f} h")
            with col2:
                st.metric("G1 Max Power", f"{g1_ls['max_power']:.3f}")
            with col3:
                st.metric("G2 Dominant Period", f"{g2_ls['dominant_period']:.2f} h")
            with col4:
                st.metric("G2 Max Power", f"{g2_ls['max_power']:.3f}")
        
        st.markdown("---")
        
        # Algorithm comparison table
        st.markdown("#### Algorithm Comparison Summary")
        
        comparison_data = []
        
        if 'cosinor' in results:
            g1_cos = results['cosinor']['group1']['mean_fit']
            g2_cos = results['cosinor']['group2']['mean_fit']
            comparison_data.append({
                'Algorithm':  'Cosinor',
                'G1 Phase (h)': f"{g1_cos. acrophase_hours:.1f}",
                'G2 Phase (h)': f"{g2_cos.acrophase_hours:.1f}",
                'G1 P-value': format_pvalue(g1_cos.p_value),
                'G2 P-value': format_pvalue(g2_cos.p_value),
                'G1 Rhythmic': "✓" if g1_cos.p_value < alpha else "✗",
                'G2 Rhythmic':  "✓" if g2_cos. p_value < alpha else "✗"
            })
        
        if 'jtk_cycle' in results: 
            comparison_data.append({
                'Algorithm':  'JTK_CYCLE',
                'G1 Phase (h)': f"{results['jtk_cycle']['group1']['phase_hours']:.1f}",
                'G2 Phase (h)': f"{results['jtk_cycle']['group2']['phase_hours']:.1f}",
                'G1 P-value':  format_pvalue(results['jtk_cycle']['group1']['p_value']),
                'G2 P-value': format_pvalue(results['jtk_cycle']['group2']['p_value']),
                'G1 Rhythmic': "✓" if results['jtk_cycle']['group1']['significant'] else "✗",
                'G2 Rhythmic': "✓" if results['jtk_cycle']['group2']['significant'] else "✗"
            })
        
        if 'rain' in results: 
            comparison_data. append({
                'Algorithm': 'RAIN',
                'G1 Phase (h)': f"{results['rain']['group1']['phase_hours']:.1f}",
                'G2 Phase (h)': f"{results['rain']['group2']['phase_hours']:.1f}",
                'G1 P-value':  format_pvalue(results['rain']['group1']['p_value']),
                'G2 P-value': format_pvalue(results['rain']['group2']['p_value']),
                'G1 Rhythmic': "✓" if results['rain']['group1']['significant'] else "✗",
                'G2 Rhythmic': "✓" if results['rain']['group2']['significant'] else "✗"
            })
        
        if comparison_data:
            comparison_df = pd.DataFrame(comparison_data)
            st.dataframe(comparison_df, use_container_width=True, hide_index=True)
    
    # =========================================================================
    # TAB 4: CIRCULAR STATISTICS
    # =========================================================================
    with tab4:
        st.markdown('<div class="section-title">Circular Statistics</div>', unsafe_allow_html=True)
        
        # Mathematical background
        st.markdown('''
        <div class="math-container">
            <div class="math-title">Circular Statistics Framework</div>
        ''', unsafe_allow_html=True)
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("**Mean Resultant Length:**")
            st.latex(r'''
            R = \frac{1}{n} \sqrt{\left(\sum_{i=1}^n \cos\theta_i\right)^2 + \left(\sum_{i=1}^n \sin\theta_i\right)^2}
            ''')
        
        with col2:
            st.markdown("**Circular Mean:**")
            st.latex(r'''
            \bar{\theta} = \arctan\left(\frac{\sum \sin\theta_i}{\sum \cos\theta_i}\right)
            ''')
        
        st.markdown('</div>', unsafe_allow_html=True)
        
        # Phase distribution plot
        st.markdown("#### Phase Distributions")
        fig_phase = create_phase_distribution_plot(results, metadata['period'])
        st.plotly_chart(fig_phase, use_container_width=True)
        
        # Circular statistics results
        st.markdown("#### Circular Parameters")
        
        g1_circ = results['circular']['group1']
        g2_circ = results['circular']['group2']
        
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("G1 Mean Phase", f"{g1_circ['mean_phase_hours']:.2f} h")
        with col2:
            st.metric("G1 Concentration (R)", f"{g1_circ['concentration_R']:.3f}")
        with col3:
            st.metric("G2 Mean Phase", f"{g2_circ['mean_phase_hours']:.2f} h")
        with col4:
            st.metric("G2 Concentration (R)", f"{g2_circ['concentration_R']:.3f}")
        
        st.markdown("---")
        
        # Rayleigh Test
        st.markdown("#### Rayleigh Test for Uniformity")
        
        st.markdown('''
        <div class="math-container">
            <div class="math-title">Rayleigh Test</div>
        ''', unsafe_allow_html=True)
        
        st.latex(r'''
        Z = nR^2, \quad P(Z > z) \approx e^{-z}
        ''')
        
        st.markdown('''
        <p style="margin-top: 0.5rem; color: #4B5563; font-size: 0.85rem;">
        Tests H₀:  Phases are uniformly distributed (no rhythmicity).
        </p>
        </div>
        ''', unsafe_allow_html=True)
        
        col1, col2 = st.columns(2)
        
        with col1:
            g1_ray = g1_circ['rayleigh']
            sig_class = 'stat-badge-success' if g1_ray. significant else 'stat-badge-warning'
            st.markdown(f'''
            <div class="card">
                <div class="card-header">Group 1</div>
                <div style="margin-top: 0.5rem;">
                    <strong>Z-statistic:</strong> {g1_ray. statistic:.3f}<br>
                    <strong>P-value:</strong> {format_pvalue(g1_ray. p_value)}<br>
                    <strong>R: </strong> {g1_ray.effect_size:.3f}<br>
                    <span class="stat-badge {sig_class}">
                        {g1_ray.interpretation}
                    </span>
                </div>
            </div>
            ''', unsafe_allow_html=True)
        
        with col2:
            g2_ray = g2_circ['rayleigh']
            sig_class = 'stat-badge-success' if g2_ray.significant else 'stat-badge-warning'
            st.markdown(f'''
            <div class="card">
                <div class="card-header">Group 2</div>
                <div style="margin-top:  0.5rem;">
                    <strong>Z-statistic:</strong> {g2_ray. statistic:.3f}<br>
                    <strong>P-value:</strong> {format_pvalue(g2_ray.p_value)}<br>
                    <strong>R:</strong> {g2_ray.effect_size:.3f}<br>
                    <span class="stat-badge {sig_class}">
                        {g2_ray.interpretation}
                    </span>
                </div>
            </div>
            ''', unsafe_allow_html=True)
        
        st.markdown("---")
        
        # Watson-Williams Test
        st.markdown("#### Watson-Williams Test")
        
        st.markdown('''
        <div class="math-container">
            <div class="math-title">Two-Sample Circular Comparison</div>
        ''', unsafe_allow_html=True)
        
        st.latex(r'''
        F = \frac{g(N-2)(R_1 + R_2 - R_p)}{N - R_1 - R_2} \sim F_{1, N-2}
        ''')
        
        st.markdown('''
        <p style="margin-top: 0.5rem; color: #4B5563; font-size: 0.85rem;">
        Tests H₀: The two groups have the same mean phase direction. 
        </p>
        </div>
        ''', unsafe_allow_html=True)
        
        ww = results['circular']['watson_williams']
        sig_class = 'stat-badge-success' if ww. significant else 'stat-badge-warning'
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.metric("F-statistic", f"{ww.statistic:.3f}")
        with col2:
            st.metric("P-value", format_pvalue(ww.p_value))
        with col3:
            st.metric("Phase Difference", f"{ww.effect_size:.1f} h" if ww.effect_size else "N/A")
        
        st.markdown(f'''
        <div class="alert {'alert-success' if ww. significant else 'alert-info'}">
            <strong>Result:</strong> {ww.interpretation}
        </div>
        ''', unsafe_allow_html=True)
    
    # =========================================================================
    # TAB 5: SPECTRAL ANALYSIS
    # =========================================================================
    with tab5:
        st.markdown('<div class="section-title">Spectral Analysis</div>', unsafe_allow_html=True)
        
        # Mathematical background
        st.markdown('''
        <div class="math-container">
            <div class="math-title">Welch's Method for Power Spectral Density</div>
        ''', unsafe_allow_html=True)
        
        st.latex(r'''
        S_{xx}(f) = \frac{1}{K} \sum_{k=1}^{K} |X_k(f)|^2
        ''')
        
        st.markdown('''
        <p style="margin-top: 0.5rem; color:  #4B5563; font-size:  0.85rem;">
        Where K is the number of overlapping segments and X_k(f) is the DFT of the k-th windowed segment.
        </p>
        </div>
        ''', unsafe_allow_html=True)
        
        # Spectral plots
        st.markdown("#### Power Spectral Density")
        fig_spectral = create_spectral_plot(results)
        st.plotly_chart(fig_spectral, use_container_width=True)
        
        # Spectral metrics
        st.markdown("#### Spectral Metrics")
        
        g1_spec = results['spectral']['group1']
        g2_spec = results['spectral']['group2']
        
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("G1 Dominant Period", f"{g1_spec['dominant_period']:.2f} h")
        with col2:
            st.metric("G1 Circadian Power", f"{g1_spec['circadian_fraction']*100:.1f}%")
        with col3:
            st.metric("G2 Dominant Period", f"{g2_spec['dominant_period']:.2f} h")
        with col4:
            st.metric("G2 Circadian Power", f"{g2_spec['circadian_fraction']*100:.1f}%")
        
        # Spectral entropy
        st.markdown("---")
        st.markdown("#### Spectral Entropy")
        
        st.markdown('''
        <div class="math-container">
            <div class="math-title">Spectral Entropy</div>
        ''', unsafe_allow_html=True)
        
        st.latex(r'''
        H = -\sum_{i} p_i \log(p_i), \quad p_i = \frac{S_{xx}(f_i)}{\sum_j S_{xx}(f_j)}
        ''')
        
        st.markdown('''
        <p style="margin-top: 0.5rem; color: #4B5563; font-size: 0.85rem;">
        Lower entropy indicates more concentrated spectral power (stronger rhythmicity).
        </p>
        </div>
        ''', unsafe_allow_html=True)
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.metric("G1 Spectral Entropy", f"{g1_spec['spectral_entropy']:.3f}")
        with col2:
            st.metric("G2 Spectral Entropy", f"{g2_spec['spectral_entropy']:.3f}")
    
    # =========================================================================
    # TAB 6: MACHINE LEARNING
    # =========================================================================
    with tab6:
        st.markdown('<div class="section-title">Machine Learning Analysis</div>', unsafe_allow_html=True)
        
        # PCA
        st.markdown("#### Principal Component Analysis")
        
        if 'pca' in ml_results:
            col1, col2 = st.columns([2, 1])
            
            with col1:
                fig_pca = create_pca_plot(ml_results)
                st.plotly_chart(fig_pca, use_container_width=True)
            
            with col2:
                st.markdown("**Explained Variance:**")
                
                var_ratio = ml_results['pca']['explained_variance_ratio']
                cum_var = ml_results['pca']['cumulative_variance']
                
                for i in range(min(5, len(var_ratio))):
                    st.progress(float(cum_var[i]), text=f"PC{i+1}:  {var_ratio[i]*100:.1f}% (Cum: {cum_var[i]*100:.1f}%)")
                
                n_95 = ml_results['pca']['n_components_95']
                st.info(f"**{n_95}** components explain 95% of variance")
        
        st.markdown("---")
        
        # Clustering
        st.markdown("#### K-Means Clustering")
        
        if 'clustering' in ml_results:
            col1, col2 = st.columns([2, 1])
            
            with col1:
                fig_cluster = create_clustering_plot(ml_results)
                st.plotly_chart(fig_cluster, use_container_width=True)
            
            with col2:
                st.markdown("**Clustering Metrics:**")
                
                metrics = ml_results['clustering']['metrics']
                
                st.metric("Silhouette Score", f"{metrics['silhouette']:.3f}",
                         help="Range [-1, 1].  Higher is better.")
                st.metric("Davies-Bouldin Index", f"{metrics['davies_bouldin']:.3f}",
                         help="Lower is better.")
                st.metric("Calinski-Harabasz", f"{metrics['calinski_harabasz']:.1f}",
                         help="Higher is better.")
                
                st.markdown("---")
                st.markdown("**Cluster Composition:**")
                
                for cluster, info in ml_results['clustering']['composition'].items():
                    purity = info['purity']
                    st.markdown(f"**{cluster}:** {info['total']} samples")
                    st.progress(purity, text=f"G1: {info['group1']} | G2: {info['group2']} | Purity:  {purity:.0%}")
    
    # =========================================================================
    # TAB 7: EXPORT
    # =========================================================================
    with tab7:
        st.markdown('<div class="section-title">Export Results</div>', unsafe_allow_html=True)
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("#### Raw Data")
            st.dataframe(df. head(20), use_container_width=True)
            
            csv_data = df.to_csv(index=False)
            st.download_button(
                label="📥 Download Raw Data (CSV)",
                data=csv_data,
                file_name=f"circadian_data_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                mime="text/csv",
                use_container_width=True
            )
        
        with col2:
            st.markdown("#### Analysis Summary")
            
            summary_rows = []
            
            # Basic info
            summary_rows.append({'Category': 'Data', 'Parameter': 'Total Samples', 'Value': str(metadata['n_total'])})
            summary_rows.append({'Category': 'Data', 'Parameter':  'Group 1 Samples', 'Value': str(metadata['n_g1'])})
            summary_rows.append({'Category': 'Data', 'Parameter': 'Group 2 Samples', 'Value': str(metadata['n_g2'])})
            summary_rows. append({'Category': 'Data', 'Parameter': 'Time Points', 'Value':  str(metadata['n_timepoints'])})
            summary_rows.append({'Category': 'Data', 'Parameter':  'Period (h)', 'Value': str(metadata['period'])})
            
            # Cosinor results
            if 'cosinor' in results: 
                g1_fit = results['cosinor']['group1']['mean_fit']
                g2_fit = results['cosinor']['group2']['mean_fit']
                
                summary_rows. append({'Category': 'Cosinor', 'Parameter':  'G1 Amplitude', 'Value':  f"{g1_fit. amplitude:.3f}"})
                summary_rows.append({'Category': 'Cosinor', 'Parameter': 'G1 Acrophase (h)', 'Value': f"{g1_fit.acrophase_hours:.2f}"})
                summary_rows.append({'Category': 'Cosinor', 'Parameter': 'G1 R²', 'Value':  f"{g1_fit.r_squared:.4f}"})
                summary_rows.append({'Category': 'Cosinor', 'Parameter': 'G1 P-value', 'Value': format_pvalue(g1_fit.p_value)})
                summary_rows. append({'Category': 'Cosinor', 'Parameter':  'G2 Amplitude', 'Value': f"{g2_fit.amplitude:.3f}"})
                summary_rows.append({'Category':  'Cosinor', 'Parameter': 'G2 Acrophase (h)', 'Value': f"{g2_fit.acrophase_hours:.2f}"})
                summary_rows. append({'Category': 'Cosinor', 'Parameter':  'G2 R²', 'Value': f"{g2_fit.r_squared:.4f}"})
                summary_rows.append({'Category': 'Cosinor', 'Parameter': 'G2 P-value', 'Value': format_pvalue(g2_fit.p_value)})
            
            # Circular statistics
            summary_rows.append({'Category': 'Circular', 'Parameter': 'G1 Mean Phase (h)', 'Value': f"{results['circular']['group1']['mean_phase_hours']:.2f}"})
            summary_rows.append({'Category': 'Circular', 'Parameter':  'G1 Concentration (R)', 'Value': f"{results['circular']['group1']['concentration_R']:.3f}"})
            summary_rows.append({'Category': 'Circular', 'Parameter':  'G2 Mean Phase (h)', 'Value': f"{results['circular']['group2']['mean_phase_hours']:.2f}"})
            summary_rows. append({'Category': 'Circular', 'Parameter': 'G2 Concentration (R)', 'Value': f"{results['circular']['group2']['concentration_R']:.3f}"})
            
            # Group comparison
            summary_rows.append({'Category': 'Comparison', 'Parameter': "Cohen's d", 'Value': f"{results['group_comparison']['effect_size']['cohens_d']:.3f}"})
            summary_rows. append({'Category': 'Comparison', 'Parameter': 'Effect Size', 'Value': results['group_comparison']['effect_size']['interpretation']})
            summary_rows.append({'Category': 'Comparison', 'Parameter': 'ANOVA F', 'Value': f"{results['group_comparison']['anova']['f_statistic']:.2f}"})
            summary_rows.append({'Category': 'Comparison', 'Parameter': 'ANOVA P', 'Value': format_pvalue(results['group_comparison']['anova']['p_value'])})
            
            summary_df = pd.DataFrame(summary_rows)
            st.dataframe(summary_df, use_container_width=True, hide_index=True)
            
            csv_summary = summary_df.to_csv(index=False)
            st.download_button(
                label="📥 Download Summary (CSV)",
                data=csv_summary,
                file_name=f"analysis_summary_{datetime. now().strftime('%Y%m%d_%H%M%S')}.csv",
                mime="text/csv",
                use_container_width=True
            )
        
        st.markdown("---")
        
        # Per-timepoint statistics
        st.markdown("#### Per-Timepoint Statistics")
        
        timepoint_data = {
            'Time (h)': metadata['time_hours'],
            'G1 Mean':  results['descriptive']['group1']['mean_profile'],
            'G1 SEM': results['descriptive']['group1']['sem_profile'],
            'G2 Mean': results['descriptive']['group2']['mean_profile'],
            'G2 SEM': results['descriptive']['group2']['sem_profile'],
            'T-statistic': results['group_comparison']['ttest_per_timepoint']['t_statistics'],
            'P-value': results['group_comparison']['ttest_per_timepoint']['p_values'],
            'Significant (BH)': results['group_comparison']['ttest_per_timepoint']['reject_bh']
        }
        
        timepoint_df = pd.DataFrame(timepoint_data)
        
        with st.expander("View Per-Timepoint Data"):
            st.dataframe(timepoint_df, use_container_width=True, hide_index=True)
        
        csv_timepoint = timepoint_df.to_csv(index=False)
        st.download_button(
            label="📥 Download Timepoint Statistics (CSV)",
            data=csv_timepoint,
            file_name=f"timepoint_stats_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
            mime="text/csv",
            use_container_width=True
        )

else:
    # Welcome page
    st.markdown('''
    <div class="alert alert-info">
        <strong>Welcome! </strong> Configure parameters in the sidebar and click <b>Run Analysis</b> to begin.
    </div>
    ''', unsafe_allow_html=True)
    
    # Feature cards
    st.markdown("### Features")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown('''
        <div class="card">
            <h4>🔬 Multiple Algorithms</h4>
            <p style="color: #4B5563; font-size: 0.9rem;">
                Cosinor regression, JTK_CYCLE, RAIN, and Lomb-Scargle periodogram for comprehensive rhythm detection.
            </p>
        </div>
        ''', unsafe_allow_html=True)
    
    with col2:
        st.markdown('''
        <div class="card">
            <h4>📊 Circular Statistics</h4>
            <p style="color: #4B5563; font-size: 0.9rem;">
                Rayleigh test, Watson-Williams test, and circular mean/variance for proper phase analysis.
            </p>
        </div>
        ''', unsafe_allow_html=True)
    
    with col3:
        st.markdown('''
        <div class="card">
            <h4>🤖 Machine Learning</h4>
            <p style="color: #4B5563; font-size: 0.9rem;">
                PCA dimensionality reduction and K-means clustering for pattern discovery.
            </p>
        </div>
        ''', unsafe_allow_html=True)
    
    st.markdown("---")
    
    # Mathematical overview
    st.markdown("### Mathematical Framework")
    
    st.markdown('''
    <div class="math-container">
        <div class="math-title">Cosinor Model</div>
    ''', unsafe_allow_html=True)
    
    st.latex(r'''
    y(t) = M + A \cos\left(\frac{2\pi t}{\tau} - \phi\right) + \varepsilon, \quad \varepsilon \sim \mathcal{N}(0, \sigma^2)
    ''')
    
    st.markdown('''
    <p style="margin-top: 1rem; color: #4B5563;">
    <b>M</b> (mesor): rhythm-adjusted mean &nbsp;|&nbsp;
    <b>A</b> (amplitude): peak-to-baseline magnitude &nbsp;|&nbsp;
    <b>τ</b> (period): cycle duration &nbsp;|&nbsp;
    <b>φ</b> (acrophase): peak timing
    </p>
    </div>
    ''', unsafe_allow_html=True)
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown('''
        <div class="math-container">
            <div class="math-title">Rayleigh Test</div>
        ''', unsafe_allow_html=True)
        
        st.latex(r'''
        R = \frac{1}{n}\sqrt{\left(\sum \cos\theta_i\right)^2 + \left(\sum \sin\theta_i\right)^2}
        ''')
        
        st.latex(r'''
        Z = nR^2, \quad P \approx e^{-Z}
        ''')
        
        st.markdown('</div>', unsafe_allow_html=True)
    
    with col2:
        st.markdown('''
        <div class="math-container">
            <div class="math-title">JTK_CYCLE</div>
        ''', unsafe_allow_html=True)
        
        st.latex(r'''
        \tau = \frac{n_c - n_d}{\binom{n}{2}}
        ''')
        
        st.markdown('''
        <p style="margin-top: 0.5rem; color: #4B5563; font-size: 0.85rem;">
        Where n<sub>c</sub> = concordant pairs, n<sub>d</sub> = discordant pairs
        </p>
        </div>
        ''', unsafe_allow_html=True)

# =============================================================================
# FOOTER
# =============================================================================
st.markdown('''
<div class="app-footer">
    <p><strong>Circadian Analysis Platform</strong></p>
    <p>Built with Streamlit • NumPy • SciPy • Plotly • scikit-learn</p>
    <p style="margin-top:  0.5rem; font-size: 0.75rem;">
        Cosinor • JTK_CYCLE • RAIN • Lomb-Scargle • Rayleigh • Watson-Williams
    </p>
</div>
''', unsafe_allow_html=True)
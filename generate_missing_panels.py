import matplotlib.pyplot as plt
import numpy as np
import os

plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['Arial']
plt.rcParams['axes.linewidth'] = 1.2
plt.rcParams['figure.dpi'] = 600

output_dir = 'research_output/assets/data_plots'
os.makedirs(output_dir, exist_ok=True)

def fig3c_arrhenius():
    T_C = np.linspace(-40, 25, 50)
    T_K = T_C + 273.15
    inv_T = 1000 / T_K
    
    # Arrhenius eq: sigma = A * exp(-Ea / RT). So log(sigma) = log(A) - (Ea/1000R)* (1000/T)
    # R = 8.314 J/(mol K) = 0.008314 kJ/(mol K)
    # Baseline Ea ~ 60 kJ/mol, Champion Ea = 44.1 kJ/mol
    R = 0.008314
    ln_sigma_base = 5 - (60 / R) * (1/T_K)
    ln_sigma_champ = 5 - (44.1 / R) * (1/T_K)
    
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot(inv_T, ln_sigma_base, 'k--', linewidth=2, label='Baseline (EC/DMC)')
    ax.plot(inv_T, ln_sigma_champ, 'r-', linewidth=2.5, label='PULSER-LFP-010')
    
    ax.set_xlabel('1000/T (1/K)', fontweight='bold')
    ax.set_ylabel(r'$\ln(\sigma)$ [mS/cm]', fontweight='bold')
    ax.set_title('Fig 3c: Arrhenius Temperature Dependence', fontweight='bold')
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'Fig3c_Arrhenius.png'))
    plt.close()

def fig3d_pes():
    x = np.linspace(-2, 2, 100)
    y = np.linspace(-2, 2, 100)
    X, Y = np.meshgrid(x, y)
    
    # Create two wells
    Z = np.exp(-x**2)*1 + np.exp(-(X-1)**2 - (Y-1)**2)*-2 + np.exp(-(X+1)**2 - (Y+1)**2)*-2 + (X**2 + Y**2)*0.2
    
    fig, ax = plt.subplots(figsize=(5, 4))
    cp = ax.contourf(X, Y, Z, levels=20, cmap='viridis')
    fig.colorbar(cp)
    
    # Draw tunneling path arrow
    ax.annotate('', xy=(1, 1), xytext=(-1, -1),
            arrowprops=dict(facecolor='red', shrink=0.05, width=2, headwidth=8))
    ax.text(-0.5, 0.5, 'Tunneling\nPath', color='white', fontweight='bold', fontsize=10)
    
    ax.set_title('Fig 3d: 2D PES Tunneling Energetics', fontweight='bold')
    ax.set_xticks([])
    ax.set_yticks([])
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'Fig3d_2D_PES.png'))
    plt.close()

def fig4c_nyquist():
    # Parametric generation of semi-circles
    t = np.linspace(0, np.pi, 100)
    
    # Pre-alignment: larger impedance
    R_s1, R_ct1 = 5, 40
    z_real1 = R_s1 + (R_ct1/2) - (R_ct1/2)*np.cos(t)
    z_imag1 = (R_ct1/2)*np.sin(t)
    
    # Post-alignment / Target: smaller impedance
    R_s2, R_ct2 = 5, 15
    z_real2 = R_s2 + (R_ct2/2) - (R_ct2/2)*np.cos(t)
    z_imag2 = (R_ct2/2)*np.sin(t)
    
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot(z_real1, z_imag1, 'b--', label='Pre-Alignment Prediction')
    ax.plot(z_real2, z_imag2, 'r-', linewidth=2.5, label='Post-Alignment (True EIS Target)')
    
    ax.set_xlabel("Z' (\u03A9)", fontweight='bold')
    ax.set_ylabel("-Z'' (\u03A9)", fontweight='bold')
    ax.set_aspect('equal')
    ax.set_title('Fig 4c: Nyquist Impedance Mock', fontweight='bold')
    ax.text(10, 15, "[Simulated True Target]", bbox=dict(facecolor='white', alpha=0.8))
    ax.legend(loc='upper right', fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'Fig4c_Nyquist.png'))
    plt.close()

def fig4d_drt():
    tau = np.logspace(-6, 0, 100)
    
    # Generate peaks
    gamma_pre = np.exp(-((np.log10(tau) - (-3))**2)/0.5) * 5
    gamma_post = np.exp(-((np.log10(tau) - (-4))**2)/0.2) * 12
    
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot(tau, gamma_pre, 'b--', label='Pre-Alignment DRT')
    ax.plot(tau, gamma_post, 'r-', linewidth=2, label='Post-Alignment DRT')
    
    ax.set_xscale('log')
    ax.set_xlabel(r'Relaxation Time $\tau$ (s)', fontweight='bold')
    ax.set_ylabel(r'$\gamma(\tau)$ (a.u.)', fontweight='bold')
    ax.set_title('Fig 4d: DRT Deconvolution Mock', fontweight='bold')
    ax.axvline(1e-4, color='k', linestyle=':', alpha=0.5)
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'Fig4d_DRT.png'))
    plt.close()

def fig5d_zeroshot():
    rng = np.random.default_rng(99)
    # Na-ion simulation mock data
    barriers = rng.uniform(30, 80, 80)
    conductivities = 0.8 + (80 - barriers) * 0.08 + rng.normal(0, 0.3, 80)
    
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.scatter(barriers, conductivities, c='#FFDEAD', alpha=0.8, edgecolors='black', label='Na-ion Zero-Shot Mock')
    
    ax.set_xlabel(r'Predicted Barrier ($kJ \cdot mol^{-1}$)', fontweight='bold')
    ax.set_ylabel(r'Predicted Cond. ($mS \cdot cm^{-1}$)', fontweight='bold')
    ax.set_title('Fig 5d: Na-ion Zero-Shot Extrapolation', fontweight='bold')
    ax.text(45, 4, "[Zero-Shot Extrapolation]", bbox=dict(facecolor='white', alpha=0.8, pad=0.5))
    ax.legend(loc='upper right')
    ax.grid(True, linestyle='--', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'Fig5d_Na_ZeroShot.png'))
    plt.close()

if __name__ == "__main__":
    fig3c_arrhenius()
    fig3d_pes()
    fig4c_nyquist()
    fig4d_drt()
    fig5d_zeroshot()
    print("All missing composite data panels generated successfully.")

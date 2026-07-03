import sys, os
sys.path.insert(0, os.path.dirname(__file__))   # para importar el .so local
import numpy as np
import matplotlib.pyplot as plt
import mc_cpp

S0, K, r, sigma, T, typ = 100.0, 100.0, 0.05, 0.20, 1.0, +1
seed = 2024
bs = mc_cpp.bs_call(S0, K, r, sigma, T)
print(f"Precio Black-Scholes de referencia: {bs:.4f}\n")

# --- 1. Reduccion de varianza (mismo presupuesto ~1e6 evaluaciones) ---
N = 1_000_000
p_plain, se_plain = mc_cpp.price_plain(S0, K, r, sigma, T, typ, N, seed)
p_anti,  se_anti  = mc_cpp.price_antithetic(S0, K, r, sigma, T, typ, N // 2, seed)
p_ctrl,  se_ctrl  = mc_cpp.price_control(S0, K, r, sigma, T, typ, N, seed)

print("Reduccion de varianza:")
print(f"  {'Metodo':<18}{'Precio':>10}{'Error est.':>14}{'Reduccion':>12}")
for name, p, se in [("Plain MC", p_plain, se_plain),
                    ("Antithetic", p_anti, se_anti),
                    ("Control variate", p_ctrl, se_ctrl)]:
    factor = (se_plain / se) ** 2 if se > 0 else float('nan')
    print(f"  {name:<18}{p:>10.4f}{se:>14.5f}{factor:>10.1f}x")
print()

# --- 2. Estudio de convergencia ---
Ns = np.unique(np.logspace(2, 6.3, 15).astype(int))
ses = []
for n in Ns:
    _, se = mc_cpp.price_plain(S0, K, r, sigma, T, typ, int(n), seed)
    ses.append(se)
ses = np.array(ses)

slope, _ = np.polyfit(np.log(Ns), np.log(ses), 1)
print(f"Pendiente del error estandar en log-log: {slope:.3f}  (teorico: -0.5)")

plt.figure(figsize=(7, 5))
plt.loglog(Ns, ses, 'o-', label=f'Error estandar MC (pendiente {slope:.2f})')
plt.loglog(Ns, ses[0] * (Ns / Ns[0]) ** -0.5, '--', label='Referencia 1/sqrt(N)')
plt.xlabel('Numero de trayectorias N'); plt.ylabel('Error estandar')
plt.title('Convergencia de Monte Carlo'); plt.legend()
plt.grid(True, which='both', alpha=0.3)
out = os.path.join(os.path.dirname(__file__), '..', 'report', 'convergencia.png')
plt.savefig(out, dpi=150, bbox_inches='tight')
print("Grafica guardada en report/convergencia.png")
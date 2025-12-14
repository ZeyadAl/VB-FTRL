import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import torch
import time
from scipy.optimize import minimize

# ========== Helper Functions ==========

def project_simplex(v):
    v = np.asarray(v, dtype=float)
    if np.all(v == 0):
        return np.ones_like(v) / len(v)
    u = np.sort(v)[::-1]
    cssv = np.cumsum(u)
    rho = np.nonzero(u * np.arange(1, len(v) + 1) > (cssv - 1))[0][-1]
    theta = (cssv[rho] - 1) / (rho + 1.0)
    w = np.maximum(v - theta, 0)
    return w

def best_crp(X, iters=50000, eta=0.1):
    T, d = X.shape
    b = np.full(d, 1.0 / d)
    i = 0
    while True:
        i += 1
        vals = X @ b
        vals = np.maximum(vals, 1e-12)
        grad = (X / vals[:, None]).sum(axis=0)
        b_new = project_simplex(b + eta * grad / T)
        if np.linalg.norm(b_new - b) < 1e-8 or i > iters:
            break
        b = b_new
    print(f"Best CRP converged in {i} iterations")
    return b

# ========== GPU-based Uniform Simplex Sampling ==========

def uniform_simplex_sample_gpu(m, N, device='cuda'):
    samples = -torch.log(torch.rand(N, m, device=device) + 1e-10)
    return samples / samples.sum(dim=1, keepdim=True)

# ========== Universal Portfolio Algorithms ==========

def universal_portfolio_prior(X, N=2000, alpha=1.0, seed=0):
    np.random.seed(seed)
    T, m = X.shape
    alpha_vec = np.full(m, alpha) if np.isscalar(alpha) else np.array(alpha)
    B = np.random.dirichlet(alpha_vec, size=N)

    W = np.ones(N)
    b_hat = np.ones(m) / m
    B_hist = [b_hat.copy()]
    S_hat = [1.0]

    for t in range(T):
        x = X[t]
        S_hat.append(S_hat[-1] * (b_hat @ x))
        W *= B @ x
        weights = W / W.sum()
        b_hat = weights @ B
        B_hist.append(b_hat.copy())

    return np.array(B_hist), np.array(S_hat)

def universal_portfolio_uniform_gpu(X, N=100000, seed=0, device='cuda', use_log_space=True, check_interval=100):
    torch.manual_seed(seed)
    np.random.seed(seed)
    
    if isinstance(X, np.ndarray):
        X_torch = torch.from_numpy(X).float().to(device)
    else:
        X_torch = X.float().to(device)
    
    T, m = X_torch.shape
    
    # Uniform sampling from simplex
    B = uniform_simplex_sample_gpu(m, N, device=device)
    
    if use_log_space:
        log_W = torch.zeros(N, device=device)
        log_S_hat = 0.0
    else:
        W = torch.ones(N, device=device)
    
    b_hat = torch.ones(m, device=device) / m
    
    B_hist = [b_hat.cpu().numpy().copy()]
    S_hat = [1.0]
    
    for t in range(T):
        x = X_torch[t]
        
        if use_log_space:
            returns = B @ x
            if torch.any(returns <= 0):
                returns = torch.clamp(returns, min=1e-10)
            
            log_returns = torch.log(returns)
            log_W += log_returns
            
            log_W_shifted = log_W - log_W.max()
            weights_unnorm = torch.exp(log_W_shifted)
            weights = weights_unnorm / weights_unnorm.sum()
            
            b_hat = weights @ B
            
            universal_return = b_hat @ x
            if universal_return <= 0:
                universal_return = max(universal_return, 1e-10)
            
            log_S_hat += torch.log(universal_return).item()
            S_hat.append(np.exp(log_S_hat))
        else:
            S_hat.append(S_hat[-1] * (b_hat @ x).item())
            W *= B @ x
            weights = W / W.sum()
            b_hat = weights @ B
        
        B_hist.append(b_hat.cpu().numpy().copy())
        
        if (t + 1) % check_interval == 0 or t == T - 1:
            if use_log_space:
                print(f"  UP-Uniform t={t+1}/{T}: S={np.exp(log_S_hat):.2e}")
    
    return np.array(B_hist), np.array(S_hat)

def simple_crp_average_gpu(X, N=100000, seed=0, device='cuda', use_log_space=True, check_interval=100):
    if seed is not None:
        torch.manual_seed(seed)
        np.random.seed(seed)
    
    if isinstance(X, np.ndarray):
        X_torch = torch.from_numpy(X).float().to(device)
    else:
        X_torch = X.float().to(device)
    
    T, m = X_torch.shape
    
    B = uniform_simplex_sample_gpu(m, N, device=device)
    
    if use_log_space:
        log_W = torch.zeros(N, device=device)
    else:
        W = torch.ones(N, device=device)
    
    for t in range(T):
        x = X_torch[t]
        
        if use_log_space:
            returns = B @ x
            if torch.any(returns <= 0):
                returns = torch.clamp(returns, min=1e-10)
            log_returns = torch.log(returns)
            log_W += log_returns
        else:
            W *= B @ x
        
        if (t + 1) % check_interval == 0 or t == T - 1:
            if use_log_space:
                print(f"  CRP-Average t={t+1}/{T}: avg_log_W={log_W.mean().item():.2f}")
    
    if use_log_space:
        log_W_shifted = log_W - log_W.max()
        avg_wealth = (torch.exp(log_W_shifted).mean() * torch.exp(log_W.max())).item()
    else:
        avg_wealth = W.mean().item()
    
    return avg_wealth

# ========== Online Newton Step ==========

def online_newton_step(W, c=0.7, C=1.3, lam=1.0):
    T, d = W.shape
    beta = c / (4 * C)
    
    G, X = [], []
    portfolios = np.zeros((T, d))
    wealth = np.zeros(T)
    cumulative = 1.0
    
    for t in range(T):
        def obj(x):
            f = 0.5 * lam * np.dot(x, x)
            for g, xi in zip(G, X):
                f += np.dot(g, x) + 0.5 * beta * np.dot(g, x - xi) ** 2
            return f
        
        x0 = X[-1] if X else np.ones(d) / d
        res = minimize(obj, x0, method='SLSQP',
                       bounds=[(0, None)] * d,
                       constraints={'type': 'eq', 'fun': lambda x: np.sum(x) - 1})
        x_t = project_simplex(res.x)
        portfolios[t] = x_t
        
        ret = np.dot(W[t], x_t)
        cumulative *= ret
        wealth[t] = cumulative
        G.append(-W[t] / ret)
        X.append(x_t) 

    return portfolios, wealth

# ========== VB-FTRL Implementation ==========

def vb_ftrl(X, lambda_reg=16.0, mu=7.0, max_newton_iters=72, tol=1e-8):

    T, m = X.shape
    w = np.ones(m) / m
    B_hist = [w.copy()]
    S_hat = [1.0]
    
    A = np.vstack([np.eye(m-1), -np.ones(m-1)])
    
    for t in range(T):
        x = X[t]
        S_hat.append(S_hat[-1] * (w @ x))
        
        grad_L = np.zeros(m)
        H_L = np.zeros((m, m))
        
        for tau in range(t + 1):
            x_tau = X[tau]
            denom = w @ x_tau
            if denom < 1e-12:
                denom = 1e-12
            
            grad_L += -x_tau / denom
            H_L += np.outer(x_tau, x_tau) / (denom ** 2)
        
        for i in range(m):
            if w[i] < 1e-12:
                w[i] = 1e-12
            grad_L[i] += lambda_reg / w[i]
            H_L[i, i] += lambda_reg / (w[i] ** 2)
        
        H_L_transformed = A.T @ H_L @ A
        
        try:
            H_L_transformed_inv = np.linalg.inv(H_L_transformed)
        except np.linalg.LinAlgError:
            print("Psudo-inverse Used!")
            H_L_transformed_inv = np.linalg.pinv(H_L_transformed)
        
        grad_V = np.zeros(m)
        for tau in range(t + 1):
            x_tau = X[tau]
            denom = w @ x_tau
            if denom < 1e-12:
                denom = 1e-12
            
            v_tau = A.T @ x_tau
            pi_tau = v_tau.T @ H_L_transformed_inv @ v_tau
            
            grad_V += pi_tau * (-x_tau / denom)
        
        for i in range(m):
            grad_V[i] += 0
        
        Q_t = np.zeros((m, m))
        for tau in range(t + 1):
            x_tau = X[tau]
            denom = w @ x_tau
            if denom < 1e-12:
                denom = 1e-12
            
            v_tau = A.T @ x_tau
            pi_tau = v_tau.T @ H_L_transformed_inv @ v_tau
            
            Q_t += pi_tau * np.outer(x_tau, x_tau) / (denom ** 2)
        
        grad_P = grad_L + mu * grad_V
        H_P = H_L + 3 * mu * Q_t
        
        w_new = w.copy()
        for newton_iter in range(max_newton_iters):
            try:
                H_P_inv = np.linalg.inv(H_P)
                delta = -H_P_inv @ grad_P
                
                w_new = w + delta
                
                if np.linalg.norm(w_new - w) < tol:
                    break
                
                w = w_new
                
                grad_L = np.zeros(m)
                H_L = np.zeros((m, m))
                
                for tau in range(t + 1):
                    x_tau = X[tau]
                    denom = w @ x_tau
                    if denom < 1e-12:
                        denom = 1e-12
                    grad_L += -x_tau / denom
                    H_L += np.outer(x_tau, x_tau) / (denom ** 2)
                
                for i in range(m):
                    if w[i] < 1e-12:
                        w[i] = 1e-12
                    grad_L[i] += lambda_reg / w[i]
                    H_L[i, i] += lambda_reg / (w[i] ** 2)
                
                H_L_transformed = A.T @ H_L @ A
                try:
                    H_L_transformed_inv = np.linalg.inv(H_L_transformed)
                except np.linalg.LinAlgError:
                    H_L_transformed_inv = np.linalg.pinv(H_L_transformed)
                
                grad_V = np.zeros(m)
                Q_t = np.zeros((m, m))
                
                for tau in range(t + 1):
                    x_tau = X[tau]
                    denom = w @ x_tau
                    if denom < 1e-12:
                        denom = 1e-12
                    
                    v_tau = A.T @ x_tau
                    pi_tau = v_tau.T @ H_L_transformed_inv @ v_tau
                    
                    grad_V += pi_tau * (-x_tau / denom)
                    Q_t += pi_tau * np.outer(x_tau, x_tau) / (denom ** 2)
                
                grad_P = grad_L + mu * grad_V
                H_P = H_L + 3 * mu * Q_t
                
            except np.linalg.LinAlgError:
                print(f"  Warning: Singular matrix at t={t}, using previous portfolio")
                break
        
        w = w_new
        B_hist.append(w.copy())
    
    return np.array(B_hist), np.array(S_hat)

# ========== Main Comparison Function ==========

def run_portfolio_comparison(data_file='data.csv', sample_sizes=[100, 1000, 10000]):
    print("=" * 80)
    print("COMPREHENSIVE PORTFOLIO SELECTION COMPARISON")
    print("=" * 80)
    
    # Load data
    print(f"\nLoading data from {data_file}...")
    try:
        df = pd.read_csv(data_file)
        X = df.iloc[:, 1:].to_numpy(dtype=float)
    except:
        data = np.loadtxt(data_file, delimiter=',', skiprows=1)
        X = data[:, 1:]
    
    T, m = X.shape
    print(f"Data shape: {X.shape} ({T} time periods, {m} assets)")
    print(f"Data range: [{X.min():.6f}, {X.max():.6f}]")
    
    times = np.arange(T + 1)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Device: {device}\n")
    
    results = {}
    
    # 1. Best CRP (hindsight optimal)
    print("=" * 80)
    print("1. Computing Best CRP (hindsight optimal)...")
    print("=" * 80)
    start_time = time.time()
    b_star = best_crp(X)
    S_best = [1.0]
    for t in range(T):
        S_best.append(S_best[-1] * (X[t] @ b_star))
    S_best = np.array(S_best)
    results['Best CRP'] = {'wealth': S_best, 'time': time.time() - start_time}
    print(f"Best CRP Wealth: {S_best[-1]:.6e}")
    print(f"Time: {results['Best CRP']['time']:.4f}s\n")
    
    # 4. Online Newton Step
    print("=" * 80)
    print("4. Online Newton Step...")
    print("=" * 80)
    start_time = time.time()
    B_ons, S_ons = online_newton_step(X)
    results['ONS'] = {'wealth': S_ons, 'time': time.time() - start_time}
    print(f"Final Wealth: {S_ons[-1]:.6e}")
    print(f"Time: {results['ONS']['time']:.4f}s\n")
    
    # 5. VB-FTRL
    print("=" * 80)
    print("5. VB-FTRL (Volumetric-Barrier FTRL)...")
    print("=" * 80)
    start_time = time.time()
    B_vb, S_vb = vb_ftrl(X, lambda_reg=560.0, mu=2.0)
    results['VB-FTRL'] = {'wealth': S_vb, 'time': time.time() - start_time}
    print(f"Final Wealth: {S_vb[-1]:.6e}")
    print(f"Time: {results['VB-FTRL']['time']:.4f}s\n")
    
    # 6. GPU-based algorithms with varying sample sizes
    if device == 'cuda':
        for N in sample_sizes:
            print("=" * 80)
            print(f"6. Universal Portfolio - Uniform prior (GPU, N={N:,})...")
            print("=" * 80)
            start_time = time.time()
            try:
                _, S_up_gpu = universal_portfolio_uniform_gpu(X, N=N, seed=42, device=device)
                results[f'UP-Uniform-GPU-{N}'] = {'wealth': S_up_gpu, 'time': time.time() - start_time}
                print(f"Final Wealth: {S_up_gpu[-1]:.6e}")
                print(f"Time: {results[f'UP-Uniform-GPU-{N}']['time']:.4f}s\n")
            except Exception as e:
                print(f"Error: {e}\n")
        
        # 7. CRP Average (GPU)
        for N in sample_sizes:
            print("=" * 80)
            print(f"7. CRP Average (GPU, N={N:,})...")
            print("=" * 80)
            start_time = time.time()
            try:
                final_wealth = simple_crp_average_gpu(X, N=N, seed=42, device=device)
                # Create wealth trajectory (approximation)
                S_crp_avg = np.linspace(1.0, final_wealth, T + 1)
                results[f'CRP-Avg-GPU-{N}'] = {'wealth': S_crp_avg, 'time': time.time() - start_time}
                print(f"Final Wealth: {final_wealth:.6e}")
                print(f"Time: {results[f'CRP-Avg-GPU-{N}']['time']:.4f}s\n")
            except Exception as e:
                print(f"Error: {e}\n")
    
    # ========== Plotting ==========
    print("=" * 80)
    print("GENERATING PLOTS")
    print("=" * 80)
    
    # Plot 1: Wealth over time
    plt.figure(figsize=(14, 8))
    colors = plt.cm.tab10(np.linspace(0, 1, len(results)))
    
    for idx, (name, data) in enumerate(results.items()):
        plt.plot(times, data['wealth'], label=name, linewidth=2, color=colors[idx])
    
    plt.xlabel("Time Step", fontsize=12)
    plt.ylabel("Wealth", fontsize=12)
    plt.title("Wealth Over Time - Portfolio Selection Algorithms", fontsize=14, fontweight='bold')
    plt.legend(loc='best', fontsize=9)
    plt.grid(True, alpha=0.3)
    plt.yscale('log')
    plt.tight_layout()
    plt.savefig('wealth_comparison.png', dpi=300, bbox_inches='tight')
    print("✓ Saved: wealth_comparison.png")
    plt.close()
    
    # Plot 2: Regret over time
    plt.figure(figsize=(14, 8))
    
    for idx, (name, data) in enumerate(results.items()):
        if name != 'Best CRP':
            regret = np.log(S_best) - np.log(data['wealth'])
            plt.plot(times, regret, label=name, linewidth=2, color=colors[idx])
    
    plt.xlabel("Time Step", fontsize=12)
    plt.ylabel("Regret (log S_best - log S_strategy)", fontsize=12)
    plt.title("Regret vs Best CRP Over Time", fontsize=14, fontweight='bold')
    plt.legend(loc='best', fontsize=9)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('regret_comparison.png', dpi=300, bbox_inches='tight')
    print("✓ Saved: regret_comparison.png")
    plt.close()
    
    # Summary table
    print("\n" + "=" * 80)
    print("SUMMARY")
    print("=" * 80)
    print(f"{'Algorithm':<30} {'Final Wealth':<20} {'Time (s)':<15}")
    print("-" * 80)
    for name, data in results.items():
        print(f"{name:<30} {data['wealth'][-1]:<20.6e} {data['time']:<15.4f}")
    print("=" * 80)
    
    print("\n✓ All plots saved successfully!")
    print("  - wealth_comparison.png")
    print("  - regret_comparison.png")
    
    return results

# ========== Run ==========
if __name__ == "__main__":
    import sys
    
    data_file = 'data.csv' if len(sys.argv) < 2 else sys.argv[1]
    
    # Adjust sample sizes based on available memory
    sample_sizes = [100, 10000000]
    
    try:
        results = run_portfolio_comparison(data_file, sample_sizes)
    except FileNotFoundError:
        print(f"ERROR: Could not find '{data_file}'")
        print(f"Please ensure the file exists in the current directory.")
    except Exception as e:
        print(f"FATAL ERROR: {e}")
        import traceback
        traceback.print_exc()

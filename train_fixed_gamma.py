import os
import numpy as np
import torch
from naca0012_pinn import PsiNet, build_batch, compute_losses, to_tensor, device


def train_fixed_gamma(alpha_deg, iters=5000, lr=1e-3, verbose_every=500):
    alpha = np.deg2rad(alpha_deg)
    psi_net = PsiNet(in_dim=2).to(device)
    # theoretical thin-airfoil Cl and Gamma (Uinf=c=1 => Gamma = Cl/2)
    cl_thin = 2 * np.pi * np.sin(alpha)
    gamma_val = cl_thin / 2.0
    gamma = torch.tensor([gamma_val], dtype=torch.float32, device=device)

    weights = {"pde": 1.0, "surface": 20.0, "far": 5.0, "kutta": 10.0}
    opt = torch.optim.Adam(psi_net.parameters(), lr=lr)

    for it in range(iters):
        batch = build_batch(alpha, parametric=False)
        opt.zero_grad()
        loss, parts, gamma_s = compute_losses(psi_net, gamma, batch, False, weights)
        loss.backward()
        opt.step()
        if verbose_every and (it % verbose_every == 0 or it == iters - 1):
            cl_pinn = 2 * gamma.item()
            print(f"[alpha={alpha_deg:5.1f} deg] it={it:5d} loss={loss.item():.3e} parts={parts} Cl_pinn={cl_pinn:+.4f} Cl_thin={cl_thin:+.4f}")

    # save model
    os.makedirs('models', exist_ok=True)
    out = {'psi_state': psi_net.state_dict(), 'gamma': gamma.cpu().numpy(), 'alpha_deg': alpha_deg}
    torch.save(out, os.path.join('models', f'psi_fixed_gamma_{int(alpha_deg)}deg.pth'))
    print('Saved model to', os.path.join('models', f'psi_fixed_gamma_{int(alpha_deg)}deg.pth'))
    return psi_net, gamma


if __name__ == '__main__':
    train_fixed_gamma(5.0, iters=5000, verbose_every=500)

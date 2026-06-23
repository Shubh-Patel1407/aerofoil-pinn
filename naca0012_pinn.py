"""
Physics-Informed Neural Network for inviscid 2D flow around a NACA 0012 airfoil.

Formulation
-----------
We solve for the stream function psi(x,y) instead of the velocity potential.
Reason: for a lifting airfoil the flow has circulation Gamma. In a multiply
connected domain (exterior of the airfoil) the velocity *potential* is then
multi-valued (it jumps by Gamma every loop around the body), which is awkward
to enforce with a single-valued network. The stream function stays single
valued even with circulation, so it's the natural PINN target here.

    u = d(psi)/dy ,  v = -d(psi)/dx        (incompressibility built in)
    irrotational  =>  laplacian(psi) = 0   (this is the PDE we enforce)

Ansatz (this is the key physics-informed trick):

    psi_total = psi_uniform_flow  +  psi_point_vortex(Gamma)  +  psi_NN(correction)

  * psi_uniform_flow : exact solution far away, known analytically
  * psi_point_vortex : carries the circulation Gamma (one trainable scalar,
                        or a small network of alpha for the parametric model)
  * psi_NN           : a small MLP that bends the flow to satisfy the actual
                        no-penetration condition on the *real* NACA 0012
                        surface (the vortex+uniform flow alone only satisfies
                        it for a circular cylinder)

Boundary conditions enforced as soft losses:
  1) PDE residual : laplacian(psi_total) = 0 at interior collocation points
  2) Surface BC   : psi_total = const on the airfoil surface (it's a streamline)
  3) Far-field BC : velocity -> freestream far from the airfoil
  4) Kutta cond.  : velocity magnitude matches on the upper/lower surface
                     just before the trailing edge (no infinite velocity,
                     smooth shedding) -- this is what actually pins down Gamma

Validation: Kutta-Joukowski gives Cl = 2*Gamma/(Uinf*c). Thin-airfoil theory
predicts Cl = 2*pi*sin(alpha). We check the trained Gamma reproduces that.
"""

import numpy as np
import torch
import torch.nn as nn

torch.manual_seed(0)
np.random.seed(0)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

C = 1.0          # chord
UINF = 1.0       # freestream speed
VORTEX_X = 0.25  # quarter-chord, where the lumped circulation is placed


# ---------------------------------------------------------------------------
# 1. Geometry
# ---------------------------------------------------------------------------
def naca0012_half_thickness(x, c=C, t=0.12):
    """Half-thickness y(x) of a NACA0012, closed exactly at the TE."""
    xc = x / c
    return 5 * t * c * (0.2969 * np.sqrt(xc) - 0.1260 * xc - 0.3516 * xc**2
                         + 0.2843 * xc**3 - 0.1036 * xc**4)


def surface_points(n=160, c=C):
    """Cosine-spaced points on upper+lower surface (clusters near LE/TE)."""
    beta = np.linspace(0, np.pi, n)
    x = c / 2 * (1 - np.cos(beta))
    x = np.clip(x, 1e-6, c)  # avoid sqrt(0) derivative blowup at x=0
    yt = naca0012_half_thickness(x, c)
    xs = np.concatenate([x, x])
    ys = np.concatenate([yt, -yt])
    return xs, ys


def is_inside_airfoil(x, y, c=C):
    x = np.clip(x, 0, c)
    yt = naca0012_half_thickness(np.maximum(x, 1e-6), c)
    return (x >= 0) & (x <= c) & (np.abs(y) <= yt)


def sample_domain_points(n, c=C, r_far=20.0):
    """Random points in a big disc around the airfoil, excluding its interior."""
    pts = []
    while len(pts) < n:
        ang = np.random.uniform(0, 2 * np.pi, n)
        rad = np.sqrt(np.random.uniform(0, 1, n)) * r_far  # uniform-in-area
        x = c / 2 + rad * np.cos(ang)
        y = rad * np.sin(ang)
        mask = ~is_inside_airfoil(x, y, c)
        pts.extend(np.stack([x[mask], y[mask]], axis=1).tolist())
    pts = np.array(pts[:n])
    return pts[:, 0], pts[:, 1]


def sample_far_boundary(n, c=C, r_far=20.0):
    ang = np.random.uniform(0, 2 * np.pi, n)
    x = c / 2 + r_far * np.cos(ang)
    y = r_far * np.sin(ang)
    return x, y


# ---------------------------------------------------------------------------
# 2. Network
# ---------------------------------------------------------------------------
class PsiNet(nn.Module):
    """MLP correction to the stream function. Input (x, y[, alpha])."""
    def __init__(self, in_dim=2, hidden=64, n_layers=5):
        super().__init__()
        dims = [in_dim] + [hidden] * n_layers + [1]
        layers = []
        for i in range(len(dims) - 1):
            layers.append(nn.Linear(dims[i], dims[i + 1]))
            if i < len(dims) -2:
                layers.append(nn.Tanh())
        self.net = nn.Sequential(*layers)

    def forward(self, *args):
        return self.net(torch.cat(args, dim=1))


class GammaNet(nn.Module):
    """Maps alpha (radians) -> circulation strength Gamma. Used in the
    parametric model. For the single-alpha model, use a plain nn.Parameter
    scalar instead (see train_single_alpha)."""
    def __init__(self, hidden=32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(1, hidden), nn.Tanh(),
            nn.Linear(hidden, hidden), nn.Tanh(),
            nn.Linear(hidden, 1),
        )

    def forward(self, alpha):
        return self.net(alpha)


# ---------------------------------------------------------------------------
# 3. Stream function assembly + derivatives
# ---------------------------------------------------------------------------
def stream_function(psi_net, gamma_param, x, y, alpha, parametric):
    """Returns (psi_total, gamma) with x,y,alpha as leaf tensors
    (requires_grad=True) so we can autograd through them."""
    psi_uniform = UINF * (y * torch.cos(alpha) - x * torch.sin(alpha))

    r = torch.sqrt((x - VORTEX_X) ** 2 + y ** 2 + 1e-8)

    if parametric:
        gamma = gamma_param(alpha)            # GammaNet(alpha) -> (N,1)
        psi_corr = psi_net(x, y, alpha)
    else:
        gamma = gamma_param.expand(r.shape[0], 1)  # nn.Parameter, shape (1,)
        psi_corr = psi_net(x, y)

    psi_vortex = (gamma / (2 * np.pi)) * torch.log(r)
    psi_total = psi_uniform + psi_vortex + psi_corr
    return psi_total, gamma


def velocity_from_psi(psi, x, y):
    grad_x = torch.autograd.grad(psi, x, grad_outputs=torch.ones_like(psi),
                                  create_graph=True, retain_graph=True)[0]
    grad_y = torch.autograd.grad(psi, y, grad_outputs=torch.ones_like(psi),
                                  create_graph=True, retain_graph=True)[0]
    u, v = grad_y, -grad_x
    return u, v, grad_x, grad_y


def laplacian_from_psi(x, y, grad_x, grad_y):
    psi_xx = torch.autograd.grad(grad_x, x, grad_outputs=torch.ones_like(grad_x),
                                  create_graph=True, retain_graph=True)[0]
    psi_yy = torch.autograd.grad(grad_y, y, grad_outputs=torch.ones_like(grad_y),
                                  create_graph=True, retain_graph=True)[0]
    return psi_xx + psi_yy


# ---------------------------------------------------------------------------
# 4. Loss computation
# ---------------------------------------------------------------------------
def to_tensor(arr, requires_grad=True):
    t = torch.tensor(np.asarray(arr), dtype=torch.float32, device=device).reshape(-1, 1)
    t.requires_grad_(requires_grad)
    return t


def compute_losses(psi_net, gamma_param, batch, parametric, weights):
    (xd, yd, ad, xs, ys, as_, xf, yf, af,
     xte_u, yte_u, xte_l, yte_l, ate) = batch

    # ---- PDE residual in the domain ----
    psi_d, _ = stream_function(psi_net, gamma_param, xd, yd, ad, parametric)
    _, _, gx, gy = velocity_from_psi(psi_d, xd, yd)
    lap = laplacian_from_psi(xd, yd, gx, gy)
    loss_pde = (lap ** 2).mean()

    # ---- surface: psi_total = const (use the batch's own mean as the const) ----
    psi_s, gamma_s = stream_function(psi_net, gamma_param, xs, ys, as_, parametric)
    loss_surface = (psi_s - psi_s.mean()).pow(2).mean()

    # ---- far field: velocity -> freestream ----
    psi_f, _ = stream_function(psi_net, gamma_param, xf, yf, af, parametric)
    u_f, v_f, _, _ = velocity_from_psi(psi_f, xf, yf)
    u_target = UINF * torch.cos(af)
    v_target = UINF * torch.sin(af)
    loss_far = ((u_f - u_target) ** 2 + (v_f - v_target) ** 2).mean()

    # ---- Kutta condition: |V| matches just above/below the TE ----
    psi_u, _ = stream_function(psi_net, gamma_param, xte_u, yte_u, ate, parametric)
    psi_l, _ = stream_function(psi_net, gamma_param, xte_l, yte_l, ate, parametric)
    u_u, v_u, _, _ = velocity_from_psi(psi_u, xte_u, yte_u)
    u_l, v_l, _, _ = velocity_from_psi(psi_l, xte_l, yte_l)
    speed_u = torch.sqrt(u_u ** 2 + v_u ** 2 + 1e-8)
    speed_l = torch.sqrt(u_l ** 2 + v_l ** 2 + 1e-8)
    loss_kutta = (speed_u - speed_l).pow(2).mean()

    total = (weights["pde"] * loss_pde + weights["surface"] * loss_surface
             + weights["far"] * loss_far + weights["kutta"] * loss_kutta)
    parts = {"pde": loss_pde.item(), "surface": loss_surface.item(),
             "far": loss_far.item(), "kutta": loss_kutta.item()}
    return total, parts, gamma_s


# ---------------------------------------------------------------------------
# 5. Batch builder
# ---------------------------------------------------------------------------
def build_batch(alpha_value_or_range, n_domain=2000, n_surface=160,
                 n_far=400, parametric=False):
    xd, yd = sample_domain_points(n_domain)
    xs, ys = surface_points(n_surface)
    xf, yf = sample_far_boundary(n_far)

    # trailing-edge probe points, slightly upstream of x=c, on each surface
    eps = 0.01 * C
    x_probe = C - eps
    yt = naca0012_half_thickness(np.array([x_probe]))[0]
    xte_u, yte_u = np.array([x_probe]), np.array([yt])
    xte_l, yte_l = np.array([x_probe]), np.array([-yt])

    if parametric:
        lo, hi = alpha_value_or_range
        ad_v = np.random.uniform(lo, hi, n_domain)
        as_v = np.random.uniform(lo, hi, n_surface * 2)
        af_v = np.random.uniform(lo, hi, n_far)
        ate_v = np.random.uniform(lo, hi, 1)
    else:
        a = alpha_value_or_range
        ad_v = np.full(n_domain, a)
        as_v = np.full(n_surface * 2, a)
        af_v = np.full(n_far, a)
        ate_v = np.full(1, a)

    t = to_tensor
    return (t(xd), t(yd), t(ad_v), t(xs), t(ys), t(as_v),
            t(xf), t(yf), t(af_v), t(xte_u), t(yte_u),
            t(xte_l), t(yte_l), t(ate_v))


# ---------------------------------------------------------------------------
# 6. Training loops
# ---------------------------------------------------------------------------
def train_single_alpha(alpha_deg, iters=3000, lr=1e-3, verbose_every=500):
    """Train one model for a single fixed angle of attack."""
    alpha = np.deg2rad(alpha_deg)
    psi_net = PsiNet(in_dim=2).to(device)
    gamma = nn.Parameter(torch.zeros(1, device=device))
    weights = {"pde": 1.0, "surface": 20.0, "far": 5.0, "kutta": 10.0}

    opt = torch.optim.Adam(list(psi_net.parameters()) + [gamma], lr=lr)
    for it in range(iters):
        batch = build_batch(alpha, parametric=False)
        opt.zero_grad()
        loss, parts, gamma_s = compute_losses(psi_net, gamma, batch, False, weights)
        loss.backward()
        opt.step()
        if verbose_every and (it % verbose_every == 0 or it == iters - 1):
            cl = 2 * gamma.item()  # Kutta-Joukowski, Uinf=c=1
            print(f"[alpha={alpha_deg:5.1f} deg] it={it:5d} "
                  f"loss={loss.item():.3e} parts={parts} Cl_pinn={cl:+.4f} "
                  f"Cl_thin={2*np.pi*np.sin(alpha):+.4f}")
    return psi_net, gamma


def train_parametric(alpha_range_deg=(0, 15), iters=6000, lr=1e-3,
                      verbose_every=500):
    """Single model taking alpha as an input -> single-pass inference
    across the whole trained AoA range."""
    lo, hi = np.deg2rad(alpha_range_deg[0]), np.deg2rad(alpha_range_deg[1])
    psi_net = PsiNet(in_dim=3).to(device)
    gamma_net = GammaNet().to(device)
    weights = {"pde": 1.0, "surface": 20.0, "far": 5.0, "kutta": 10.0}

    opt = torch.optim.Adam(list(psi_net.parameters())
                            + list(gamma_net.parameters()), lr=lr)
    for it in range(iters):
        batch = build_batch((lo, hi), parametric=True)
        opt.zero_grad()
        loss, parts, gamma_s = compute_losses(psi_net, gamma_net, batch, True, weights)
        loss.backward()
        opt.step()
        if verbose_every and (it % verbose_every == 0 or it == iters - 1):
            print(f"it={it:5d} loss={loss.item():.3e} parts={parts}")
    return psi_net, gamma_net


def evaluate_parametric(psi_net, gamma_net, alphas_deg):
    """Single-pass inference: evaluate Cl at many AoAs with one forward pass."""
    a = to_tensor(np.deg2rad(np.array(alphas_deg)), requires_grad=False)
    with torch.no_grad():
        gamma = gamma_net(a)
    cl = (2 * gamma).cpu().numpy().flatten()
    return cl


if __name__ == "__main__":
    print("=== quick smoke test: single-alpha model, alpha=5deg, short run ===")
    train_single_alpha(5.0, iters=200, verbose_every=50)

MODEL DOCUMENTATION
===================

Overview
--------
This repository implements a Physics-Informed Neural Network (PINN) that models steady, inviscid, incompressible, irrotational 2D flow around a NACA 0012 airfoil using the stream function ψ(x,y). The code uses PyTorch for autodifferentiation and training. A small MLP (PsiNet) corrects a simple analytical ansatz (uniform flow + point vortex) so boundary conditions on the real airfoil surface are satisfied.

What the model solves
----------------------
- Governing variables: stream function ψ(x,y).
- Velocities: u = ∂ψ/∂y, v = −∂ψ/∂x.
- PDE (irrotational incompressible steady flow): ∇²ψ = ψ_xx + ψ_yy = 0.
- Lift via Kutta–Joukowski: Cl = 2 Γ / (U∞ c). In code U∞=1 and c=1 so Cl = 2 Γ.
- Thin-airfoil linear theory (reference): Cl_thin(α) ≈ 2π sin α.

PINN ansatz
-----------
The total stream function is written as a sum:

ψ_total(x,y;α) = ψ_uniform(x,y;α) + ψ_vortex(x,y;Γ) + ψ_NN(x,y[,α])

- ψ_uniform = U∞ ( y cos α − x sin α )
- ψ_vortex = (Γ / (2π)) * ln r,  r = sqrt((x − x_v)^2 + y^2)
  (a point vortex at x_v carries circulation Γ)
- ψ_NN = PsiNet(x,y) or PsiNet(x,y,α) (small MLP correction)

Rationale: uniform + vortex encodes far-field and circulation; NN corrects local differences so the real airfoil boundary condition (streamline on surface) and Kutta condition are met.

Loss functions (soft constraints)
---------------------------------
Let ψ_total denote the assembled stream function. Loss terms are mean-squared errors over sampled points:

1) PDE residual (domain collocation points):
   L_pde = mean( (∇²ψ_total(x_i,y_i))^2 )
   (computed with autograd: compute ψ, gradients and second derivatives)

2) Surface streamline (no-penetration):
   L_surface = mean( (ψ_total(surface) − mean_surface(ψ_total(surface)))^2 )
   (enforces surface to be a constant streamline)

3) Far-field velocity matching:
   u_target = U∞ cos α, v_target = U∞ sin α
   L_far = mean( (u(x_f,y_f) − u_target)^2 + (v(x_f,y_f) − v_target)^2 )

4) Kutta condition (finite shedding at trailing edge):
   L_kutta = mean( (|V_upper| − |V_lower|)^2 ) at probe points just upstream of the trailing edge.

Total loss: L = w_pde L_pde + w_surface L_surface + w_far L_far + w_kutta L_kutta
Default weights in code: {pde:1.0, surface:20.0, far:5.0, kutta:10.0}.

Neural networks (implementation details)
----------------------------------------
- PsiNet (class PsiNet in naca0012_pinn.py)
  - MLP with input dim = 2 (x,y) or 3 (x,y,α for parametric model)
  - Hidden width = 64, n_layers = 5 (tanh activation)
  - Output: scalar correction ψ_NN

- GammaNet (class GammaNet)
  - Maps α -> Γ via a small MLP (1 → 32 → 32 → 1, tanh activations)
  - Used only in the parametric model. For single-angle training Γ can be a trainable scalar (nn.Parameter).

Data sampling
-------------
- Airfoil surface points: cosine-spaced x points to cluster near leading/trailing edges; y via NACA 0012 thickness formula (naca0012_half_thickness).
- Domain collocation points: random points in a large disk of radius r_far, with interior of the airfoil excluded (uniform-in-area sampling).
- Far-field points: points on circle r = r_far.
- Trailing-edge probes: points slightly upstream of x=c on upper and lower surfaces.

Numerics & training
-------------------
- PyTorch autograd computes gradients and second derivatives (create_graph=True) for Laplacian.
- Small regularizations to avoid singularities (e.g., r += 1e-8, clip x to avoid sqrt(0)).
- Optimizer: Adam; default lr=1e-3.
- Seeds set: torch.manual_seed(0) and np.random.seed(0) for reproducibility.
- Device selection: CUDA if available, otherwise CPU.

Files added/modified
--------------------
- naca0012_pinn.py (core library; minor sign fix applied to vortex term)
- train_fixed_gamma.py (new): trains PsiNet while fixing Γ to thin-airfoil theory (Cl_thin/2) and saves a model under models/psi_fixed_gamma_5deg.pth.
- MODEL_DOCUMENTATION.md (this file).
- models/psi_fixed_gamma_5deg.pth (saved by training script; binary, not included here but committed if present).

How to run
----------
From the repository root (aerofoil-pinn):

- Quick smoke test:
  python naca0012_pinn.py

- Train fixed-Gamma model (the script already created and used):
  python train_fixed_gamma.py
  (saves model to models/psi_fixed_gamma_5deg.pth)

- Train single-angle with trainable Γ:
  Use train_single_alpha in naca0012_pinn.py, e.g.:
  python -c "from naca0012_pinn import train_single_alpha; train_single_alpha(5.0, iters=5000)"

- Parametric training (α as input):
  from naca0012_pinn import train_parametric; train_parametric((0,15), iters=6000)

Loading a saved model
---------------------
import torch
from naca0012_pinn import PsiNet
d = torch.load('models/psi_fixed_gamma_5deg.pth')
psi = PsiNet(in_dim=2).to('cpu')
psi.load_state_dict(d['psi_state'])
gamma = d['gamma']
alpha_deg = d['alpha_deg']

Recommendations for a "successful" model
-----------------------------------------
- Increase PsiNet capacity (wider/deeper) or use more flexible vortex distributions.
- Tune loss weights to prioritize lift convergence (increase 'surface' and 'kutta').
- Use LR scheduling, gradient clipping, and checkpointing.
- Use GPU and set torch.set_num_threads(os.cpu_count()) for parallelism.
- Consider adaptive collocation (add points where PDE residual is large).

References and further reading
------------------------------
- Kutta–Joukowski theorem (lift and circulation)
- Thin-airfoil theory (lift slope ~ 2π)
- Physics-Informed Neural Networks (Raissi et al., 2019)


If you want a PDF or Jupyter notebook with step-by-step derivations and plots, tell me and I'll generate it and add it to the repo.

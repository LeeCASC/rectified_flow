"""Abstract SDE classes, Reverse SDE, and VE/VP SDEs."""
import abc
import torch
import numpy as np
from models import utils as mutils


class RectifiedFlow():
    def __init__(self, init_type='gaussian', noise_scale=1.0, reflow_flag=False, reflow_t_schedule='uniform', reflow_loss='l2', use_ode_sampler='rk45', sigma_var=0.0, ode_tol=1e-5, sample_N=None):
      if sample_N is not None:
        self.sample_N = sample_N
        print('Number of sampling steps:', self.sample_N)
      self.init_type = init_type
      
      self.noise_scale = noise_scale
      self.use_ode_sampler = use_ode_sampler
      self.ode_tol = ode_tol
      self.sigma_t = lambda t: (1. - t) * sigma_var
      print('Init. Distribution Variance:', self.noise_scale)
      print('SDE Sampler Variance:', sigma_var)
      print('ODE Tolerence:', self.ode_tol)
            
      self.reflow_flag = reflow_flag
      if self.reflow_flag:
          self.reflow_t_schedule = reflow_t_schedule
          self.reflow_loss = reflow_loss
          if 'lpips' in reflow_loss:
              import lpips
              self.lpips_model = lpips.LPIPS(net='vgg')
              self.lpips_model = self.lpips_model.cuda()
              for p in self.lpips_model.parameters():
                  p.requires_grad = False

    @property
    def T(self):
      return 1.

    @torch.no_grad()
    def ode(self, init_input, model, reverse=False):
      ### run ODE solver for reflow. init_input can be \pi_0 or \pi_1
      from models.utils import from_flattened_numpy, to_flattened_numpy, get_score_fn
      from scipy import integrate
      rtol=1e-5
      atol=1e-5
      method='RK45'
      eps=1e-3

      # Initial sample
      x = init_input.detach().clone()

      model_fn = mutils.get_model_fn(model, train=False)
      shape = init_input.shape
      device = init_input.device

      def ode_func(t, x):
        x = from_flattened_numpy(x, shape).to(device).type(torch.float32)
        vec_t = torch.ones(shape[0], device=x.device) * t
        drift = model_fn(x, vec_t*999)
        return to_flattened_numpy(drift)

      # Black-box ODE solver for the probability flow ODE
      if reverse:
        solution = integrate.solve_ivp(ode_func, (self.T, eps), to_flattened_numpy(x),
                                                     rtol=rtol, atol=atol, method=method)
      else:
        solution = integrate.solve_ivp(ode_func, (eps, self.T), to_flattened_numpy(x),
                                     rtol=rtol, atol=atol, method=method)
      x = torch.tensor(solution.y[:, -1]).reshape(shape).to(device).type(torch.float32)
      nfe = solution.nfev
      #print('NFE:', nfe) 

      return x

    @torch.no_grad()
    def euler_ode(self, init_input, model, reverse=False, N=100):
      ### run ODE solver for reflow. init_input can be \pi_0 or \pi_1
      eps=1e-3
      dt = 1./N

      # Initial sample
      x = init_input.detach().clone()

      model_fn = mutils.get_model_fn(model, train=False)
      shape = init_input.shape
      device = init_input.device
      
      for i in range(N):  
        num_t = i / N * (self.T - eps) + eps      
        t = torch.ones(shape[0], device=device) * num_t
        pred = model_fn(x, t*999)
        
        x = x.detach().clone() + pred * dt         

      return x

    def get_z0(self, batch, train=True):
      n,c,h,w = batch.shape 

      if self.init_type == 'gaussian':
          ### standard gaussian #+ 0.5
          cur_shape = (n, c, h, w)
          return torch.randn(cur_shape)*self.noise_scale
      else:
          raise NotImplementedError("INITIALIZATION TYPE NOT IMPLEMENTED") 
      

class VPSDE:
    """Variance Preserving SDE (DDPM). Linear beta schedule by default."""
    def __init__(self, beta_min=0.1, beta_max=20.0, N=2000):
        self.beta_min = float(beta_min)
        self.beta_max = float(beta_max)
        self.N = int(N)

    @property
    def T(self):
        return 1.0

    def beta(self, t):
        return self.beta_min + t * (self.beta_max - self.beta_min)

    def _int_beta(self, t):
        # integral_0^t beta(s) ds for linear schedule
        return self.beta_min * t + 0.5 * (self.beta_max - self.beta_min) * t * t

    def sde(self, x, t):
        beta_t = self.beta(t).view(-1, 1, 1, 1)
        drift = -0.5 * beta_t * x
        diffusion = (beta_t).sqrt()
        return drift, diffusion

    def marginal_prob(self, x0, t):
        int_beta = self._int_beta(t).view(-1, 1, 1, 1)
        mean_coeff = torch.exp(-0.5 * int_beta)
        std = torch.sqrt(1. - torch.exp(-int_beta))
        mean = mean_coeff * x0
        return mean, std

    def discretize(self, x, t):
        # Euler-Maruyama parameters
        dt = 1.0 / self.N
        beta_t = self.beta(t).view(-1, 1, 1, 1)
        drift = -0.5 * beta_t * x
        diffusion = (beta_t * dt).sqrt()
        return drift * dt, diffusion

    def prior_sampling(self, shape):
        return torch.randn(*shape, device='cpu')

    def prior_logp(self, z):
        dim = z.view(z.shape[0], -1).shape[1]
        return -0.5 * (z.view(z.shape[0], -1) ** 2).sum(dim=1) - 0.5 * dim * np.log(2 * np.pi)


class subVPSDE(VPSDE):
    """Sub-Variance Preserving SDE (for improved likelihoods)."""
    # For training/sampling hooks parity, inherit VPSDE behavior as a baseline
    pass


class VESDE:
    """Variance Exploding SDE."""
    def __init__(self, sigma_min=0.01, sigma_max=378.0, N=2000):
        self.sigma_min = float(sigma_min)
        self.sigma_max = float(sigma_max)
        self.N = int(N)

    @property
    def T(self):
        return 1.0

    def sigma(self, t):
        return self.sigma_min * (self.sigma_max / self.sigma_min) ** t

    def sde(self, x, t):
        sigma_t = self.sigma(t).view(-1, 1, 1, 1)
        drift = torch.zeros_like(x)
        diffusion = sigma_t * (2 * np.log(self.sigma_max / self.sigma_min)) ** 0.5
        return drift, diffusion

    def marginal_prob(self, x0, t):
        std = self.sigma(t).view(-1, 1, 1, 1)
        mean = x0
        return mean, std

    def discretize(self, x, t):
        dt = 1.0 / self.N
        sigma_t = self.sigma(t).view(-1, 1, 1, 1)
        drift = torch.zeros_like(x)
        diffusion = ( (self.sigma_max / self.sigma_min) ** dt - 1.0 ) ** 0.5 * sigma_t
        return drift * dt, diffusion

    def prior_sampling(self, shape):
        return torch.randn(*shape, device='cpu')

    def prior_logp(self, z):
        dim = z.view(z.shape[0], -1).shape[1]
        return -0.5 * (z.view(z.shape[0], -1) ** 2).sum(dim=1) - 0.5 * dim * np.log(2 * np.pi)

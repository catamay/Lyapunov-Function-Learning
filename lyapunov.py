import torch
from torch import nn

          
class net_ydot(nn.Module):
    """
    y time derivative estimator network
    
    To require dV/dt < 0, the forward is computed as follows, using N(y) as the network output:
    
    dydt = N(y) - y * (ReLU(y'N(y) - B y'y) / y'y)
    
    The second term projects the derivative onto the hyperplane that forces dVdt to be negative, i.e.
    
    dVdt = y'dydt = {y'N(y) when N(y) < - B y'y, - B y'y otherwise}.
    """
    def __init__(self, n_y, n_hidden = 300, n_layers = 3, beta=1e-4):
        """
        Parameters
        ----------
        - n_y: int
            dimension of y(x) at each time point
        - n_hidden: int, optional
            number of vertices in each hidden layer, default is n_hidden = 300.
        - n_layers: int, optional
            number of layers, the number of hidden layers is n_layers - 2. Default is n_layers = 3.
        - beta: float, optional
            thresholding for the derivative estimate. Default is beta = 1e-4.
        """
        super().__init__()
        self.n_y = n_y
        self.n_hidden = n_hidden
        self.n_layers = n_layers

        self.network = nn.Sequential(
            nn.Linear(self.n_y, self.n_hidden),
            nn.Softplus(),
            *[layer for _ in range(self.n_layers - 2) for layer in (nn.Linear(self.n_hidden, self.n_hidden), nn.Softplus())],
            nn.Linear(self.n_hidden, self.n_y),
        )

        self.beta = beta
        self.ReLU = nn.ReLU()

    def forward(self, y):
        ny = self.network(y)
        yty = torch.einsum('ij, ij->i', y, y)
        yty = torch.clamp(yty, min=1e-12)

        ytny = torch.einsum('ij, ij->i', y, ny)

        y_scaled = y * (self.ReLU(ytny + self.beta * yty) / yty).unsqueeze(1)
        return torch.sub(input=ny, other=y_scaled) 
    
class net_y(nn.Module):
    """
    y network estimator from autonomous system dxdt = f(x). Modeled as a residual y(x) = N(x) + x, where N represents network output.
    
    This network has two sub-networks, labeled m, and g, applied consecutively.
    
    1. m has forward y1 = m(x) +x.
    
    2. g has forward y = y1 + g(y1) * y1 where * is the hadamard (element-wise) product."""
    def __init__(self, n_x, n_y, n_hidden = 300, n_layers = 3):
        """
        Parameters
        ----------
        - n_x: int
            Input dimensions for the autonomous system.
        - n_y: int
            Dimension of y(x) at each time point. Usually equal to n_x.
        - n_hidden: int, optional
            number of vertices in each hidden layer, default is n_hidden = 300.
        - n_layers: int, optional
            number of layers, the number of hidden layers is n_layers - 2. Default is n_layers = 3.
        """
        super().__init__()
        self.n_x = n_x
        self.n_y = n_y
        self.n_hidden = n_hidden
        self.n_layers = n_layers

        self.m = self._m(self.n_x, self.n_y, self.n_hidden, self.n_layers)
        self.g = self._g(self.n_y, self.n_y, self.n_hidden, self.n_layers)

    def forward(self, x):
        y1 = self.m(x)
        return self.g(y1)
    
    class _m(nn.Module):
        """
        m network for the y estimator.
        
        Uses PReLU activation functions, with parameters learned explicitly.
        Avoided using torch.nn.prelu because the network requires a vectorized gradient calculation, which was not working properly with batches.
        Main downside of this is not using torch.nn.sequential.
        """
        def __init__(self, n_in, n_out, n_hidden = 300, n_layers = 3):
            super().__init__()
            self.n_in = n_in
            self.n_out = n_out
            self.n_hidden = n_hidden
            self.n_layers = n_layers

            self.alpha = nn.ParameterList([nn.Parameter(torch.randn(1)) for _ in range(self.n_layers-1)])

            self.input = nn.Linear(self.n_in, self.n_hidden, bias=False)
            self.activation = nn.ReLU()
            self.output = nn.Linear(self.n_hidden, self.n_out, bias=False)
            self.hidden_layers = nn.ModuleList([nn.Linear(self.n_hidden, self.n_hidden, bias=False) for _ in range(self.n_layers - 2)])


        def forward(self, x):

            x_out = self.input(x)
            x_out = self.activation(x_out) - self.alpha[0] * self.activation(-x_out)
            for i, layer in enumerate(self.hidden_layers):
                x_out = layer(x_out)
                x_out = self.activation(x_out) - self.alpha[i+1] * self.activation(-x_out)

            x_out = self.output(x_out)
            return torch.add(x, x_out)


    class _g(nn.Module):
        def __init__(self, n_in, n_out, n_hidden = 300, n_layers = 3):
            super().__init__()
            self.n_in = n_in
            self.n_out = n_out
            self.n_hidden = n_hidden
            self.n_layers = n_layers

            self.network = nn.Sequential(
                nn.Linear(self.n_in, self.n_hidden),
                nn.Softplus(),
                *[layer for _ in range(self.n_layers - 2) for layer in (nn.Linear(self.n_hidden, self.n_hidden), nn.Softplus())],
                nn.Linear(self.n_hidden, self.n_out, bias=False),
            )
        def forward(self, y):
            return torch.add(y, torch.mul(y, self.network(y)))
    
class net_lyapunov(nn.Module):
    """
    Lyapunov function learning agent. Particularly, it has the ability to compute the following:
    1. y(x)
    2. dy(x)dx
    3. dy(x)dt
    4. dxdt (default forward)
    
    There are additionally two init functions, one using pre-learned or pre-initialized y networks and ydot networks, 
    or one that initializes both networks through standard inputs.
    
    Default forward function computes dxdt, to follow convention with dxdt = f(x), where f is the differential equation.
    dxdt = (dydx)^-1 dydt, computed from the lyapunov function V(x) = 1/2 y(x)'y(x)."""
    def __init__(self, y_model, ydot_model, device='cpu'):
        """
        Parameters
        ----------
        - y_model: net_y
            y network object to be used for estimating the lyapunov function.
        - ydot_model: net_ydot
            dydt network object to be used for estimating the time derivative of the y network.
        - device: string or torch.device
            device to send all network parameters to.
        """
        super().__init__()
        self.l_model = nn.ModuleList([y_model, ydot_model]).to(device)

    def __init__(self, n_x, n_y, n_hidden = 300, n_layers = 3, beta=1e-4, device='cpu'):
        """
        Parameters
        ----------
        - n_x: int
            input dimensions for the autonomous system.
        - n_y: int
            dimension of y(x) at each time point. Usually equal to n_x.
        - n_hidden: int, optional
            number of vertices in each hidden layer, default is n_hidden = 300.
        - n_layers: int, optional
            number of layers, the number of hidden layers is n_layers - 2. Default is n_layers = 3.
        - beta: float, optional
            thresholding for the derivative estimate. Default is beta = 1e-4.
        - device: string or torch.device
            device to send all network parameters to.
        """
        super().__init__()
        y_model = net_y(n_x, n_y, n_hidden, n_layers).to(device)
        ydot_model = net_ydot(n_y, n_hidden, n_layers, beta).to(device)

        self.l_model = nn.ModuleList([y_model, ydot_model])

    
    def _fmodel(self, params, x):
        """
        Functional call version of the y network to allow a vectorized mapping of the forward function.
        """
        return torch.func.functional_call(self.l_model[0], params, x)
    
    def dydx(self, x):
        """
        Compute the gradient of the y network with respect to the input x.
        
        Parameters
        ----------
        - x: torch.tensor
            input to take the gradient with respect to.

        Returns
        -------
        - dydx: torch.tensor
            gradient of the y network with respect to x. With a given tensor of size B(n_x), outputs a tensor of size B(n_x)(n_y).
        """
        return torch.func.vmap(torch.func.jacrev(self._fmodel, argnums=1), in_dims=(None, 0))(dict(self.l_model[0].named_parameters()), x)
    
    def y(self, x):
        """
        Compute the output of the y network with the input x.
        
        Parameters
        ----------
        - x: torch.tensor
            input tensor.

        Returns
        -------
        - y: torch.tensor
            output of the y network. With a given tensor of size B(n_x), outputs a tensor of size B(n_y).
        """        
        return self.l_model[0](x)

    def ydot(self, y):
        """
        Compute the output of the y time derivative network at a point y.
        
        Parameters
        ----------
        - y: torch.tensor
            input to take the time derivative of.

        Returns
        -------
        - dydt: torch.tensor
            output of the y time derivative network. With a given tensor of size B(n_y), outputs a tensor of size B(n_y).
        """      
        return self.l_model[1](y)

    def forward(self, x):

        pred_y = self.y(x)
        pred_ydot = self.ydot(pred_y)
        
        dydx = self.dydx(x)
        dydx_inv = torch.linalg.inv(dydx)

        return torch.einsum('ijk, ijk->ij', dydx_inv, pred_ydot.unsqueeze(1))
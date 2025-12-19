import torch 
import torch.nn as nn
import torch.nn.functional as F

class ACModel(nn.Module):
    def __init__(self, input_dim, action_dim, hidden_dim=64, mem_out_size=128):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.mem_out_size = mem_out_size
        
        # Feature Extractor
        self.fc = nn.Linear(input_dim, hidden_dim)
        
        # LSTM Cell parameters (we use Linear layers to hold the weights)
        # LSTM: i, f, g, o gates. 
        # Input to Hidden: (hidden_dim) -> (4 * mem_out_size)
        self.lstm_ih = nn.Linear(hidden_dim, 4 * mem_out_size)
        # Hidden to Hidden: (mem_out_size) -> (4 * mem_out_size)
        self.lstm_hh = nn.Linear(mem_out_size, 4 * mem_out_size)
        
        # Actor Head
        self.fc_pi_1 = nn.Linear(mem_out_size, 32)
        self.fc_pi_2 = nn.Linear(32, action_dim)
        
        # Critic Head
        self.fc_v_1 = nn.Linear(mem_out_size, 32)
        self.fc_v_2 = nn.Linear(32, 1)

    def forward(self, x, h, c, params=None):
        # x: [batch, input_dim]
        # h, c: [batch, mem_out_size]
        
        if params is None:
            # Standard forward
            x = F.relu(self.fc(x))
            
            gates = self.lstm_ih(x) + self.lstm_hh(h)
            i, f, g, o = gates.chunk(4, 1)
            
            i = torch.sigmoid(i)
            f = torch.sigmoid(f)
            g = torch.tanh(g)
            o = torch.sigmoid(o)
            
            c_next = f * c + i * g
            h_next = o * torch.tanh(c_next)
            
            # Heads
            pi = F.relu(self.fc_pi_1(h_next))
            pi = self.fc_pi_2(pi)
            pi = F.softmax(pi, dim=-1)
            
            v = F.relu(self.fc_v_1(h_next))
            v = self.fc_v_2(v)
            
            return pi, v, h_next, c_next
        else:
            # Functional forward
            # Helper for linear
            def linear(input, w, b):
                return F.linear(input, w, b)
            
            w_fc, b_fc = params['fc.weight'], params['fc.bias']
            x = F.relu(linear(x, w_fc, b_fc))
            
            w_ih, b_ih = params['lstm_ih.weight'], params['lstm_ih.bias']
            w_hh, b_hh = params['lstm_hh.weight'], params['lstm_hh.bias']
            
            gates = linear(x, w_ih, b_ih) + linear(h, w_hh, b_hh)
            i, f, g, o = gates.chunk(4, 1)
            
            i = torch.sigmoid(i)
            f = torch.sigmoid(f)
            g = torch.tanh(g)
            o = torch.sigmoid(o)
            
            c_next = f * c + i * g
            h_next = o * torch.tanh(c_next)
            
            # Heads
            w_pi1, b_pi1 = params['fc_pi_1.weight'], params['fc_pi_1.bias']
            w_pi2, b_pi2 = params['fc_pi_2.weight'], params['fc_pi_2.bias']
            
            pi = F.relu(linear(h_next, w_pi1, b_pi1))
            pi = linear(pi, w_pi2, b_pi2)
            pi = F.softmax(pi, dim=-1)
            
            w_v1, b_v1 = params['fc_v_1.weight'], params['fc_v_1.bias']
            w_v2, b_v2 = params['fc_v_2.weight'], params['fc_v_2.bias']
            
            v = F.relu(linear(h_next, w_v1, b_v1))
            v = linear(v, w_v2, b_v2)
            
            return pi, v, h_next, c_next
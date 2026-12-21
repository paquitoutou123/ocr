import torch
import torchtext
import numpy



class sinusoidal_positionnal_encoding(torch.nn.Module):

    def __init__(self, dimension, length):
        """
        it is meant to receive a length-uplet itself whose components are dimension-uplets
        """
        super(sinusoidal_positionnal_encoding, self).__init__()
        self.dimension = dimension
        self.length = length



    def sin_cos_positionnal_encoding(self, input):
        
        pos = torch.arange(self.length, dtype=torch.float32, device=input.device).unsqueeze(1)  
        j   = torch.arange(self.dimension, dtype=torch.float32, device=input.device).unsqueeze(0)
        
        angles = pos / torch.pow(10000.0, (2 * j) / self.dimension)                               
        encoding = torch.where(j % 2 == 0, torch.sin(angles), torch.cos(angles))   

        return encoding



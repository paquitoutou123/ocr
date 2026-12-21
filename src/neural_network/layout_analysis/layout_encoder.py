import torch
import torch.nn
import torchvision
import torchvision.models
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from useful_architectures.transformers.attention import MultiHeadAttention
from  useful_architectures.positionnal_encodings import sin_cos_positionnal_encoding
import backbone




class Aifi(torch.nn.Module):
    """
    AIFI is just a restricted version of self-attention where Q=K=V
    """

    def __init__(self):
        super(Aifi, self).__init__()
        self.conv = torch.nn.Conv2d(2048, 256, 1)
        self.pos_encoding = sin_cos_positionnal_encoding.sinusoidal_positionnal_encoding(256, 400)
        self.layer_norm1 = torch.nn.LayerNorm(256)
        self.layer_norm2 = torch.nn.LayerNorm(256)
        self.attention = torch.nn.MultiheadAttention(256, 8, batch_first=True)
        self.linear1 = torch.nn.Linear(256, 2048)
        self.linear2 = torch.nn.Linear(2048, 256)


    
    def aux1(self, input):
       
        array = input
        result = self.conv(array)
        result = torch.flatten(result, 2, 3)
        result = result.permute(0, 2, 1)
        result = result + self.pos_encoding.sin_cos_positionnal_encoding(result)   
        return result
    

    def res1(self, input):

        array = input
        result =  self.attention(array, array, array)
        result = result[0]
        return result


    def aux2(self, input):

        result = self.linear1(input)
        result = torch.nn.GELU()(result)
        result = self.linear2(result)
        return result


    def forward(self, input):

        array = input
        array = self.aux1(array)

        res1_result = self.layer_norm1(self.res1(array))
        array = array + res1_result

        aux2_result = self.layer_norm2(self.aux2(array))
        array = aux2_result + array

        array = torch.permute(array, (0, 2, 1))
        array = torch.reshape(array, [list(input.size())[0], list(array.size())[1], list(input.size())[2], list(input.size())[3]])
        return array






class RepVGG(torch.nn.Module):
    """
    Bloc RepVGG : trois branches (conv 3x3+BN, conv 1x1+BN, identite+BN)
    entrainables separement, fusionnables en une seule conv 3x3 a l'inference
    via switch_to_deploy().
    """

    def __init__(self, input_dim, out_dim=None, stride=1, deploy=False):
        super(RepVGG, self).__init__()
        self.input_dim = input_dim
        self.out_dim = out_dim if out_dim is not None else input_dim
        self.stride = stride
        self.deploy = deploy

        self.channel1_conv = torch.nn.Conv2d(self.input_dim, self.out_dim, kernel_size=3,
                                             stride=stride, padding=1, bias=False)
        self.channel1_batchnorm = torch.nn.BatchNorm2d(self.out_dim)

        self.channel2_conv = torch.nn.Conv2d(self.input_dim, self.out_dim, kernel_size=1,
                                             stride=stride, padding=0, bias=False)
        self.channel2_batchnorm = torch.nn.BatchNorm2d(self.out_dim)

        # la branche identite n'existe que si canaux et resolution sont preserves
        self.use_identity = (self.input_dim == self.out_dim and stride == 1)
        if self.use_identity:
            self.channel3_batchnorm = torch.nn.BatchNorm2d(self.out_dim)

        self.relu = torch.nn.ReLU()

        if self.deploy:
            self.fused_conv = torch.nn.Conv2d(self.input_dim, self.out_dim, kernel_size=3,
                                              stride=stride, padding=1, bias=True)


    def channel1(self, input):
        result = self.channel1_conv(input)
        result = self.channel1_batchnorm(result)
        return result


    def channel2(self, input):
        result = self.channel2_conv(input)
        result = self.channel2_batchnorm(result)
        return result


    def channel3(self, input):
        if not self.use_identity:
            raise RuntimeError("pas de branche identite : input_dim != out_dim ou stride != 1")
        return self.channel3_batchnorm(input)


    def forward(self, input):
        if self.deploy:
            return self.relu(self.fused_conv(input))
        result = self.channel1(input) + self.channel2(input)
        if self.use_identity:
            result = result + self.channel3(input)
        result = self.relu(result)
        return result


    def _fuse_conv_batchnorm(self, conv, batchnorm):
        """
        Plie un BatchNorm dans la conv qui le precede :
        W_fused = W * gamma / sqrt(var + eps)  (par canal de sortie)
        b_fused = beta - mean * gamma / sqrt(var + eps)
        """
        scale = batchnorm.weight / torch.sqrt(batchnorm.running_var + batchnorm.eps)
        fused_weight = conv.weight * scale.reshape(-1, 1, 1, 1)
        fused_bias = batchnorm.bias - batchnorm.running_mean * scale
        return fused_weight, fused_bias


    def switch_to_deploy(self):
        """
        Fusionne les trois branches en une seule conv 3x3 et bascule en mode deploy.
        A appeler en mode eval(), apres l'entrainement : la fusion utilise les
        running_mean/running_var des BatchNorm.
        """
        if self.deploy:
            return
        self.eval()

        kernel1, bias1 = self._fuse_conv_batchnorm(self.channel1_conv, self.channel1_batchnorm)
        kernel2, bias2 = self._fuse_conv_batchnorm(self.channel2_conv, self.channel2_batchnorm)
        # le noyau 1x1 est place au centre d'un noyau 3x3
        kernel2 = torch.nn.functional.pad(kernel2, (1, 1, 1, 1))

        fused_weight = kernel1 + kernel2
        fused_bias = bias1 + bias2

        if self.use_identity:
            # branche identite + BN : noyau "delta" (1 au centre) mis a l'echelle du BN
            scale = self.channel3_batchnorm.weight / torch.sqrt(
                self.channel3_batchnorm.running_var + self.channel3_batchnorm.eps)
            identity_kernel = torch.zeros_like(fused_weight)
            identity_kernel[:, :, 1, 1] = torch.eye(self.out_dim,
                                                    device=fused_weight.device,
                                                    dtype=fused_weight.dtype)
            fused_weight = fused_weight + identity_kernel * scale.reshape(-1, 1, 1, 1)
            fused_bias = fused_bias + self.channel3_batchnorm.bias \
                         - self.channel3_batchnorm.running_mean * scale

        self.fused_conv = torch.nn.Conv2d(self.input_dim, self.out_dim, kernel_size=3,
                                          stride=self.stride, padding=1, bias=True)
        self.fused_conv = self.fused_conv.to(device=fused_weight.device, dtype=fused_weight.dtype)
        self.fused_conv.weight.data = fused_weight
        self.fused_conv.bias.data = fused_bias
        self.deploy = True







class Ccff(torch.nn.Module):
    def __init__(self):
        super(Ccff, self).__init__()
    




class Efficient_hybrid_encoder(torch.nn.Module):
    """
    
    """

    def __init__(self, aifi, ccff):
        self.aifi = aifi
        self.ccff = ccff
        pass


    def forwardchannel1(self, input):
        pass


    def forwardchannel2(self, input):
        pass


    def forwardchannel3(self, input):
        pass


    def forward(self, input):

        pass




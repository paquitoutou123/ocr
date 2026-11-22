import torch
import torch.nn
import torchvision

class Basic(torch.nn.Module):

    def __init__(self):
         super(Basic, self).__init__()





class Bottleneck(torch.nn.Module):

    def __init__(self, intern_channels, special):
        super(Bottleneck, self).__init__()
        self.intern_channels = intern_channels
        self.special = special
        self.in_channels = 4*self.intern_channels
        self.out_channels = 4*self.intern_channels
        self.stride = 1

        if self.special == 0:
            self.stride = 1
            self.in_channels = 4*self.intern_channels
            self.out_channels = 4*self.intern_channels

        elif self.special == 1:
            self.stride = 2
            self.in_channels = 2*self.intern_channels
            self.out_channels = 4*self.intern_channels

        elif self.special == 2:
            self.stride = 1
            self.in_channels = self.intern_channels
            self.out_channels = 4*self.intern_channels
        
        else:
            return "Error"
            

        self.conv1 = torch.nn.Conv2d(self.in_channels, self.intern_channels, kernel_size=1)
        self.conv2 = torch.nn.Conv2d(self.intern_channels, self.intern_channels, kernel_size=3, stride=self.stride, padding=1)
        self.conv3 = torch.nn.Conv2d(self.intern_channels, self.out_channels, kernel_size=1)
        self.proj = torch.nn.Conv2d(self.in_channels, self.out_channels, kernel_size=1, stride = self.stride)

        self.bn1 = torch.nn.BatchNorm2d(self.intern_channels)
        self.bn2 = torch.nn.BatchNorm2d(self.intern_channels)
        self.bn3 = torch.nn.BatchNorm2d(self.out_channels)
        self.bn_res = torch.nn.BatchNorm2d(self.out_channels)
        self.relu = torch.nn.ReLU()





    def forward(self, input):
        result = self.conv1(input)
        result = self.bn1(result)
        result = self.relu(result)
        result = self.conv2(result)
        result = self.bn2(result)
        result = self.relu(result)
        result = self.conv3(result)
        result = self.bn3(result)
        if self.special == False:
            result = input + result
            result = self.relu(result)
        else:
            residual = self.proj(input)
            residual = self.bn_res(residual)
            result = self.relu(result + residual)
        return result


        







class CustomResNet(torch.nn.Module):

    def __init__(self):
        super(CustomResNet, self).__init__()
        self.stem_conv = torch.nn.Conv2d(in_channels=3, out_channels=64, kernel_size=3, stride=2, padding=3)
        self.stem_maxpoool = torch.nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        self.stem_batchnorm = torch.nn.BatchNorm2d(64)

        self.simple_bloc_layer2 = Bottleneck(64, 0)
        self.special_bloc_layer2 = Bottleneck(64, 2)

        self.simple_bloc_layer3 = Bottleneck(128, 0)
        self.special_bloc_layer3 = Bottleneck(128, 1)

        self.simple_bloc_layer4 = Bottleneck(256, 0)
        self.special_bloc_layer4 = Bottleneck(256, 1)

        self.simple_bloc_layer5 = Bottleneck(512, 0)
        self.special_bloc_layer5 = Bottleneck(512, 1)

        self.relu = torch.nn.ReLU()



    def stem_forward(self, image_input):
        result = self.stem_conv(image_input)
        result = self.stem_batchnorm(result)
        result = self.relu(result)
        result = self.stem_maxpoool(result)
        return result



    def layer2_forward(self, input):
        result = self.special_bloc_layer2.forward(input)
        for k in range(3):
            result = self.simple_bloc_layer2.forward(result)
        return result
        


    def layer3_forward(self, input):
        result = self.special_bloc_layer3.forward(input)
        for k in range(5):
            result = self.simple_bloc_layer3.forward(result)
        return result



    def layer4_forward(self, input):
        result = self.special_bloc_layer4.forward(input)
        for k in range(3):
            result = self.simple_bloc_layer4.forward(result)
        return result
    


    def layer5_forward(self, input):
        result = self.special_bloc_layer5.forward(input)
        for k in range(3):
            result = self.simple_bloc_layer5.forward(result)
        return result
        


    def forward(self, input):
        result_list = []
        result = self.stem_forward(input)
        result = self.layer2_forward(result)
        result = self.layer3_forward(result)
        output_layer3 = result
        result_list.append(output_layer3)
        result = self.layer4_forward(result)
        output_layer4 = result
        result_list.append(output_layer4)
        result = self.layer5_forward(result)
        result_list.append(result)
        return result_list






class Backbone(torch.nn.Module):

    def __init__(self):
        pass

    def forward(self):
        pass






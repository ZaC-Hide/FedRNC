from torch import nn
import torch
import torchvision
from torch.nn import functional as F
from torchvision import datasets, models, transforms
from abc import ABC, abstractmethod

import math



class S_ConvNet(nn.Module):
    def __init__(self, image_size, image_channel_size, channel_size, xa_dim, num_classes = 10):
        # configurations
        super().__init__()
        self.image_size = image_size
        self.image_channel_size = image_channel_size
        self.channel_size = channel_size
        self.num_classes = num_classes
        
        # layers
        self.conv1 = nn.Conv2d(
            image_channel_size, channel_size,
            kernel_size=4, stride=2, padding=1
        )

        self.conv2 = nn.Conv2d(
            channel_size, channel_size*2,
            kernel_size=4, stride=2, padding=1
        )
        
        self.conv3 = nn.Conv2d(
            channel_size*2, channel_size*4,
            kernel_size=4, stride=2, padding=1
        )
        
        self.fc1 = nn.Linear((image_size//8)**2 * channel_size*4, xa_dim)

        self.fc2 = nn.Linear(xa_dim, xa_dim)
        
        # aux-classifier fc
        self.fc_classifier = nn.Linear(xa_dim, self.num_classes)
        
        # activation functions:
        self.softmax = nn.Softmax(dim=1)

        self.dropout = nn.Dropout(0.3)
        

    def forward(self, x):
        xa = self.forward_to_xa(x)
        classes_p, logits = self.forward_from_xa(xa)

        return classes_p, xa, logits  
    
    def forward_to_xa(self, x):
        xa = F.leaky_relu(self.conv1(x))
        xa = F.leaky_relu(self.conv2(xa))
        xa = F.leaky_relu(self.conv3(xa))

        xa = xa.view(xa.shape[0], (self.image_size//8)**2 * self.channel_size*4)

        xa = F.leaky_relu(self.fc1(xa))
        return xa

    def forward_from_xa(self, xa):
        xb = F.leaky_relu(self.fc2(xa))
        logits = self.fc_classifier(xb)        
        classes_p = self.softmax(logits)

        return classes_p, logits
    




# class Component(nn.Module, ABC):
#     def __init__(self, feature_extractor: nn.Module):
#         super().__init__()
        
        
#         self.feature = feature_extractor

#         self.optimizer = NotImplemented
#         self.lr_scheduler = NotImplemented

#     @abstractmethod
#     def forward(self, x):
#         pass

#     def setup_optimizer(self, optim_config):
#         self.optimizer = getattr(torch.optim, optim_config['type'])(
#             self.parameters(), **optim_config['options'])

#     def setup_lr_scheduler(self, lr_config):
#         self.lr_scheduler = getattr(torch.optim.lr_scheduler, lr_config['type'])(
#             self.optimizer, **lr_config['options'])

#     def _clip_grad_value(self, clip_value):
#         for group in self.optimizer.param_groups:
#             nn.utils.clip_grad_value_(group['params'], clip_value)

#     def _clip_grad_norm(self, max_norm, norm_type=2):
#         for group in self.optimizer.param_groups:
#             nn.utils.clip_grad_norm_(group['params'], max_norm, norm_type)

#     def clip_grad(self):
#         clip_grad_config = self.config['clip_grad']
#         if clip_grad_config['type'] == 'value':
#             self._clip_grad_value(**clip_grad_config['options'])
#         elif clip_grad_config['type'] == 'norm':
#             self._clip_grad_norm(**clip_grad_config['options'])
#         else:
#             raise ValueError('Invalid clip_grad type: {}'
#                              .format(clip_grad_config.type))

class SelfSup(nn.Module):
    def __init__(self , feature_extractor, projection_in_dim, projection_out_dim):
        super().__init__()
        self.projection = nn.Sequential(
            nn.Linear(projection_in_dim, projection_in_dim),
            nn.ReLU(),
            nn.Linear(projection_in_dim, projection_out_dim))
        self.feature = feature_extractor
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.transform = SelfSupTransform((32, 32, 3))
        self.to(self.device)

    def init_ntxent(self, batch_size):
        self.ntxent_loss = NTXentLoss(self.device, batch_size,
                                      0.5, True)
    def forward(self, x):
        return self.projection(self.feature(x))

    def ntxent(self, zis, zjs):
        return self.ntxent_loss(zis, zjs)

    def get_selfsup_loss(self, x):
        x1 = self.transform(x)
        x2 = self.transform(x)

        f1 = self.forward(x1)
        f2 = self.forward(x2)

        # normalize projection feature vectors
        f1 = F.normalize(f1, dim=1)
        f2 = F.normalize(f2, dim=1)

        loss = self.ntxent(f1, f2)
        return loss
    
class ResNetSelfSup(SelfSup):
    def __init__(self):
        resnet = models.resnet18(pretrained=False)
        projection_in_dim = resnet.fc.in_features
        
        resnet.fc = nn.Identity() # ignore fc layer
        super().__init__( resnet, projection_in_dim, 256)
           

def conv3x3(in_planes, out_planes, stride=1):
    return nn.Conv2d(in_planes, out_planes, kernel_size=3, stride=stride, padding=1, bias=False)

class ResNetcnll(nn.Module):
    def __init__(self, block, num_blocks, num_old_classes= 80, num_new_classes=10):
        super(ResNetcnll, self).__init__()
        self.in_planes = 64

        self.conv1 = conv3x3(3,64)
        self.bn1 = nn.BatchNorm2d(64)
        self.layer1 = self._make_layer(block, 64, num_blocks[0], stride=1)
        self.layer2 = self._make_layer(block, 128, num_blocks[1], stride=2)
        self.layer3 = self._make_layer(block, 256, num_blocks[2], stride=2)
        self.layer4 = self._make_layer(block, 512, num_blocks[3], stride=2)
        
        self.linear_orth = nn.Linear(512*block.expansion, num_new_classes)
        self.projection_head = nn.Linear(512*block.expansion, 128)
        self.bnl = nn.BatchNorm1d(128)
        self.liner_cls = nn.Linear(512*block.expansion, num_new_classes)

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                n = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
                m.weight.data.normal_(0, math.sqrt(2. / n))
            elif isinstance(m, nn.BatchNorm2d):
                m.weight.data.fill_(1)
                m.bias.data.zero_()
            elif isinstance(m, nn.Linear):
                nn.init.orthogonal(m.weight.data)   # Initializing with orthogonal rows

        self.g = nn.Sequential(
            nn.Linear(512*block.expansion, 1),
            nn.BatchNorm1d(1),
            nn.Sigmoid()
        )


    def _make_layer(self, block, planes, num_blocks, stride):
        strides = [stride] + [1]*(num_blocks-1)
        layers = []
        for stride in strides:
            layers.append(block(self.in_planes, planes, stride))
            self.in_planes = planes * block.expansion
        return nn.Sequential(*layers)

    def forward(self, x, lin=0, lout=5):
        out = x
        if lin < 1 and lout > -1:
            out = self.conv1(out)
            out = self.bn1(out)
            out = F.relu(out)
        if lin < 2 and lout > 0:
            out = self.layer1(out)
        if lin < 3 and lout > 1:
            out = self.layer2(out)
        if lin < 4 and lout > 2:
            out = self.layer3(out)
        if lin < 5 and lout > 3:
            out = self.layer4(out)
        if lout > 4:
            out = F.avg_pool2d(out, 4)
            out = out.view(out.size(0), -1)
            features = self.bnl(self.projection_head(out))

            cls_prob = self.liner_cls(out)
            warmup_prob = self.linear_orth(out)

        return features, warmup_prob, cls_prob

def norm(x):
    norm = torch.norm(x, p=2, dim=1)
    x = x / (norm.expand(1, -1).t() + .0001)
    return x

def ResNet18(num_classes=100):
    return ResNetcnll(PreActBlock, [2,2,2,2], num_old_classes= 80, num_new_classes=num_classes)

class PreActBlock(nn.Module):
    '''Pre-activation version of the BasicBlock.'''
    expansion = 1

    def __init__(self, in_planes, planes, stride=1):
        super(PreActBlock, self).__init__()
        self.bn1 = nn.BatchNorm2d(in_planes)
        self.conv1 = conv3x3(in_planes, planes, stride)
        self.bn2 = nn.BatchNorm2d(planes)
        self.conv2 = conv3x3(planes, planes)

        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != self.expansion*planes:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_planes, self.expansion*planes, kernel_size=1, stride=stride, bias=False)
            )

    def forward(self, x):
        out = F.relu(self.bn1(x))
        shortcut = self.shortcut(out)
        out = self.conv1(out)
        out = self.conv2(F.relu(self.bn2(out)))
        out += shortcut
        return out



class Resnet_plus(nn.Module):
    def __init__(self, image_size, xa_dim, num_classes = 10):
        # configurations
        super().__init__()
        self.image_size = image_size
        self.num_classes = num_classes
        
        # layers
        # self.features = resnet18_cbam(False)
        self.features = models.resnet18(pretrained=True)
        num_ftrs = self.features.fc.in_features
        self.features.fc = torch.nn.Linear(num_ftrs, 512)
        # self.features.fc = nn.Sequential(
        #     torch.nn.Dropout(0.5),
        #     torch.nn.Linear(num_ftrs, 1024),
        #     torch.nn.Dropout(0.2),
        #     torch.nn.Linear(1024, 512),
        #     torch.nn.Dropout(0.2),
        #     torch.nn.Linear(512, 256),
        #     torch.nn.Dropout(0.2),
        #     torch.nn.Linear(256, 128),
        #     torch.nn.Dropout(0.2),
        #     torch.nn.Linear(128, 512)
        # )

        
        channel_size = 512
        self.fc1 = nn.Linear(channel_size, xa_dim)
        self.fc2 = nn.Linear(xa_dim, xa_dim)
        # self.fc3 = nn.Linear(xa_dim, xa_dim)
        
        # aux-classifier fc
        self.fc_classifier = nn.Linear(xa_dim, self.num_classes)
        
        # activation functions:
        self.softmax = nn.Softmax(dim=1)

        self.dropout = nn.Dropout(0.3)

    def forward(self, x):
        xa = self.forward_to_xa(x)
        classes_p, logits = self.forward_from_xa(xa)

        return classes_p, xa, logits  
    
    def forward_to_xa(self, x):
        xa = self.features(x) # [N, 512]
        return xa

    def forward_from_xa(self, xa):
        xa = F.leaky_relu(self.fc1(xa))
        xb = F.leaky_relu(self.fc2(xa))
        logits = self.fc_classifier(xb)
        classes_p = self.softmax(logits)

        # xa = F.leaky_relu(self.fc1(xa))
        
        # logits = self.fc_classifier(xa)
        # # logits = self.dropout(logits1) 
        # classes_p = self.softmax(logits)

        # xa = F.leaky_relu(self.fc1(xa))
        # xb = F.leaky_relu(self.fc2(xa))
        # xc = F.leaky_relu(self.fc3(xb))
        # logits = self.fc_classifier(xc)
        # classes_p = self.softmax(logits)
        
        # logits1 = self.fc_classifier(xa)
        # # logits = self.dropout(logits1)         
        # classes_p = self.softmax(logits1)

        return classes_p, logits
    
class ResBlock(nn.Module):
    def __init__(self,inchannel,outchannel,stride=1):
        super(ResBlock, self).__init__()
        
        self.block_conv=nn.Sequential(
            nn.Conv2d(inchannel,outchannel,kernel_size=3,stride=stride,padding=1),
            nn.BatchNorm2d(outchannel),
            nn.ReLU(),
            # nn.MaxPool2d(2),
            nn.Conv2d(outchannel,outchannel,kernel_size=3,stride=1,padding=1),
            nn.BatchNorm2d(outchannel)
        )

        # shortcut 
        
        self.shortcut = nn.Sequential()
        if stride != 1 or inchannel != outchannel:
            self.shortcut = nn.Sequential(
                
                
                nn.Conv2d(inchannel, outchannel, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(outchannel)
            )

    def forward(self,x):
        out1=self.block_conv(x)
        out2=self.shortcut(x)+out1
        out2=F.relu(out2) 
        return out2



class ResNet_18(nn.Module):
    def __init__(self,ResBlock,num_classes):
        super(ResNet_18, self).__init__()

        self.in_channels = 64 
        
        self.conv1=nn.Sequential(
            # (n-f+2*p)/s+1,n=28,n=32
            # nn.Conv2d(in_channels=3,out_channels=64,kernel_size=7,stride=2,padding=3),
            nn.Conv2d(in_channels=3, out_channels=64, kernel_size=3, stride=1, padding=1), #64
            nn.BatchNorm2d(64),
            nn.ReLU(),
            # nn.MaxPool2d(kernel_size=3,stride=2,padding=1)
            nn.MaxPool2d(kernel_size=1, stride=1, padding=0) #64
            # nn.Dropout(0.25)
        )

        self.layer1=self.make_layer(ResBlock,64,2,stride=1) #64
        self.layer2 = self.make_layer(ResBlock, 128, 2, stride=2) #32
        self.layer3 = self.make_layer(ResBlock, 256, 2, stride=2) #16
        self.layer4 = self.make_layer(ResBlock, 512, 2, stride=2) #8


        self.avgpool = nn.AdaptiveAvgPool2d((1, 1)) 
                                                    
        # self.linear=nn.Linear(2*2*512,512)
        # self.linear2=nn.Linear(512,100)

        self.linear=nn.Linear(512*1*1,num_classes)

        self.dropout = nn.Dropout(0.3)

    
    def make_layer(self, block, out_channels, num_blocks, stride):
        strides = [stride] + [1] * (num_blocks - 1)
        layers = []
        for stride in strides:
            layers.append(block(self.in_channels, out_channels, stride))
            self.in_channels = out_channels
        return nn.Sequential(*layers)

    def forward(self, x):
        x=self.conv1(x)
        # x=self.dropout(x)
        x=self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x=self.avgpool(x)
        x = x.view(x.size(0), -1)
        x=self.linear(x)
        # x=self.dropout(x)

        return x
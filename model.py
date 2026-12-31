"""ResNet18-compatible encoder and case-level multi-plane aggregation.

Architecture: He et al. CVPR2016; checkpoint layout compatible with the
PyTorch torchvision ResNet18 IMAGENET1K_V1 release. No torchvision dependency.
"""
import math
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


class Block(nn.Module):
    def __init__(self, cin, cout, stride=1):
        super().__init__()
        self.conv1=nn.Conv2d(cin,cout,3,stride,1,bias=False);self.bn1=nn.BatchNorm2d(cout)
        self.relu=nn.ReLU(inplace=True)
        self.conv2=nn.Conv2d(cout,cout,3,1,1,bias=False);self.bn2=nn.BatchNorm2d(cout)
        self.downsample=nn.Sequential(nn.Conv2d(cin,cout,1,stride,bias=False),nn.BatchNorm2d(cout)) if stride!=1 or cin!=cout else None

    def forward(self,x):
        skip=x if self.downsample is None else self.downsample(x)
        y=self.relu(self.bn1(self.conv1(x)));y=self.bn2(self.conv2(y))
        return self.relu(y+skip)


class ResNet18(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1=nn.Conv2d(3,64,7,2,3,bias=False);self.bn1=nn.BatchNorm2d(64)
        self.relu=nn.ReLU(inplace=True);self.maxpool=nn.MaxPool2d(3,2,1)
        self.layer1=nn.Sequential(Block(64,64),Block(64,64))
        self.layer2=nn.Sequential(Block(64,128,2),Block(128,128))
        self.layer3=nn.Sequential(Block(128,256,2),Block(256,256))
        self.layer4=nn.Sequential(Block(256,512,2),Block(512,512))
        self.avgpool=nn.AdaptiveAvgPool2d(1);self.fc=nn.Linear(512,1000)
        for m in self.modules():
            if isinstance(m,nn.Conv2d): nn.init.kaiming_normal_(m.weight,mode='fan_out',nonlinearity='relu')
            elif isinstance(m,nn.BatchNorm2d): nn.init.ones_(m.weight);nn.init.zeros_(m.bias)

    def forward(self,x):
        x=self.maxpool(self.relu(self.bn1(self.conv1(x))))
        for layer in (self.layer1,self.layer2,self.layer3,self.layer4): x=layer(x)
        return self.avgpool(x).flatten(1)


class MultiPlaneClassifier(nn.Module):
    def __init__(self, protocol, weights_path=None):
        super().__init__()
        self.protocol=protocol;self.encoder=ResNet18()
        if weights_path is not None:
            weights=torch.load(weights_path,map_location='cpu',weights_only=True)
            self.encoder.load_state_dict(weights,strict=True)
        self.encoder.fc=nn.Identity()
        hidden=protocol['model']['attention_hidden']
        self.attention=nn.ModuleList([nn.Sequential(nn.Linear(512,hidden),nn.Tanh(),nn.Linear(hidden,1)) for _ in range(3)])
        self.head=nn.Sequential(nn.Linear(1536,protocol['model']['head_hidden']),nn.ReLU(),
            nn.Dropout(protocol['model']['dropout']),nn.Linear(protocol['model']['head_hidden'],1))
        self.encoder_active=True

    def train(self,mode=True):
        super().train(mode)
        for m in self.encoder.modules():
            if isinstance(m,nn.BatchNorm2d): m.eval()
        return self

    def set_encoder_active(self,active):
        self.encoder_active=active
        for p in self.encoder.parameters(): p.requires_grad_(active)

    def features(self,x):
        # x: slice batch, one CT channel in [-1,1]. No central crop.
        c=self.protocol['input'];target=c['long_side'];canvas=c['canvas_size']
        h,w=x.shape[-2:];scale=target/max(h,w)
        nh,nw=max(1,round(h*scale)),max(1,round(w*scale))
        x=F.interpolate(x,size=(nh,nw),mode='bilinear',align_corners=False,antialias=True)
        top=(canvas-nh)//2;left=(canvas-nw)//2
        x=F.pad(x,(left,canvas-nw-left,top,canvas-nh-top),value=-1.)
        return x

    def encode_chunk(self,x,angle):
        x=self.features(x)
        if angle:
            a=math.radians(angle)
            theta=x.new_tensor([[math.cos(a),-math.sin(a),0],[math.sin(a),math.cos(a),0]])
            grid=F.affine_grid(theta.unsqueeze(0).expand(len(x),-1,-1),x.shape,align_corners=False)
            x=F.grid_sample(x+1.,grid,align_corners=False,mode='bilinear',padding_mode='zeros')-1.
        x=((x+1.)*.5).expand(-1,3,-1,-1)
        mean=x.new_tensor(self.protocol['input']['imagenet_mean']).view(1,3,1,1)
        std=x.new_tensor(self.protocol['input']['imagenet_std']).view(1,3,1,1)
        return self.encoder((x-mean)/std)

    def forward(self,planes,angles=None,return_attention=False):
        if len(planes)!=3: raise ValueError('EXACTLY_THREE_PLANES_REQUIRED')
        angles=angles or [0.,0.,0.];vectors=[];attention=[]
        device=next(self.parameters()).device
        for j,stack in enumerate(planes):
            if stack.ndim!=4 or stack.shape[1]!=1 or len(stack)==0: raise ValueError('BAD_PLANE_SHAPE')
            chunks=[]
            for x in stack.split(self.protocol['model']['chunk_slices']):
                x=x.to(device=device,dtype=torch.float32)
                if self.training and self.encoder_active and self.protocol['model']['activation_checkpointing']:
                    # Bind angle now: backward recomputation must not capture a later loop index.
                    angle=float(angles[j])
                    chunks.append(checkpoint(lambda t,a=angle:self.encode_chunk(t,a),x,use_reentrant=False))
                elif self.training and not self.encoder_active:
                    with torch.no_grad(): chunks.append(self.encode_chunk(x,float(angles[j])))
                else: chunks.append(self.encode_chunk(x,float(angles[j])))
            f=torch.cat(chunks);w=self.attention[j](f).softmax(dim=0)
            vectors.append((w*f).sum(0));attention.append(w.flatten())
        logit=self.head(torch.cat(vectors).unsqueeze(0)).reshape(())
        return (logit,attention) if return_attention else logit

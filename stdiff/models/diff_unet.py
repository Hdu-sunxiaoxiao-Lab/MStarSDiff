"""
Modified from https://github.com/WeilunWang/SinDiffusion/tree/main/guided_diffusion
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import logging
from einops import rearrange
from torchdiffeq import odeint_adjoint as odeint
from torchsde import sdeint_adjoint as sdeint
from omegaconf import open_dict

# 添加logger
logger = logging.getLogger(__name__)

'''
主模型类，整合了运动编码器和扩散UNet
'''
class DiffModel(nn.Module):
    def __init__(self, int_cfg, motion_encoder_cfg, diff_unet_cfg, encoder_type='base', num_cloud_types=10):
        super().__init__()
        self.sde = int_cfg.sde
        self.int_cfg = int_cfg
        self.motion_encoder_cfg = motion_encoder_cfg
        self.diff_unet_cfg = diff_unet_cfg
        self.encoder_type = encoder_type

        self.learn_diff_image = self.motion_encoder_cfg.learn_diff_image
        n_downs = self.motion_encoder_cfg.n_downs
        image_size = self.motion_encoder_cfg.image_size
        H = W = int(image_size/(2**n_downs))
        
        # 创建运动编码器以获取实际的输出通道数
        if encoder_type == 'base':
            temp_encoder = MotionEncoder(self.motion_encoder_cfg)
        elif encoder_type == 'cloud_aware':
            temp_encoder = CloudTypeAwareMotionEncoder(self.motion_encoder_cfg, num_cloud_types)
        elif encoder_type == 'multi_scale':
            temp_encoder = MultiScaleMotionEncoder(self.motion_encoder_cfg)
        elif encoder_type == 'cloud_multi_scale':
            temp_encoder = CloudTypeMultiScaleMotionEncoder(self.motion_encoder_cfg, num_cloud_types)
        else:
            raise ValueError(f"Unknown encoder_type: {encoder_type}")
            
        # 获取实际的输出通道数
        motion_C = temp_encoder.out_channels
        self.motion_feature_size = (motion_C, H, W)

        # 根据类型选择不同的运动编码器
        if encoder_type == 'base':
            self.motion_encoder = MotionEncoder(self.motion_encoder_cfg)
        elif encoder_type == 'cloud_aware':
            self.motion_encoder = CloudTypeAwareMotionEncoder(self.motion_encoder_cfg, num_cloud_types)
        elif encoder_type == 'multi_scale':
            self.motion_encoder = MultiScaleMotionEncoder(self.motion_encoder_cfg)
        elif encoder_type == 'cloud_multi_scale':
            self.motion_encoder = CloudTypeMultiScaleMotionEncoder(self.motion_encoder_cfg, num_cloud_types)
        else:
            raise ValueError(f"Unknown encoder_type: {encoder_type}")
            
        self.conv_gru_cell = ConvGRUCell(motion_C, motion_C, kernel_size = 3, stride = 1, padding = 1)
        
        #add missing configuration to the diff_unet_cfg
        with open_dict(self.diff_unet_cfg):
            self.diff_unet_cfg.image_size = H 
            self.diff_unet_cfg.in_channels = motion_C
            self.diff_unet_cfg.hidden_channels = motion_C

        self.diff_unet = DiffUnet(diff_unet_cfg, int_cfg, self.motion_feature_size)
        with open('debug.txt', 'a') as f:
            num_p_me, num_p_diff, num_p_gru = self.num_parameters()
            print(num_p_me, num_p_diff, num_p_gru, file = f)


    '''
    用于编码观察到的视频帧序列，提取上下文运动特征
    '''
    def context_encode(self, Vo, idx_o, cloud_types=None):
        """
        :param Vo: (N, To, C, H, W)
        :param idx_o: (To, )
        :param cloud_types: (N, To, H, W) or None - 每个样本的每一帧都有对应的云类型数据
        """
        # 如果启用 learn_diff_image，则计算相邻帧之间的差值作为输入
        if self.learn_diff_image:
            assert Vo.shape[1] >= 2, "invalid number of past frames"
            diff_images = Vo[:, 1:, ...] - Vo[:, 0:-1, ...] #(N, To-1, C, H, W)
            
            # 处理云类型数据，如果是差分图像，则只需要To-1帧的云类型数据
            if cloud_types is not None:
                # 云类型数据形状为(N, To, H, W)，差分图像只需要后To-1帧的云类型
                diff_cloud_types = cloud_types[:, :-1, ...]  # (N, To-1, H, W)
            else:
                diff_cloud_types = None
            h = self.condition_enc(diff_images, diff_cloud_types) #(N, To-1, C, H, W)
        else:
            #extract all the visual featurs of Vo by then encoder
            h = self.condition_enc(Vo, cloud_types)

        # h为编码输出结果
        # 通过 conv_gru_cell 递归更新运动特征
        # 确保初始隐藏状态的通道数与h的通道数匹配
        C, H, W = self.motion_feature_size
        m = torch.zeros((Vo.shape[0], C, H, W), device=h.device)
        
        #update m given the first observed frame conditional feature
        m = self.conv_gru_cell(h[:, 0, ...], m)

        #recurrently calculate the context motion feature by GRU
        To = h.shape[1]
        for i in range(1, To):
            #integrate by ode/sde
            #m = odeint(self.diff_unet, m, idx_o[i-1:i+1])[-1, ...]
            m = self.conv_gru_cell(h[:, i, ...], m)

        # 确保输出是连续的
        if not m.is_contiguous():
            m = m.contiguous()
            
        return m


    '''
    用于预测未来的运动特征 SDE(随机微分方程)
    dx(t) = f(x(t), t)dt + g(x(t), t)dW(t)
    f(x(t), t) 是漂移项(drift term)，描述确定性变化
    g(x(t), t) 是扩散项(diffusion term)，描述随机性变化
    dW(t) 是维纳过程(布朗运动)的增量
    f方法通过神经网络计算漂移 g方法通过另一个神经网络计算扩散
    
    通过上下文运动特m_context 未来帧的时间索引 idx_p 使用 torchsde.sdeint 对SDE进行数值积分
    输出 未来时刻的运动特征序列 m_future
    
    举个例子
    1 差分图像计算
    diff_frame_1 = frame_2 - frame_1  (第1个差分帧)
    diff_frame_2 = frame_3 - frame_2  (第2个差分帧)
    ...
    diff_frame_9 = frame_10 - frame_9 (第9个差分帧)
    2 特征提取
    feature_1, feature_2, ..., feature_9
    3 递归更新
    m_context (包含前10帧的整体运动信息)
    
    假设我们要从时间10预测到时间20：
    1 初始状态：m_context（时间10的运动特征）
    2 时间步进：
        时间10→11：m_11 = m_10 + f(m_10, 10)*dt + g(m_10, 10)*dW(10)
        时间11→12：m_12 = m_11 + f(m_11, 11)*dt + g(m_11, 11)*dW(11)
        ...
        时间19→20：m_20 = m_19 + f(m_19, 19)*dt + g(m_19, 19)*dW(19)
    3 m_future = [m_11, m_12, m_13, ..., m_20]
    
    优势
    多次运行相同的预测过程，由于随机项 dW(t) 的存在，我们会得到略有不同的结果
    它能够捕捉视频内容的随机性和多样性，而不仅仅是单一的确定性预测
    与现实世界的对应
    动作虽然有规律，但每次走路都会有细微差别，使得预测结果更加真实和多样化
    '''
    def future_predict(self, m_context, idx_p):
        """
        :param m_context: (N, C, H, W)
        :param idx_p: (Tp+1, ), first element is the index of the motion context feature, i.e., last index of observed frames
        Return:
            m_future: (Tp, N, C, H, W)
        """
        # 支持ODE(常微分方程)和SDE(随机微分方程)两种积分方式 使用 torchdiffeq 或 torchsde 库进行数值积分
        if self.sde:
            N, C, H, W = m_context.shape
            m_future = sdeint(self.diff_unet, m_context.flatten(1), idx_p, 
                              method = self.int_cfg.method, dt=self.int_cfg.sde_options.dt,
                              rtol = self.int_cfg.sde_options.rtol, atol = self.int_cfg.sde_options.atol,
                              adaptive = self.int_cfg.sde_options.adaptive) #(t, N, C*H*W)
            m_future = rearrange(m_future, 't N (C H W) -> t N C H W', C = C, H = H, W = W)
        else:
            m_future = odeint(self.diff_unet, m_context, idx_p, method = self.int_cfg.method, options = self.int_cfg.ode_options)
            #m_future = odeint(self.diff_unet, m_context, idx_p, method = 'dopri5', rtol=1e-3, atol=1e-4)
        
        m_future = m_future[1:, ...]
        
        # 确保输出是连续的
        if not m_future.is_contiguous():
            m_future = m_future.contiguous()
            
        return m_future

    '''
    上下文 运动编码 调 motion_encoder 函数
    '''
    def condition_enc(self, x, cloud_types=None):
        #x: (N, To, C, H, W)
        #encode the input x by a CNN encoder
        N, To, _, _, _ = x.shape
        x = x.flatten(0, 1)
        
        # 如果提供了云类型信息，则传递给编码器
        if cloud_types is not None:
            cloud_types_expanded = cloud_types.flatten(0, 1)
            # 检查motion_encoder是否支持cloud_types参数
            if isinstance(self.motion_encoder, (CloudTypeAwareMotionEncoder, CloudTypeMultiScaleMotionEncoder)):
                x = self.motion_encoder(x, cloud_types_expanded)
            else:
                # 基础MotionEncoder不支持cloud_types参数，忽略该参数
                x = self.motion_encoder(x)
        else:
            x = self.motion_encoder(x)
            
        x = x.reshape(N, To, *x.shape[1:])
        return x

    '''
    获取模型参数量
    '''
    def num_parameters(self):
        num_p_me = sum(p.numel() for p in self.motion_encoder.parameters() if p.requires_grad)
        num_p_diff = sum(p.numel() for p in self.diff_unet.parameters() if p.requires_grad)
        num_p_gru = sum(p.numel() for p in self.conv_gru_cell.parameters() if p.requires_grad)
        return num_p_me, num_p_diff, num_p_gru



'''
实现了扩散过程中的UNet架构，用于建模运动特征的演化过程，实现SDE
'''
class DiffUnet(nn.Module):
    def __init__(self, diff_unet_cfg, int_cfg, motion_feature_size):
        super().__init__()
        self.nonlienar = diff_unet_cfg.nonlinear
        self.n_layers = diff_unet_cfg.n_layers
        self.in_channels = diff_unet_cfg.in_channels
        self.out_channels = self.in_channels
        self.hidden_channels = diff_unet_cfg.hidden_channels
        
        self.int_cfg = int_cfg
        # 使用 OdeSdeFuncNet 作为函数网络 包含 f 和 g 方法分别处理SDE的漂移(drift)和扩散(diffusion)项
        self.diff_unet_f = OdeSdeFuncNet(self.in_channels, self.hidden_channels, self.out_channels, self.n_layers, self.nonlienar)
        self.diff_unet_g = None
        self.sde = int_cfg.sde
        if self.sde:
            self.diff_unet_g = OdeSdeFuncNet(self.in_channels, self.hidden_channels, self.out_channels, self.n_layers, self.nonlienar)
            self.noise_type = self.int_cfg.sde_options.noise_type #must specify noise type and sde type for torchsde
            self.sde_type = self.int_cfg.sde_options.sde_type

        self.motion_feature_size = motion_feature_size
    
    def forward(self, t, x):
        """
        Only used for the ode
        """
        return self.diff_unet_f(x)
    
    def f(self, t, x):
        """
        only used for sde
        """
        C, H, W = self.motion_feature_size
        x = rearrange(x, 'N (C H W) -> N C H W', C = C, H = H, W = W)
        x = self.diff_unet_f(x)

        return x.flatten(1)

    def g(self, t, x):
        """
        only used for sde
        """
        C, H, W = self.motion_feature_size
        x = rearrange(x, 'N (C H W) -> N C H W', C = C, H = H, W = W)
        x = self.diff_unet_g(x)
        x = F.tanh(x)

        return x.flatten(1)

'''
简单的卷积神经网络，用于实现ODE/SDE中的函数
'''
class OdeSdeFuncNet(nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels, n_layers, nonlinear = 'Tanh'):
        super().__init__()
        if nonlinear == 'tanh':
            nonlinear_layer = nn.Tanh()
        else:
            raise NotImplementedError("Nonlinear layer is not supported")
        layers = []
        layers.append(nn.Conv2d(in_channels, hidden_channels, 3, 1, 1))
        for i in range(n_layers):
            layers.append(nonlinear_layer)
            layers.append(nn.Conv2d(hidden_channels, hidden_channels, 3, 1, 1))
        layers.append(nonlinear_layer)
        layers.append(zero_module(nn.Conv2d(hidden_channels, out_channels, 3, 1, 1)))

        self.net = nn.Sequential(*layers)
    
    def forward(self, x):
        """
        To Do: condition on diffusion time_steps
        """
        return self.net(x)


'''
实现了一个ConvGRU单元，用于递归处理运动特征，生成最终运动线索
'''
class ConvGRUCell(nn.Module):
    def __init__(self, in_channels, hidden_channels, kernel_size=3, stride=1, padding=1):
        super().__init__()
        self.in_channels = in_channels
        self.hidden_channels = hidden_channels
        self.kernel_size = kernel_size

        # 创建主网络层
        self.GateConv = nn.Conv2d(
            hidden_channels + hidden_channels, 
            2 * hidden_channels, 
            kernel_size=kernel_size, 
            stride=stride, 
            padding=padding
        )
        self.NewStateConv = nn.Conv2d(
            hidden_channels + hidden_channels, 
            hidden_channels, 
            kernel_size=kernel_size, 
            stride=stride, 
            padding=padding
        )
        
        # 为输入和隐藏状态创建适配层（如果需要）
        # 使用可学习的1x1卷积进行通道适配
        if in_channels != hidden_channels:
            self.input_adapter = nn.Conv2d(
                in_channels, 
                hidden_channels, 
                kernel_size=1,
                bias=False
            )
            self.input_norm = nn.BatchNorm2d(hidden_channels)
        else:
            self.input_adapter = None
            self.input_norm = None
            
        # 为隐藏状态创建适配层（如果需要）
        # 我们不在此处创建隐藏状态适配器，而是在forward中动态创建
        self.hidden_adapter = None
            
        # 初始化参数
        self._reset_parameters()

    def _reset_parameters(self):
        """使用Xavier初始化来初始化卷积层"""
        for m in [self.GateConv, self.NewStateConv]:
            if m is not None:
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
                    
        if self.input_adapter is not None:
            nn.init.xavier_uniform_(self.input_adapter.weight)
            if hasattr(self, 'input_norm') and self.input_norm is not None:
                nn.init.ones_(self.input_norm.weight)
                nn.init.zeros_(self.input_norm.bias)

    def forward(self, inputs, prev_h):
        """
        inputs: (N, in_channels, H, W)
        Return:
            new_h: (N, hidden_channels, H, W)
        """
        # 适配输入通道数以匹配隐藏状态通道数
        if self.input_adapter is not None:
            inputs = self.input_adapter(inputs)
            if self.input_norm is not None:
                inputs = self.input_norm(inputs)
            inputs = F.relu(inputs)
            
        # 确保prev_h的通道数与期望的一致
        if prev_h.shape[1] != self.hidden_channels:
            # 创建适配层（在设备上）
            adapter = nn.Conv2d(
                prev_h.shape[1], 
                self.hidden_channels, 
                kernel_size=1,
                bias=False
            ).to(inputs.device)
            
            # 如果有批归一化层
            norm = nn.BatchNorm2d(self.hidden_channels).to(inputs.device)
            prev_h = adapter(prev_h)
            prev_h = norm(prev_h)
            prev_h = F.relu(prev_h)
        
        # 确保空间尺寸一致
        if inputs.shape[2:] != prev_h.shape[2:]:
            # 调整prev_h的空间尺寸以匹配inputs
            prev_h = F.interpolate(
                prev_h, 
                size=inputs.shape[2:], 
                mode='bilinear', 
                align_corners=False
            )
        
        # 确保通道数正确后再进行拼接
        assert inputs.shape[1] == self.hidden_channels, f"输入通道数 {inputs.shape[1]} 不匹配期望的 {self.hidden_channels}"
        assert prev_h.shape[1] == self.hidden_channels, f"隐藏状态通道数 {prev_h.shape[1]} 不匹配期望的 {self.hidden_channels}"
        
        # 计算门控
        combined = torch.cat((inputs, prev_h), dim=1)
        gates = self.GateConv(combined)
        
        u, r = torch.split(gates, self.hidden_channels, dim=1)
        u = torch.sigmoid(u)
        r = torch.sigmoid(r)
        
        # 计算候选状态
        h_tilde = torch.tanh(
            self.NewStateConv(torch.cat((inputs, r * prev_h), dim=1))
        )
        
        # 更新状态
        new_h = (1 - u) * prev_h + u * h_tilde
        
        return new_h


'''
运动编码器，用于根据帧差分，提取运动特征
多层卷积和池化操作
逐步增加通道数，减小空间尺寸
输出高维特征表示
'''
class MotionEncoder(nn.Module):
    """
    Modified from
    https://github.com/sunxm2357/mcnet_pytorch/blob/master/models/networks.py
    """
    def __init__(self, motion_encoder_cfg):
        super().__init__()

        self.input_dim = motion_encoder_cfg.in_channels
        self.ch = motion_encoder_cfg.model_channels
        self.n_downs = motion_encoder_cfg.n_downs
    
        model = []
        model += [nn.Conv2d(self.input_dim, self.ch, 5, padding = 2)]
        model += [nn.ReLU()]
        
        
        ch = self.ch
        for _ in range(self.n_downs - 1):
            model += [nn.MaxPool2d(2)]
            model += [nn.Conv2d(ch, ch * 2, 5, padding = 2)]
            model += [nn.ReLU()]
            ch *= 2
        
        model += [nn.MaxPool2d(2)]
        model += [nn.Conv2d(ch, ch * 2, 7, padding = 3)]
        model += [nn.ReLU()]
        
        self.model = nn.Sequential(*model)
        # 保存输出通道数
        self.out_channels = ch * 2
    
    def forward(self, x):
        """
        x: (N, C, H, W)
        out: (N, C*(2^n_downs), H//(2^n_downs), W//(2^n_downs))
        """
        #TO DO: condition on diffferent diffusion timesteps
        out = self.model(x)
        return out


# 添加一个新的云类型感知运动编码器
class CloudTypeAwareMotionEncoder(nn.Module):
    """
    云类型感知的运动编码器
    """
    def __init__(self, motion_encoder_cfg, num_cloud_types=10):
        super().__init__()
        self.num_cloud_types = num_cloud_types
        
        # 基础编码器（与原来相同）
        self.input_dim = motion_encoder_cfg.in_channels
        self.ch = motion_encoder_cfg.model_channels
        self.n_downs = motion_encoder_cfg.n_downs
        
        # 基础特征提取网络
        model = []
        model += [nn.Conv2d(self.input_dim, self.ch, 5, padding=2)]
        model += [nn.ReLU()]
        
        ch = self.ch
        for _ in range(self.n_downs - 1):
            model += [nn.MaxPool2d(2)]
            model += [nn.Conv2d(ch, ch * 2, 5, padding=2)]
            model += [nn.ReLU()]
            ch *= 2
        
        model += [nn.MaxPool2d(2)]
        model += [nn.Conv2d(ch, ch * 2, 7, padding=3)]
        model += [nn.ReLU()]
        
        self.base_model = nn.Sequential(*model)
        # 保存输出通道数
        self.out_channels = ch * 2
        
        # 云类型嵌入
        self.cloud_type_embedding = nn.Embedding(num_cloud_types, 32)  # 使用较小的嵌入维度
        
        # 云类型条件调整层
        final_channels = self.out_channels
        self.cloud_type_adjust = nn.Sequential(
            nn.Conv2d(final_channels + 32, final_channels, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(final_channels, final_channels, 3, padding=1)
        )
        # 在__init__中添加
        self.residual_conv = nn.Conv2d(final_channels, final_channels, 1)
    
    def forward(self, x, cloud_types=None):
        """
        x: (N, C, H, W)
        cloud_types: (N, H, W) - 每个像素的云类型标签
        out: (N, C*(2^n_downs), H//(2^n_downs), W//(2^n_downs))
        """
        # 基础特征提取
        base_features = self.base_model(x)
        
        # 如果提供了云类型信息，则进行条件调整
        if cloud_types is not None:
            # 获取云类型嵌入 (N, H, W) -> (N, embed_dim, H, W)
            cloud_embed = self.cloud_type_embedding(cloud_types)
            
            # 上采样云类型嵌入到特征图大小
            cloud_embed_upsampled = F.interpolate(
                cloud_embed.permute(0, 3, 1, 2), 
                size=base_features.shape[2:], 
                mode='bilinear', align_corners=False
            )
            # 将基础特征和云类型信息拼接
            combined_features = torch.cat([base_features, cloud_embed_upsampled], dim=1)
            # 调整特征
            adjusted_features = self.cloud_type_adjust(combined_features)
            # 添加残差连接
            residual = self.residual_conv(base_features)
            output_features = adjusted_features + residual
            return output_features
        
        return base_features

"""
#Spatial Fourier feature
class NRMLP(nn.Module):
    def __init__(self, out_channels, dim_x = 2, d_model = 64, MLP_layers = 4, scale = 10, fix_B = False):

        Modified based on https://github.com/tancik/fourier-feature-networks/blob/master/Demo.ipynb
        The output layer is moved to the "PosFeatFuser"
  
        super().__init__()
        self.scale = scale
        self.dim_x = dim_x
        self.out_channels = out_channels
        self.MLP_layers = MLP_layers
        self.d_model = d_model
        self.fix_B = fix_B
        
        self.MLP = []

        self.mapping_fn = self.gaussian_mapping
        self.MLP.append(nn.Linear(2*self.d_model, self.d_model))
        if self.fix_B:
            self.register_buffer('B', torch.normal(mean = 0, std = 1.0, size = (self.d_model, self.dim_x)) * self.scale)
        else:
            #Default init for Linear is uniform distribution, would not produce a result as good as gaussian initialization
            #self.B = nn.Linear(self.dim_x, self.d_model, bias = False)
            self.B = nn.Parameter(torch.normal(mean = 0, std = 1.0, size = (self.d_model, self.dim_x)) * self.scale, requires_grad = True)
            
            #Init B with normal distribution or constant would produce much different result.
            #self.B = nn.Parameter(torch.ones(self.d_model, self.dim_x), requires_grad = True)
        
        self.MLP.append(nn.ReLU())
        for i in range(self.MLP_layers - 2):
            self.MLP.append(nn.Linear(self.d_model, self.d_model))
            self.MLP.append(nn.ReLU())
        
        self.MLP = nn.Sequential(*self.MLP)
        self.mlp_beta = nn.Linear(self.d_model, out_channels)

    def forward(self, x):

        Args:
            x: (N, d), N denotes the number of elements (coordinates)
        Return:
            out: (N, out_channels)

        x = self.mapping_fn(x)
        x = self.MLP(x)
        beta = self.mlp_beta(x)
        
        return beta
        

    def gaussian_mapping(self, x):

        Args:
            x: (N, d), N denotes the number of elements (coordinates)
            B: (m, d)

        proj = (2. * float(math.pi) * x) @ self.B.T
        #proj = self.B(2. * float(math.pi) * x)
        out = torch.cat([torch.cos(proj), torch.sin(proj)], dim=-1)

        return out


def CoorGenerator(h_list, w_list, max_H, max_W):

    The h/w/t index starts with 0
    Args:
        h_list: list of h coordinates, Tensor with shape (H,)
        w_list: list of w coordinates, Tensor with shape (W,)
    Returns:
        coor: Tensor with shape (H*W, 2), for the last dim, the coordinate order is (h, w)

    assert torch.max(h_list) <= max_H and torch.min(h_list) >= 0., "Invalid H coordinates"
    assert torch.max(w_list) <= max_W and torch.min(w_list) >= 0., "Invalid W coordinates"

    norm_h_list = h_list/max_H
    norm_w_list = w_list/max_W

    hvv, wvv = torch.meshgrid(norm_h_list, norm_w_list)
    s_coor = torch.stack([hvv, wvv], dim=-1)

    return s_coor.flatten(0, 1)
"""
def zero_module(module):
    """
    Zero out the parameters of a module and return it.
    """
    for p in module.parameters():
        p.detach().zero_()
    return module

def create_diff_model(
    cfg
):
    motion_encoder_cfg = cfg.CDVP.DiffNet.MotionEncoder
    int_cfg = cfg.CDVP.DiffNet.Int
    diff_unet_cfg = cfg.CDVP.DiffNet.DiffUnet
    
    # 获取编码器类型和云类型数量（如果有的话）
    encoder_type = getattr(cfg.CDVP.DiffNet.MotionEncoder, 'encoder_type', 'base')
    num_cloud_types = getattr(cfg.CDVP.DiffNet.MotionEncoder, 'num_cloud_types', 10)

    return DiffModel(int_cfg, motion_encoder_cfg, diff_unet_cfg, encoder_type, num_cloud_types)

# 添加多分辨率特征提取的运动编码器
class MultiScaleMotionEncoder(nn.Module):
    def __init__(self, motion_encoder_cfg):
        super().__init__()
        # 基础编码器
        self.input_dim = motion_encoder_cfg.in_channels
        self.ch = motion_encoder_cfg.model_channels
        self.n_downs = motion_encoder_cfg.n_downs
        
        # 基础特征提取网络
        model = []
        model += [nn.Conv2d(self.input_dim, self.ch, 5, padding=2)]
        model += [nn.ReLU()]
        
        ch = self.ch
        for _ in range(self.n_downs - 1):
            model += [nn.MaxPool2d(2)]
            model += [nn.Conv2d(ch, ch * 2, 5, padding=2)]
            model += [nn.ReLU()]
            ch *= 2
        
        model += [nn.MaxPool2d(2)]
        model += [nn.Conv2d(ch, ch * 2, 7, padding=3)]
        model += [nn.ReLU()]
        
        self.base_model = nn.Sequential(*model)
        # 保存输出通道数
        self.out_channels = ch * 2
        
        # 多尺度特征提取分支
        final_channels = self.out_channels
        self.scale_branches = nn.ModuleList([
            nn.Sequential(  # 原始分辨率
                nn.Conv2d(final_channels, 64, 3, padding=1),
                nn.ReLU()
            ),
            nn.Sequential(  # 1/2分辨率
                nn.Conv2d(final_channels, 64, 3, padding=1),
                nn.ReLU(),
                nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False)
            ),
            nn.Sequential(  # 1/4分辨率
                nn.Conv2d(final_channels, 64, 3, padding=1),
                nn.ReLU(),
                nn.Upsample(scale_factor=4, mode='bilinear', align_corners=False)
            )
        ])
        
        # 注意力机制用于融合多尺度特征
        self.attention_fusion = nn.Sequential(
            nn.Conv2d(64 * 3, 64 * 3, 1),  # 1x1卷积生成注意力权重
            nn.Sigmoid()
        )
        
        # 特征融合模块
        self.fusion = nn.Sequential(
            nn.Conv2d(64 * 3, final_channels, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(final_channels, final_channels, 1)  # 使用1x1卷积减少参数
        )
        
    def forward(self, x):
        # 基础编码
        base_features = self.base_model(x)  # (N, C, H, W)
        
        # 多尺度处理
        multi_scale_features = []
        for branch in self.scale_branches:
            scale_feature = branch(base_features)
            # 确保尺寸一致
            if scale_feature.shape[2:] != base_features.shape[2:]:
                scale_feature = F.interpolate(scale_feature, size=base_features.shape[2:], mode='bilinear', align_corners=False)
            multi_scale_features.append(scale_feature)
        
        # 使用注意力机制融合特征
        fused_features = torch.cat(multi_scale_features, dim=1)
        attention_weights = self.attention_fusion(fused_features)
        weighted_features = fused_features * attention_weights
        output_features = self.fusion(weighted_features)
        
        # 添加残差连接确保梯度流动
        if output_features.shape == base_features.shape:
            output_features = output_features + base_features
            
        return output_features


# 结合云类型和多分辨率特征的编码器
class CloudTypeMultiScaleMotionEncoder(nn.Module):
    """
    结合云类型信息的多尺度运动编码器
    """
    def __init__(self, motion_encoder_cfg, num_cloud_types=10):
        super().__init__()
        self.num_cloud_types = num_cloud_types
        
        # 基础编码器
        self.input_dim = motion_encoder_cfg.in_channels
        self.ch = motion_encoder_cfg.model_channels
        self.n_downs = motion_encoder_cfg.n_downs
        
        # 基础特征提取网络
        model = []
        model += [nn.Conv2d(self.input_dim, self.ch, 5, padding=2)]
        model += [nn.ReLU()]
        
        ch = self.ch
        for _ in range(self.n_downs - 1):
            model += [nn.MaxPool2d(2)]
            model += [nn.Conv2d(ch, ch * 2, 5, padding=2)]
            model += [nn.ReLU()]
            ch *= 2
        
        model += [nn.MaxPool2d(2)]
        model += [nn.Conv2d(ch, ch * 2, 7, padding=3)]
        model += [nn.ReLU()]
        
        self.base_model = nn.Sequential(*model)
        # 保存输出通道数
        self.out_channels = ch * 2
        
        # 简化云类型嵌入 - 使用更小的维度
        self.cloud_type_embedding = nn.Embedding(num_cloud_types, 32)  # 从64减少到32
        
        # 简化的多尺度特征提取 - 统一多尺度设计
        final_channels = self.out_channels
        self.scale_branches = nn.ModuleList([
            nn.Sequential(  # 原始分辨率
                nn.Conv2d(final_channels, 64, 3, padding=1),
                nn.ReLU()
            ),
            nn.Sequential(  # 1/2分辨率
                nn.Conv2d(final_channels, 64, 3, padding=1),
                nn.ReLU(),
                nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False)
            ),
            nn.Sequential(  # 1/4分辨率
                nn.Conv2d(final_channels, 64, 3, padding=1),
                nn.ReLU(),
                nn.Upsample(scale_factor=4, mode='bilinear', align_corners=False)
            )
        ])
        
        # 注意力机制用于融合多尺度特征和云类型信息
        self.attention_fusion = nn.Sequential(
            nn.Conv2d(final_channels + 64 * 3 + 32, final_channels + 64 * 3 + 32, 1),  # 1x1卷积生成注意力权重
            nn.Sigmoid()
        )
        
        # 特征融合模块 - 减少复杂度
        self.fusion = nn.Sequential(
            nn.Conv2d(final_channels + 64 * 3 + 32, final_channels, 3, padding=1),  # 简化通道数
            nn.ReLU(),
            nn.Conv2d(final_channels, final_channels, 1)  # 使用1x1卷积减少参数
        )
        
        # 添加残差连接
        self.residual_conv = nn.Conv2d(final_channels, final_channels, 1)
    
    def forward(self, x, cloud_types=None):
        """
        x: (N, C, H, W)
        cloud_types: (N, H, W) - 每个像素的云类型标签
        out: (N, C*(2^n_downs), H//(2^n_downs), W//(2^n_downs))
        """
        # 基础编码
        base_features = self.base_model(x)  # (N, C, H, W)
        
        if cloud_types is not None:
            # 云类型嵌入
            cloud_embed = self.cloud_type_embedding(cloud_types)  # (N, H, W) -> (N, H, W, embed_dim)
            cloud_embed_upsampled = F.interpolate(
                cloud_embed.permute(0, 3, 1, 2), 
                size=base_features.shape[2:], 
                mode='bilinear', align_corners=False
            )
            
            # 多尺度处理 - 统一多尺度设计
            multi_scale_features = []
            for branch in self.scale_branches:
                scale_feature = branch(base_features)
                # 确保尺寸一致
                if scale_feature.shape[2:] != base_features.shape[2:]:
                    scale_feature = F.interpolate(scale_feature, size=base_features.shape[2:], mode='bilinear', align_corners=False)
                multi_scale_features.append(scale_feature)
            
            # 特征融合 - 使用注意力机制
            scale_features = torch.cat(multi_scale_features, dim=1)
            fused_features = torch.cat([base_features, scale_features, cloud_embed_upsampled], dim=1)
            attention_weights = self.attention_fusion(fused_features)
            weighted_features = fused_features * attention_weights
            enhanced_features = self.fusion(weighted_features)
            
            # 添加残差连接
            residual = self.residual_conv(base_features)
            output_features = enhanced_features + residual
            
            return output_features
        
        return base_features

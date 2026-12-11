'''
主体模型 融合运动扩散模型 和 条件扩散模型 输出预测帧
'''
import torch
import torchvision.transforms as transforms
from diffusers import ConfigMixin, ModelMixin, register_to_config, UNet2DMotionCond
from stdiff.models.diff_unet import DiffModel
from omegaconf import OmegaConf


class STDiffDiffusers(ModelMixin, ConfigMixin):
    @register_to_config
    def __init__(self, unet_cfg, tde_cfg):
        super().__init__()
        try:
            self.autoreg = tde_cfg.autoregressive
            self.super_res_training = tde_cfg.super_res_training
            # 传递额外的参数给DiffModel
            encoder_type = getattr(tde_cfg.MotionEncoder, 'encoder_type', 'base')
            num_cloud_types = getattr(tde_cfg.MotionEncoder, 'num_cloud_types', 10)
                    
            # 初始化DiffModel
            self.tde_model = DiffModel(tde_cfg.Int, tde_cfg.MotionEncoder, tde_cfg.DiffUnet, 
                                     encoder_type, num_cloud_types)
                    
            # 如果配置了云类型路径，确保使用正确的云类型数量
            if hasattr(tde_cfg.MotionEncoder, 'cloud_type_path') and tde_cfg.MotionEncoder.cloud_type_path is not None:
                # 更新运动编码器的云类型数量
                self.tde_model.motion_encoder.num_cloud_types = num_cloud_types
                # 重新初始化云类型嵌入层
                import torch.nn as nn
                self.tde_model.motion_encoder.cloud_type_embedding = nn.Embedding(num_cloud_types, 64)
        except AttributeError:
            tde_cfg = OmegaConf.structured(tde_cfg)
            self.autoreg = tde_cfg.autoregressive
            self.super_res_training =  tde_cfg.super_res_training
            # 传递额外的参数给DiffModel
            encoder_type = getattr(tde_cfg.MotionEncoder, 'encoder_type', 'base')
            num_cloud_types = getattr(tde_cfg.MotionEncoder, 'num_cloud_types', 10)
            
            # 初始化DiffModel
            self.tde_model = DiffModel(tde_cfg.Int, tde_cfg.MotionEncoder, tde_cfg.DiffUnet,
                                     encoder_type, num_cloud_types)
            
            # 如果配置了云类型路径，确保使用正确的云类型数量
            if hasattr(tde_cfg.MotionEncoder, 'cloud_type_path') and tde_cfg.MotionEncoder.cloud_type_path is not None:
                # 更新运动编码器的云类型数量
                self.tde_model.motion_encoder.num_cloud_types = num_cloud_types
                # 重新初始化云类型嵌入层
                import torch.nn as nn
                self.tde_model.motion_encoder.cloud_type_embedding = nn.Embedding(num_cloud_types, 64)
        # 创建UNet2DMotionCond实例，2D条件扩散网络模型
        self.diffusion_unet = UNet2DMotionCond(**unet_cfg)

    def forward(self, Vo, idx_o, idx_p, noisy_Vp, timestep, clean_Vp = None, Vo_last_frame=None, cloud_types=None):
        #vo: (N, To, C, Ho, Wo), idx_o: (To, ), idx_p: (Tp, ), noisy_Vp: (N*Tp, C, Hp, Wp)
        m_context = self.tde_model.context_encode(Vo, idx_o, cloud_types) #(N, C, H, W)

        #use ode/sde to predict the future motion features
        # 调用运动扩散模型得到未来运动模式m_future
        m_future = self.tde_model.future_predict(m_context, torch.cat([idx_o[-1:], idx_p])) #(Tp, N, C, H, W)

        if self.autoreg:
            assert clean_Vp is not None and Vo_last_frame is not None, "input clean Vp and last frame of observation for autoregressive prediction."
            #for the superresolution model, prev_frames have a lower resolution (Ho, Wo)

            N, To, C, Ho, Wo = Vo.shape
            N, Tp, C, Hp, Wp = clean_Vp.shape
            if self.super_res_training:
                if Ho < Hp or Wo < Wp:
                    down_sample= transforms.Resize((Ho, Wo), interpolation=transforms.InterpolationMode.BICUBIC, antialias=True)
                    up_sample = transforms.Resize((Hp, Wp), interpolation=transforms.InterpolationMode.BICUBIC, antialias=True)

                    clean_Vp = up_sample(down_sample(clean_Vp.flatten(0, 1)))
                    clean_Vp = clean_Vp.reshape(N, Tp, C, Hp, Wp)
                    Vo_last_frame = up_sample(Vo[:, -1, ...]).reshape(N, 1, C, Hp, Wp)
            # Vo_last_frame: 观察序列的最后一帧，形状为(N, 1, C, H, W)
            # clean_Vp[:, 0:-1, ...]: 预测帧中除了最后一帧之外的所有帧，形状为(N, Tp-1, C, H, W)
            # torch.cat([...], dim=1): 在时间维度(dim=1)上拼接，得到(N, Tp, C, H, W)的张量
            # 其实就是 观察帧最后一帧 + 预测帧除了最后一帧 这个序列就是所有预测帧的 条件帧 列表
            prev_frames = torch.cat([Vo_last_frame, clean_Vp[:, 0:-1, ...]], dim = 1)
            # 最后拼接噪声帧 作为所有预测帧的 输入 列表
            noisy_Vp = torch.cat([noisy_Vp, prev_frames.flatten(0, 1)], dim = 1)

        # 直接给到条件扩散模型 进行扩散输出 返回预测帧
        out = self.diffusion_unet(noisy_Vp, timestep, m_feat = m_future.permute(1, 0, 2, 3, 4).flatten(0, 1))
        
        # 确保所有参数都被使用，即使在某些条件下不实际影响输出
        # 这是为了避免DDP错误：确保所有参数都参与计算
        if cloud_types is not None:
            # 添加一个小的loss项，确保云类型相关参数被使用
            dummy_loss = 0
            for name, param in self.tde_model.motion_encoder.named_parameters():
                if param.requires_grad:
                    dummy_loss = dummy_loss + 0.0 * param.sum()
            # 不影响实际输出，但确保参数被使用
            out.sample = out.sample + dummy_loss
            
        return out

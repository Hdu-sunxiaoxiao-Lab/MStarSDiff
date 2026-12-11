import inspect
import logging
import math
import os
import time
import gc
import traceback
import inspect
# 添加更严格的分布式训练优化设置
os.environ['NCCL_TIMEOUT_MS'] = '3600000'  # 设置NCCL超时为1小时
os.environ['NCCL_ASYNC_ERROR_HANDLING'] = '1'  # 启用异步错误处理
os.environ['NCCL_BLOCKING_WAIT'] = '0'  # 使用非阻塞等待
os.environ['NCCL_P2P_DISABLE'] = '0'  # 启用点对点通信
os.environ['NCCL_SHM_DISABLE'] = '0'  # 启用共享内存
os.environ['NCCL_DEBUG'] = 'INFO'  # 开启NCCL调试信息
os.environ['NCCL_IB_DISABLE'] = '0'  # 启用InfiniBand
os.environ['NCCL_NET_GDR_LEVEL'] = '3'  # 启用GPU直接RDMA
os.environ['CUDA_LAUNCH_BLOCKING'] = '1'  # 启用同步CUDA执行，便于调试
os.environ['TORCH_DISTRIBUTED_DEBUG'] = 'DETAIL'  # 启用PyTorch分布式详细调试

from pathlib import Path
import accelerate
import torch
import torch.nn.functional as F
from accelerate import Accelerator, DistributedType
from accelerate.logging import get_logger
from accelerate.utils import ProjectConfiguration, DistributedDataParallelKwargs, set_seed
from packaging import version
from pytorch_lightning.loggers import wandb
from tqdm.auto import tqdm
import argparse
import diffusers
from diffusers import DDPMScheduler
from diffusers.optimization import get_scheduler
from diffusers.training_utils import EMAModel
from diffusers.utils import check_min_version, is_accelerate_version, is_tensorboard_available
from hydra import compose, initialize
from omegaconf import DictConfig
from utils import get_lightning_module_dataloader
from models import STDiffDiffusers, STDiffPipeline

# Pillow版本兼容性修复
try:
    from PIL import Image
    if not hasattr(Image, 'ANTIALIAS'):
        Image.ANTIALIAS = Image.LANCZOS
except ImportError:
    pass

# Will error if the minimal version of diffusers is not installed. Remove at your own risks.
check_min_version("0.15.0.dev0")

logger = get_logger(__name__, log_level="INFO")


def _extract_into_tensor(arr, timesteps, broadcast_shape):
    """
    Extract values from a 1-D numpy array for a batch of indices.

    :param arr: the 1-D numpy array.
    :param timesteps: a tensor of indices into the array to extract.
    :param broadcast_shape: a larger shape of K dimensions with the batch
                            dimension equal to the length of timesteps.
    :return: a tensor of shape [batch_size, 1, ...] where the shape has K dims.
    """
    if not isinstance(arr, torch.Tensor):
        arr = torch.from_numpy(arr)
    res = arr[timesteps].float().to(timesteps.device)
    while len(res.shape) < len(broadcast_shape):
        res = res[..., None]
    return res.expand(broadcast_shape)


def safe_empty_cache(device=None):
    """
    安全地清空GPU缓存，包含错误处理
    """
    try:
        if torch.cuda.is_available():
            if device is not None:
                logger.debug(f"尝试清理设备 {device} 的GPU缓存")
            torch.cuda.empty_cache()
            logger.debug("GPU缓存清理完成")
    except Exception as e:
        logger.warning(f"清理GPU缓存时出错: {e}")
        logger.warning(f"错误类型: {type(e).__name__}")
        if device is not None:
            logger.warning(f"尝试清理的设备: {device}")


def safe_synchronize(device=None):
    """
    安全地同步设备，包含错误处理
    """
    try:
        if torch.cuda.is_available():
            if device is not None:
                torch.cuda.synchronize(device)
            else:
                torch.cuda.synchronize()
            logger.debug("设备同步完成")
    except Exception as e:
        logger.warning(f"设备同步时出错: {e}")
        logger.warning(f"错误类型: {type(e).__name__}")
        if device is not None:
            logger.warning(f"尝试同步的设备: {device}")


def check_tensor(tensor, name):
    """
    检查张量的有效性
    """
    if tensor is None:
        logger.debug(f"Tensor {name} is None")
        return
    
    try:
        logger.debug(f"Tensor {name}: shape={tensor.shape}, dtype={tensor.dtype}, device={tensor.device}")
        
        # 对于云类型数据，只需检查最小值和最大值
        if name == "cloud_types":
            logger.debug(f"  min={tensor.min().item()}, max={tensor.max().item()}")
        else:
            # 对于其他张量，检查最小值、最大值和均值
            logger.debug(f"  min={tensor.min().item()}, max={tensor.max().item()}, mean={tensor.float().mean().item()}")
        
        # 检查是否有NaN或inf值（仅适用于浮点类型张量）
        if tensor.is_floating_point() or tensor.is_complex():
            if torch.isnan(tensor).any():
                logger.warning(f"Tensor {name} contains NaN values")
            if torch.isinf(tensor).any():
                logger.warning(f"Tensor {name} contains Inf values")
            
        # 对于云类型数据，检查索引范围
        if name == "cloud_types":
            # 云类型数据范围应该是0-9（其中255已映射为9）
            if tensor.max() >= 10:
                logger.error(f"Cloud types tensor contains values >= 10. Max value: {tensor.max()}")
            if tensor.min() < 0:
                logger.error(f"Cloud types tensor contains negative values. Min value: {tensor.min()}")
            
    except Exception as e:
        logger.warning(f"Error checking tensor {name}: {e}")


def parse_args():
    parser = argparse.ArgumentParser(description=globals()['__doc__'])
    parser.add_argument('--train_config', type=str, required=True, help='Path to configuration file')
    args = parser.parse_args()
    return args.train_config


def main(cfg : DictConfig) -> None:
    logging_dir = os.path.join(cfg.Env.output_dir, 'logs')

    # 初始化accelerator并配置更严格的分布式训练参数
    accelerator = Accelerator(
        gradient_accumulation_steps=cfg.Training.gradient_accumulation_steps,
        mixed_precision=cfg.Training.mixed_precision,
        log_with=cfg.Env.logger,
        project_config=ProjectConfiguration(project_dir=cfg.Env.output_dir, logging_dir=logging_dir),
        kwargs_handlers=[DistributedDataParallelKwargs(
            find_unused_parameters=True,           # 允许未使用的参数
            gradient_as_bucket_view=True,          # 优化梯度同步
            static_graph=False,                    # 允许动态图结构
            broadcast_buffers=False                # 避免缓冲区广播导致的死锁
        )]
    )
    
    # 添加更详细的调试信息
    logger.info(f"Process ID: {os.getpid()}")
    logger.info(f"Process rank: {accelerator.process_index}")
    logger.info(f"Local process rank: {accelerator.local_process_index}")
    logger.info(f"Number of processes: {accelerator.num_processes}")
    logger.info(f"Device: {accelerator.device}")
    logger.info(f"Distributed type: {accelerator.distributed_type}")
    logger.info(f"FP16: {accelerator.mixed_precision == 'fp16'}")
    logger.info(f"Mixed precision mode: {accelerator.mixed_precision}")
    
    if torch.cuda.is_available():
        logger.info(f"GPU: {torch.cuda.get_device_name(accelerator.device)}")
        logger.info(f"Current GPU memory: {torch.cuda.memory_allocated(accelerator.device)/1024**3:.2f} GB")
        logger.info(f"Max GPU memory: {torch.cuda.max_memory_allocated(accelerator.device)/1024**3:.2f} GB")
        # 检查是否有NCCL再输出版本信息
        try:
            if hasattr(torch.cuda, 'nccl') and hasattr(torch.cuda.nccl, 'version'):
                logger.info(f"NCCL version: {torch.cuda.nccl.version()}")
        except Exception:
            pass  # 忽略NCCL版本检查中的任何错误
        logger.info(f"CUDA version: {torch.version.cuda}")

    if cfg.Env.logger == "tensorboard":
        if not is_tensorboard_available():
            raise ImportError("Make sure to install tensorboard if you want to use it for logging during training.")

    # `accelerate` 0.16.0 will have better support for customized saving
    if version.parse(accelerate.__version__) >= version.parse("0.16.0"):
        # create custom saving & loading hooks so that `accelerator.save_state(...)` serializes in a nice format
        def save_model_hook(models, weights, output_dir):
            if cfg.Training.use_ema:
                # 修复EMA模型保存代码
                ema_model.save_pretrained(os.path.join(output_dir, "unet_ema"))

            for i, model in enumerate(models):
                model.save_pretrained(os.path.join(output_dir, "unet"))

                # make sure to pop weight so that corresponding model is not saved again
                weights.pop()

        def load_model_hook(models, input_dir):
            if cfg.Training.use_ema:
                load_model = EMAModel.from_pretrained(os.path.join(input_dir, "unet_ema"), STDiffDiffusers)
                ema_model.load_state_dict(load_model.state_dict())
                ema_model.to(accelerator.device)
                del load_model

            for i in range(len(models)):
                # pop models so that they are not loaded again
                model = models.pop()

                # load diffusers style into model
                load_model = STDiffDiffusers.from_pretrained(input_dir, subfolder="unet")
                model.register_to_config(**load_model.config)

                model.load_state_dict(load_model.state_dict())
                del load_model

        accelerator.register_save_state_pre_hook(save_model_hook)
        accelerator.register_load_state_pre_hook(load_model_hook)

    # Make one log on every process with the configuration for debugging.
    logging.basicConfig(
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
        datefmt="%m/%d/%Y %H:%M:%S",
        level=logging.INFO,
    )
    
    # 添加调试信息
    logger.info(f"Process ID: {os.getpid()}")
    logger.info(f"Number of processes: {accelerator.num_processes}")
    logger.info(f"Device: {accelerator.device}")
    if torch.cuda.is_available():
        logger.info(f"GPU: {torch.cuda.get_device_name(accelerator.device)}")
        logger.info(f"Current GPU memory: {torch.cuda.memory_allocated(accelerator.device)/1024**3:.2f} GB")
        logger.info(f"Max GPU memory: {torch.cuda.max_memory_allocated(accelerator.device)/1024**3:.2f} GB")
        # 检查CUDA设备属性
        device_props = torch.cuda.get_device_properties(accelerator.device)
        logger.info(f"GPU memory total: {device_props.total_memory/1024**3:.2f} GB")
    
    logger.info(accelerator.state, main_process_only=False)
    if accelerator.is_local_main_process:
        diffusers.utils.logging.set_verbosity_info()
    else:
        diffusers.utils.logging.set_verbosity_error()

    # Handle the repository creation
    if accelerator.is_main_process:
        if cfg.Env.output_dir is not None:
            os.makedirs(cfg.Env.output_dir, exist_ok=True)

    # Initialize the model
    model = STDiffDiffusers(cfg.STDiff.Diffusion.unet_config, cfg.STDiff.DiffNet)
    num_p_model = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f'num params of stdiff: {num_p_model/1e6} M')

    if cfg.Env.stdiff_init_ckpt is not None:
        model = STDiffDiffusers.from_pretrained(cfg.Env.stdiff_init_ckpt, subfolder='unet')
        print('Init from a checkpoint')

    # Create EMA for the model.
    if cfg.Training.use_ema:
        # 修复EMA模型初始化：传递模型而不是模型参数
        ema_model = EMAModel(
            model,
            decay=cfg.Training.ema_max_decay,
            use_ema_warmup=True,
            inv_gamma=cfg.Training.ema_inv_gamma,
            power=cfg.Training.ema_power,
            model_cls=STDiffDiffusers,
            model_config=model.config,
        )
        
        # 确保EMA模型在正确的设备上
        ema_model.to(accelerator.device)

    # Initialize the scheduler
    accepts_prediction_type = "prediction_type" in set(inspect.signature(DDPMScheduler.__init__).parameters.keys())
    if accepts_prediction_type:
        noise_scheduler = DDPMScheduler(
            num_train_timesteps=cfg.STDiff.Diffusion.ddpm_num_steps,
            beta_schedule=cfg.STDiff.Diffusion.ddpm_beta_schedule,
            prediction_type=cfg.STDiff.Diffusion.prediction_type,
        )
    else:
        noise_scheduler = DDPMScheduler(num_train_timesteps=cfg.STDiff.Diffusion.ddpm_num_steps, beta_schedule=cfg.STDiff.Diffusion.ddpm_beta_schedule)

    # Initialize the optimizer
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg.Training.learning_rate,
        betas=cfg.Training.adam_betas,
        weight_decay=cfg.Training.adam_weight_decay,
        eps=cfg.Training.adam_epsilon,
    )

    # Get the datasets: you can either provide your own training and evaluation files (see below)
    # or specify a Dataset from the hub (the dataset will be downloaded automatically from the datasets Hub).

    # Preprocessing the datasets and DataLoaders creation.
    logger.info("Creating data loaders...")
    train_dataloader, val_dataloader, test_dataloader = get_lightning_module_dataloader(cfg)
    logger.info(f"Data loaders created. Train batches: {len(train_dataloader)}")

    # Initialize the learning rate scheduler
    lr_scheduler = get_scheduler(
        cfg.Training.lr_scheduler,
        optimizer=optimizer,
        num_warmup_steps=cfg.Training.lr_warmup_steps * cfg.Training.gradient_accumulation_steps,
        num_training_steps=len(train_dataloader) * cfg.Training.epochs,
        num_cycles=cfg.Training.num_cycles,
    )

    # Prepare everything with our `accelerator`.
    logger.info("Preparing components with accelerator...")
    model, optimizer, train_dataloader, lr_scheduler = accelerator.prepare(
        model, optimizer, train_dataloader, lr_scheduler
    )
    logger.info("Components prepared with accelerator")
    
    # 添加模型和优化器状态检查
    logger.info(f"Model device: {next(model.parameters()).device}")
    logger.info(f"Optimizer state: {type(optimizer).__name__}")
    if cfg.Training.use_ema:
        # 修复EMA模型设备检查代码
        logger.info(f"EMA model device: {list(ema_model.shadow_params)[0].device if ema_model.shadow_params else 'N/A'}")
    
    if torch.cuda.is_available():
        logger.info(f"GPU memory after preparation: "
                   f"{torch.cuda.memory_allocated(accelerator.device)/1024**3:.2f} GB allocated, "
                   f"{torch.cuda.memory_reserved(accelerator.device)/1024**3:.2f} GB cached")
    
    if cfg.Training.use_ema:
        ema_model.to(accelerator.device)

    # We need to initialize the trackers we use, and also store our configuration.
    # The trackers initializes automatically on the main process.
    if accelerator.is_main_process:
        run = os.path.split(__file__)[-1].split(".")[0]
        accelerator.init_trackers(run)

    total_batch_size = cfg.Dataset.batch_size * accelerator.num_processes * cfg.Training.gradient_accumulation_steps
    num_update_steps_per_epoch = math.ceil(len(train_dataloader) / cfg.Training.gradient_accumulation_steps)
    max_train_steps = cfg.Training.epochs * num_update_steps_per_epoch

    logger.info("***** Running training *****")
    logger.info(f"  Num Epochs = {cfg.Training.epochs}")
    logger.info(f"  Instantaneous batch size per device = {cfg.Dataset.batch_size}")
    logger.info(f"  Total train batch size (w. parallel, distributed & accumulation) = {total_batch_size}")
    logger.info(f"  Gradient Accumulation steps = {cfg.Training.gradient_accumulation_steps}")
    logger.info(f"  Total optimization steps = {max_train_steps}")

    global_step = 0
    first_epoch = 0

    # Potentially load in the weights and states from a previous save
    if cfg.Env.resume_ckpt is None:
        accelerator.print(
            f"Starting a new training run."
        )
        cfg.Env.resume_ckpt = None
    else:
        accelerator.print(f"Resuming from checkpoint {cfg.Env.resume_ckpt}")
        accelerator.load_state(os.path.join(cfg.Env.output_dir, cfg.Env.resume_ckpt))
        global_step = int(cfg.Env.resume_ckpt.split("-")[1])

        resume_global_step = global_step * cfg.Training.gradient_accumulation_steps
        first_epoch = global_step // num_update_steps_per_epoch
        resume_step = resume_global_step % (num_update_steps_per_epoch * cfg.Training.gradient_accumulation_steps)

    # Train!
    for epoch in range(first_epoch, cfg.Training.epochs):
        model.train()
        progress_bar = tqdm(total=num_update_steps_per_epoch, disable=not accelerator.is_local_main_process)
        progress_bar.set_description(f"Epoch {epoch}")
        
        # 添加epoch开始时间记录
        epoch_start_time = time.time()
        logger.info(f"Starting epoch {epoch}")
        
        # 在每个epoch开始时添加更详细的同步检查和状态报告
        try:
            logger.info(f"Waiting for all processes to start epoch {epoch}")
            accelerator.wait_for_everyone()
            logger.info(f"All processes ready for epoch {epoch}")
            
            # 添加更详细的设备和内存状态检查
            if torch.cuda.is_available():
                logger.info(f"GPU memory before epoch {epoch}: "
                           f"{torch.cuda.memory_allocated(accelerator.device)/1024**3:.2f} GB allocated, "
                           f"{torch.cuda.memory_reserved(accelerator.device)/1024**3:.2f} GB cached")
                
                # 强制进行垃圾回收
                safe_empty_cache(accelerator.device)
                gc.collect()
                
                logger.info(f"GPU memory after cleanup: "
                           f"{torch.cuda.memory_allocated(accelerator.device)/1024**3:.2f} GB allocated, "
                           f"{torch.cuda.memory_reserved(accelerator.device)/1024**3:.2f} GB cached")
        except Exception as e:
            logger.error(f"Synchronization error at epoch {epoch} start: {e}")
            logger.error(f"Error type: {type(e).__name__}")
            logger.error(f"Traceback: {traceback.format_exc()}")
            
            # 尝试强制同步
            try:
                if torch.cuda.is_available():
                    safe_synchronize(accelerator.device)
            except:
                pass
                
            if torch.cuda.is_available():
                safe_empty_cache(accelerator.device)
                gc.collect()
            # 继续训练而不是中断
            pass
            
        # 添加epoch超时检测 (30分钟)
        epoch_start_real_time = time.time()
        
        for step, batch in enumerate(train_dataloader):
            # 检查epoch是否超时
            if time.time() - epoch_start_real_time > 3600:  # 60分钟
                logger.error(f"Epoch {epoch} timed out after 60 minutes")
                break
                
            try:
                logger.info(f"Processing epoch {epoch}, step {step}")
                # 添加步骤超时检查
                step_start_time = time.time()
                
                # 添加GPU内存监控
                if torch.cuda.is_available() and step % 50 == 0:
                    mem_allocated = torch.cuda.memory_allocated(accelerator.device) / 1024**3
                    mem_cached = torch.cuda.memory_reserved(accelerator.device) / 1024**3
                    logger.info(f"Epoch {epoch}, Step {step} - GPU Memory: {mem_allocated:.2f} GB allocated, {mem_cached:.2f} GB cached")
                
                with accelerator.accumulate(model):
                    # 添加更详细的batch信息日志
                    logger.debug(f"Batch data length: {len(batch)}")
                    
                    # 正确解包batch数据，考虑可能包含云类型数据的情况
                    if len(batch) >= 5:
                        Vo, Vp, Vo_last_frame, idx_o, idx_p = batch[:5]
                        
                        # 检查是否有云类型数据（第6个元素）
                        cloud_types = batch[5] if len(batch) > 5 else None
                        
                        if cloud_types is not None:
                            logger.debug(f"Cloud types data shape: {cloud_types.shape}")
                            logger.debug(f"Cloud types data type: {cloud_types.dtype}")
                            logger.debug(f"Cloud types data range: [{cloud_types.min()}, {cloud_types.max()}]")
                            
                            # 确保云类型数据是连续的
                            if not cloud_types.is_contiguous():
                                cloud_types = cloud_types.contiguous()
                                logger.debug(f"cloud_types made contiguous at step {step}, epoch {epoch}")
                        else:
                            logger.debug("No cloud types data in batch")
                    else:
                        logger.error(f"Batch has insufficient elements: {len(batch)}")
                        if torch.cuda.is_available():
                            safe_empty_cache(accelerator.device)
                            gc.collect()
                        continue
                
                    clean_images = Vp.flatten(0, 1)
                    logger.debug(f"Clean images shape: {clean_images.shape}")

                    # Skip steps until we reach the resumed step
                    if cfg.Env.resume_ckpt and epoch == first_epoch and step < resume_step:
                        if step % cfg.Training.gradient_accumulation_steps == 0:
                            progress_bar.update(1)
                        continue

                    # Sample noise that we'll add to the images
                    if not cfg.STDiff.DiffNet.autoregressive:
                        N, Tp, C, H, W = Vp.shape
                        noise = torch.randn(N, C, H, W).unsqueeze(1).repeat(1, Tp, 1, 1, 1).flatten(0, 1).to(clean_images.device)
                        Vo_last_frame = None

                    else:
                        noise = torch.randn(clean_images.shape).to(clean_images.device)
                    bsz = clean_images.shape[0]
                    logger.debug(f"Noise shape: {noise.shape}")
                    logger.debug(f"Batch size: {bsz}")
                    # Sample a random timestep for each image
                    logger.debug(f"noise_scheduler.config.num_train_timesteps: {noise_scheduler.config.num_train_timesteps}")
                    timesteps = torch.randint(
                        0, noise_scheduler.config.num_train_timesteps, (bsz,), device=clean_images.device
                    ).long()
                    logger.debug(f"Timesteps shape: {timesteps.shape}")
                    logger.debug(f"Timesteps values: {timesteps}")
                    # Add noise to the clean images according to the noise magnitude at each timestep
                    # (this is the forward diffusion process)
                    logger.debug(f"Noise scheduler config: {noise_scheduler.config}")
                    logger.debug(f"Clean images range: [{clean_images.min()}, {clean_images.max()}]")
                    logger.debug(f"Noise range: [{noise.min()}, {noise.max()}]")
                    logger.debug(f"Timesteps range: [{timesteps.min()}, {timesteps.max()}]")
                    noisy_images = noise_scheduler.add_noise(clean_images, noise, timesteps)
                    logger.debug(f"Noisy images shape: {noisy_images.shape}")
                    logger.debug(f"Noisy images range: [{noisy_images.min()}, {noisy_images.max()}]")
                    
                    # 确保输入张量是连续的，并添加更多检查
                    if not Vo.is_contiguous():
                        Vo = Vo.contiguous()
                        logger.debug(f"Vo made contiguous at step {step}, epoch {epoch}")
                    if not Vp.is_contiguous():
                        Vp = Vp.contiguous()
                        logger.debug(f"Vp made contiguous at step {step}, epoch {epoch}")
                    if not noisy_images.is_contiguous():
                        noisy_images = noisy_images.contiguous()
                        logger.debug(f"noisy_images made contiguous at step {step}, epoch {epoch}")
                    if not timesteps.is_contiguous():
                        timesteps = timesteps.contiguous()
                        logger.debug(f"timesteps made contiguous at step {step}, epoch {epoch}")
                    if Vo_last_frame is not None and not Vo_last_frame.is_contiguous():
                        Vo_last_frame = Vo_last_frame.contiguous()
                        logger.debug(f"Vo_last_frame made contiguous at step {step}, epoch {epoch}")
                    
                    # 处理云类型数据
                    # cloud_types = batch[5] if len(batch) > 5 else None
                    if cloud_types is not None and not cloud_types.is_contiguous():
                        cloud_types = cloud_types.contiguous()
                        logger.debug(f"cloud_types made contiguous at step {step}, epoch {epoch}")
                    
                    logger.debug(f"Model input shapes:")
                    logger.debug(f"  Vo: {Vo.shape}")
                    logger.debug(f"  idx_o: {idx_o.shape}")
                    logger.debug(f"  idx_p: {idx_p.shape}")
                    logger.debug(f"  noisy_images: {noisy_images.shape}")
                    logger.debug(f"  timesteps: {timesteps.shape}")
                    logger.debug(f"  Vp: {Vp.shape}")
                    logger.debug(f"  Vo_last_frame: {Vo_last_frame.shape if Vo_last_frame is not None else None}")
                    logger.debug(f"  cloud_types: {cloud_types.shape if cloud_types is not None else None}")
                    
                    # Predict the noise residual with enhanced monitoring
                    logger.debug("Calling model forward pass")
                    
                    # Add input validation
                    if Vo is None or idx_o is None or idx_p is None or noisy_images is None or timesteps is None:
                        logger.error(f"Invalid inputs at step {step}, epoch {epoch}")
                        logger.error(f"Input check - Vo: {Vo is not None}, idx_o: {idx_o is not None}, "
                                    f"idx_p: {idx_p is not None}, noisy_images: {noisy_images is not None}, "
                                    f"timesteps: {timesteps is not None}")
                        if torch.cuda.is_available():
                            safe_empty_cache(accelerator.device)
                            gc.collect()
                        continue
                    
                    # 验证所有输入张量是否在相同的设备上
                    tensors = [Vo, idx_o, idx_p, noisy_images, timesteps]
                    tensor_names = ["Vo", "idx_o", "idx_p", "noisy_images", "timesteps"]
                    if Vp is not None:
                        tensors.append(Vp)
                        tensor_names.append("Vp")
                    if Vo_last_frame is not None:
                        tensors.append(Vo_last_frame)
                        tensor_names.append("Vo_last_frame")
                    if cloud_types is not None:
                        tensors.append(cloud_types)
                        tensor_names.append("cloud_types")
                        # 检查云类型数据范围
                        check_tensor(cloud_types, "cloud_types")
                        if cloud_types.max() >= 10 or cloud_types.min() < 0:
                            logger.error(f"Invalid cloud types detected at step {step}, epoch {epoch}")
                            logger.error(f"Cloud types unique values: {torch.unique(cloud_types)}")
                            logger.error(f"Cloud types shape: {cloud_types.shape}")
                            logger.error(f"Cloud types sample values: {cloud_types.flatten()[:20]}")
                            if torch.cuda.is_available():
                                safe_empty_cache(accelerator.device)
                                gc.collect()
                            continue
                    
                    devices = [t.device for t in tensors if t is not None]
                    if len(set(devices)) > 1:
                        logger.error(f"输入张量分布在多个设备上: {dict(zip(tensor_names, devices))}")
                        if torch.cuda.is_available():
                            safe_empty_cache(accelerator.device)
                            gc.collect()
                        continue
                    
                    # Add memory barrier before model call for better synchronization
                    if torch.cuda.is_available():
                        safe_synchronize(accelerator.device)
                        start_memory = torch.cuda.memory_allocated(accelerator.device)
                    
                    # Record start time for performance monitoring
                    model_start_time = time.time()
                    
                    # Call model with enhanced error handling
                    try:
                        logger.debug("Starting model forward pass")
                        # 添加输入张量的详细检查
                        logger.debug(f"Vo device: {Vo.device}, dtype: {Vo.dtype}")
                        logger.debug(f"idx_o device: {idx_o.device}, dtype: {idx_o.dtype}")
                        logger.debug(f"idx_p device: {idx_p.device}, dtype: {idx_p.dtype}")
                        logger.debug(f"noisy_images device: {noisy_images.device}, dtype: {noisy_images.dtype}")
                        logger.debug(f"timesteps device: {timesteps.device}, dtype: {timesteps.dtype}")
                        if Vp is not None:
                            logger.debug(f"Vp device: {Vp.device}, dtype: {Vp.dtype}")
                        if Vo_last_frame is not None:
                            logger.debug(f"Vo_last_frame device: {Vo_last_frame.device}, dtype: {Vo_last_frame.dtype}")
                        if cloud_types is not None:
                            logger.debug(f"cloud_types device: {cloud_types.device}, dtype: {cloud_types.dtype}")
                        
                        # 检查所有张量是否在同一个设备上
                        tensors_devices = [Vo.device, idx_o.device, idx_p.device, noisy_images.device, timesteps.device]
                        if Vp is not None:
                            tensors_devices.append(Vp.device)
                        if Vo_last_frame is not None:
                            tensors_devices.append(Vo_last_frame.device)
                        if cloud_types is not None:
                            tensors_devices.append(cloud_types.device)
                        
                        if len(set(tensors_devices)) > 1:
                            logger.error(f"张量分布在多个设备上: {tensors_devices}")
                            raise RuntimeError(f"张量设备不一致: {tensors_devices}")
                        
                        model_output = model(Vo, idx_o, idx_p, noisy_images, timesteps, Vp, Vo_last_frame, cloud_types).sample
                        logger.debug(f"Model output shape: {model_output.shape}")
                        
                        # Record performance metrics
                        model_duration = time.time() - model_start_time
                        logger.info(f"Model forward pass took {model_duration:.2f}s for batch size {bsz}")
                        
                        if torch.cuda.is_available():
                            end_memory = torch.cuda.memory_allocated(accelerator.device)
                            memory_diff = (end_memory - start_memory) / 1024**3
                            logger.info(f"GPU memory used by forward pass: {memory_diff:.2f} GB")
                            
                    except Exception as model_e:
                        logger.error(f"Model forward pass failed at step {step}, epoch {epoch}: {model_e}")
                        logger.error(f"Error type: {type(model_e).__name__}")
                        logger.error(f"Traceback: {traceback.format_exc()}")
                        
                        # Log detailed input information for debugging
                        logger.error(f"Input details:")
                        logger.error(f"Vo: {Vo.shape if Vo is not None else 'None'}, "
                                    f"idx_o: {idx_o.shape if idx_o is not None else 'None'}, "
                                    f"idx_p: {idx_p.shape if idx_p is not None else 'None'}, "
                                    f"noisy_images: {noisy_images.shape if noisy_images is not None else 'None'}, "
                                    f"timesteps: {timesteps.shape if timesteps is not None else 'None'}, "
                                    f"Vp: {Vp.shape if Vp is not None else 'None'}, "
                                    f"Vo_last_frame: {Vo_last_frame.shape if Vo_last_frame is not None else 'None'}, "
                                    f"cloud_types: {cloud_types.shape if cloud_types is not None else 'None'}")
                        
                        if torch.cuda.is_available():
                            safe_empty_cache(accelerator.device)
                            gc.collect()
                        continue

                    # 添加详细的损失计算日志
                    logger.debug("Computing loss")
                    try:
                        if cfg.STDiff.Diffusion.prediction_type == "epsilon":
                            logger.debug("Computing L1 loss")
                            loss = F.l1_loss(model_output, noise)  # this could have different weights!
                            logger.debug(f"L1 loss computed: {loss.item()}")
                        elif cfg.STDiff.Diffusion.prediction_type == "sample":
                            logger.debug("Computing SNR-weighted L1 loss")
                            alpha_t = _extract_into_tensor(
                                noise_scheduler.alphas_cumprod, timesteps, (clean_images.shape[0], 1, 1, 1)
                            )
                            snr_weights = alpha_t / (1 - alpha_t)
                            loss = snr_weights * F.l1_loss(
                                model_output, clean_images, reduction="none"
                            )  # use SNR weighting from distillation paper
                            loss = loss.mean()
                            logger.debug(f"SNR-weighted L1 loss computed: {loss.item()}")
                        else:
                            raise ValueError(f"Unsupported prediction type: {cfg.STDiff.Diffusion.prediction_type}")
                        logger.debug(f"Loss computation completed: {loss.item()}")

                    except Exception as loss_e:
                        logger.error(f"Loss computation failed at step {step}, epoch {epoch}: {loss_e}")
                        logger.error(f"Error type: {type(loss_e).__name__}")
                        logger.error(f"Traceback: {traceback.format_exc()}")
                        logger.error(f"Model output shape: {model_output.shape if model_output is not None else 'None'}")
                        logger.error(f"Noise shape: {noise.shape if noise is not None else 'None'}")
                        
                        if torch.cuda.is_available():
                            safe_empty_cache(accelerator.device)
                            gc.collect()
                        continue

                    # 检查损失值是否有效
                    logger.debug("Checking loss validity")
                    if not torch.isfinite(loss):
                        logger.warning(f"Non-finite loss detected at epoch {epoch}, step {step}: {loss}")
                        # 跳过这个批次
                        if torch.cuda.is_available():
                            safe_empty_cache(accelerator.device)
                            gc.collect()
                        continue

                    # 确保损失是连续的
                    logger.debug("Ensuring loss tensor continuity")
                    if not loss.is_contiguous():
                        loss = loss.contiguous()
                    
                    # 添加详细的反向传播日志
                    logger.debug("Calling backward pass")
                    try:
                        # 添加梯度监控
                        for name, param in model.named_parameters():
                            if param.grad is not None:
                                logger.debug(f"Gradient before backward - {name}: {param.grad.norm().item()}")
                        
                        accelerator.backward(loss)
                        
                        # 添加梯度检查
                        has_grad = False
                        for name, param in model.named_parameters():
                            if param.grad is not None:
                                logger.debug(f"Gradient after backward - {name}: {param.grad.norm().item()}")
                                has_grad = True
                        
                        if not has_grad:
                            logger.warning("No gradients detected after backward pass")
                        
                        logger.debug("Backward pass completed")
                        
                    except RuntimeError as backward_e:
                        if "out of memory" in str(backward_e):
                            logger.error(f"Out of memory error during backward pass: {backward_e}")
                            if accelerator.is_local_main_process:
                                torch.cuda.empty_cache()
                            # 尝试梯度检查点重新计算
                            if model.supports_gradient_checkpointing:
                                model.gradient_checkpointing_enable()
                                logger.info("Gradient checkpointing enabled after OOM error")
                        else:
                            logger.error(f"Backward pass failed at step {step}, epoch {epoch}: {backward_e}")
                            logger.error(f"Error type: {type(backward_e).__name__}")
                            logger.error(f"Traceback: {traceback.format_exc()}")
                            logger.error(f"Loss value: {loss.item() if loss is not None else 'None'}")
                            logger.error(f"Loss requires grad: {loss.requires_grad if loss is not None else 'N/A'}")
                        
                        if torch.cuda.is_available():
                            safe_empty_cache(accelerator.device)
                            gc.collect()
                        continue

                    logger.debug("Calling optimizer step")
                    try:
                        if accelerator.sync_gradients:
                            logger.debug("Applying gradient clipping")
                            grad_norm = accelerator.clip_grad_norm_(model.parameters(), 1.0)
                            logger.info(f"Gradient norm after clipping: {grad_norm.item() if grad_norm is not None else 'N/A'}")
                        
                        # 添加梯度更新前的参数检查
                        if accelerator.sync_gradients and accelerator.is_local_main_process:
                            for name, param in model.named_parameters():
                                if param.grad is not None:
                                    logger.debug(f"Param update - {name}: {param.grad.norm().item()}")
                                    break
                        
                        optimizer.step()
                        
                        # 添加参数更新后的检查
                        if accelerator.sync_gradients and accelerator.is_local_main_process:
                            for name, param in model.named_parameters():
                                if param.grad is not None:
                                    logger.debug(f"Param after update - {name}: {param.data.norm().item()}")
                                    break
                        
                        logger.debug("Optimizer step completed")
                        
                        logger.debug("Calling scheduler step")
                        lr_scheduler.step()
                        logger.info(f"Learning rate updated to {lr_scheduler.get_last_lr()[0]}")
                        logger.debug("Scheduler step completed")
                        
                        logger.debug("Calling optimizer zero grad")
                        optimizer.zero_grad()
                        logger.debug("Optimizer zero grad completed")
                        
                    except RuntimeError as opt_e:
                        if "out of memory" in str(opt_e):
                            logger.error(f"Out of memory error during optimizer step: {opt_e}")
                            if accelerator.is_local_main_process:
                                torch.cuda.empty_cache()
                            # 尝试降低batch size
                            if cfg.Dataset.batch_size > 1:
                                new_batch_size = max(cfg.Dataset.batch_size // 2, 1)
                                logger.info(f"Reducing batch size from {cfg.Dataset.batch_size} to {new_batch_size}")
                                cfg.Dataset.batch_size = new_batch_size
                                total_batch_size = cfg.Dataset.batch_size * accelerator.num_processes * cfg.Training.gradient_accumulation_steps
                        else:
                            logger.error(f"Optimizer operations failed at step {step}, epoch {epoch}: {opt_e}")
                            logger.error(f"Error type: {type(opt_e).__name__}")
                            logger.error(f"Traceback: {traceback.format_exc()}")
                        
                        if torch.cuda.is_available():
                            safe_empty_cache(accelerator.device)
                            gc.collect()
                        continue

                    # 定期清理GPU缓存，减少内存碎片
                    if global_step % 20 == 0:  # 增加清理频率
                        if torch.cuda.is_available():
                            safe_empty_cache(accelerator.device)
                            gc.collect()

                # Checks if the accelerator has performed an optimization step behind the scenes
                logger.debug("Checking for optimization step")
                if accelerator.sync_gradients:
                    logger.debug("Sync gradients detected")
                    if cfg.Training.use_ema:
                        logger.debug("Updating EMA model")
                        try:
                            # 在更新EMA模型前检查参数
                            model_params = list(model.parameters())
                            ema_params = ema_model.shadow_params
                            logger.debug(f"Model params count: {len(model_params)}")
                            logger.debug(f"EMA params count: {len(ema_params)}")
                            
                            if len(model_params) != len(ema_params):
                                logger.error(f"参数数量不匹配: model={len(model_params)}, ema={len(ema_params)}")
                                raise RuntimeError("EMA参数数量不匹配")
                            
                            # 检查参数设备一致性
                            for i, (model_param, ema_param) in enumerate(zip(model_params, ema_params)):
                                if model_param.device != ema_param.device:
                                    logger.error(f"参数 {i} 设备不匹配: model={model_param.device}, ema={ema_param.device}")
                                    raise RuntimeError(f"EMA参数设备不匹配 at index {i}")
                            
                            # 添加参数值范围检查
                            if accelerator.is_local_main_process:
                                for i, (model_param, ema_param) in enumerate(zip(model_params, ema_params)):
                                    if i < 5:  # 只记录前5个参数
                                        logger.debug(f"Param {i} - model: {model_param.data.norm().item()}, ema: {ema_param.data.norm().item()}")
                            
                            ema_model.step(model.parameters())
                            
                            # 添加EMA参数更新后的检查
                            if accelerator.is_local_main_process:
                                logger.debug(f"EMA decay value: {ema_model.cur_decay_value}")
                                for i, (model_param, ema_param) in enumerate(zip(model_params, ema_params)):
                                    if i < 5:  # 只记录前5个参数
                                        logger.debug(f"Param {i} after update - model: {model_param.data.norm().item()}, ema: {ema_param.data.norm().item()}")
                        except Exception as e:
                            logger.error(f"EMA model update failed: {e}")
                        logger.debug("EMA model updated")
                    
                    logger.debug("Updating progress bar")
                    try:
                        progress_bar.update(1)
                        logger.debug("Progress bar updated")
                    except Exception as pb_e:
                        logger.error(f"Progress bar update failed: {pb_e}")
                        logger.error(f"Error type: {type(pb_e).__name__}")
                    
                    global_step += 1
                    logger.debug(f"Global step incremented to {global_step}")

                    if global_step % cfg.Training.checkpointing_steps == 0:
                        logger.info(f"Saving checkpoint at step {global_step}")
                        if accelerator.is_main_process:
                            try:
                                save_path = os.path.join(cfg.Env.output_dir, f"checkpoint-{global_step}")
                                accelerator.save_state(save_path)
                                logger.info(f"Saved state to {save_path}")
                            except Exception as ckpt_e:
                                logger.error(f"Checkpoint saving failed: {ckpt_e}")
                                logger.error(f"Error type: {type(ckpt_e).__name__}")
                                logger.error(f"Traceback: {traceback.format_exc()}")

                logger.debug("Updating logs")
                try:
                    logs = {"loss": loss.detach().item(), "lr": lr_scheduler.get_last_lr()[0], "step": global_step}
                    if cfg.Training.use_ema:
                        logs["ema_decay"] = ema_model.cur_decay_value
                    progress_bar.set_postfix(**logs)
                    accelerator.log(logs, step=global_step)
                    logger.debug("Logs updated")
                except Exception as log_e:
                    logger.error(f"Log update failed: {log_e}")
                    logger.error(f"Error type: {type(log_e).__name__}")
                
                # 定期清理缓存以防止显存增长
                if step % 20 == 0 and torch.cuda.is_available():  # 增加清理频率
                    logger.debug("Performing periodic memory cleanup")
                    safe_empty_cache(accelerator.device)
                    gc.collect()
                    logger.debug("Periodic memory cleanup completed")
                    
                # 检查步骤是否超时（超过90秒）
                if time.time() - step_start_time > 90:
                    logger.warning(f"Step {step} is taking too long ({time.time() - step_start_time:.2f}s).")
                    if torch.cuda.is_available():
                        safe_empty_cache(accelerator.device)
                        gc.collect()
                        
                logger.debug(f"Finished processing epoch {epoch}, step {step}")
                    
            except Exception as e:
                logger.error(f"Error at epoch {epoch}, step {step}: {e}")
                logger.error(f"Error type: {type(e).__name__}")
                logger.error(f"Traceback: {traceback.format_exc()}")
                # 清理GPU内存并继续训练
                if torch.cuda.is_available():
                    safe_empty_cache(accelerator.device)
                    gc.collect()
                continue

        progress_bar.close()
        
        # 记录epoch耗时
        epoch_duration = time.time() - epoch_start_time
        logger.info(f"Epoch {epoch} completed in {epoch_duration:.2f} seconds")

        # 在epoch结束时添加更详细的同步检查
        try:
            logger.info(f"Waiting for all processes to complete epoch {epoch}")
            
            # 在同步前强制进行垃圾回收和内存清理
            if torch.cuda.is_available():
                safe_synchronize(accelerator.device)  # 确保所有GPU操作完成
                safe_empty_cache(accelerator.device)
                gc.collect()
                
            accelerator.wait_for_everyone()
            logger.info(f"All processes completed epoch {epoch}")
            
            # 同步后再次清理内存
            if torch.cuda.is_available():
                safe_empty_cache(accelerator.device)
                gc.collect()
                
        except Exception as e:
            logger.error(f"Synchronization error at epoch {epoch} end: {e}")
            logger.error(f"Error type: {type(e).__name__}")
            logger.error(f"Traceback: {traceback.format_exc()}")
            
            # 尝试强制同步和清理
            try:
                if torch.cuda.is_available():
                    safe_synchronize(accelerator.device)
            except:
                pass
                
            if torch.cuda.is_available():
                safe_empty_cache(accelerator.device)
                gc.collect()
            # 继续训练而不是中断
            pass

        accelerator.wait_for_everyone()

        # 移除样本生成代码以避免分布式训练中的collective操作不匹配问题
        # 生成样本图像会导致不同进程执行不一致的操作，从而引发同步错误
        # 如果需要生成样本，建议使用单独的推理脚本

        # 仅在主进程中保存模型，避免同步问题
        if accelerator.is_main_process:
            if epoch % cfg.Training.save_model_epochs == 0 or epoch == cfg.Training.epochs - 1:
                try:
                    # save the model
                    unet = accelerator.unwrap_model(model)

                    if cfg.Training.use_ema:
                        ema_model.store(unet.parameters())
                        ema_model.copy_to(unet.parameters())

                    pipeline = STDiffPipeline(
                        stdiff=unet,
                        scheduler=noise_scheduler
                    )

                    pipeline.save_pretrained(cfg.Env.output_dir)

                    if cfg.Training.use_ema:
                        ema_model.restore(unet.parameters())
                
                    # 清理保存模型时使用的变量
                    if 'unet' in locals():
                        del unet
                    if 'pipeline' in locals():
                        del pipeline
                    if torch.cuda.is_available():
                        safe_empty_cache(accelerator.device)
                        gc.collect()
                        
                except Exception as e:
                    logger.error(f"Error saving model at epoch {epoch}: {e}")
                    logger.error(f"Error type: {type(e).__name__}")
                    logger.error(f"Traceback: {traceback.format_exc()}")
                    if torch.cuda.is_available():
                        safe_empty_cache(accelerator.device)
                        gc.collect()
        
        # 在保存模型后同步所有进程
        try:
            accelerator.wait_for_everyone()
        except Exception as e:
            logger.error(f"Synchronization error after model saving at epoch {epoch}: {e}")
            logger.error(f"Error type: {type(e).__name__}")
            # 继续训练而不是中断
            pass
    accelerator.end_training()

if __name__ == '__main__':
    config_path = Path(parse_args())
    initialize(version_base=None, config_path=str(config_path.parent))
    cfg = compose(config_name=str(config_path.name))

    main(cfg)
    # main()


import logging
import os
import time
import gc
import traceback
from pathlib import Path
import argparse

import torch
import hydra
from hydra import compose, initialize
from omegaconf import DictConfig
from accelerate import Accelerator
from accelerate.logging import get_logger
from accelerate.utils import DistributedDataParallelKwargs
from tqdm.auto import tqdm

from utils import get_lightning_module_dataloader, visualize_batch_clips, eval_metrics
from models import STDiffPipeline, STDiffDiffusers
from diffusers import DDPMScheduler, DPMSolverMultistepScheduler

# 设置环境变量以增强分布式训练稳定性
os.environ['NCCL_TIMEOUT_MS'] = '3600000'  # 设置NCCL超时为1小时
os.environ['NCCL_ASYNC_ERROR_HANDLING'] = '1'  # 启用异步错误处理
os.environ['NCCL_BLOCKING_WAIT'] = '0'  # 使用非阻塞等待
os.environ['CUDA_LAUNCH_BLOCKING'] = '1'  # 启用同步CUDA执行，便于调试
os.environ['TORCH_DISTRIBUTED_DEBUG'] = 'DETAIL'  # 启用PyTorch分布式详细调试

logger = get_logger(__name__, log_level="INFO")

def parse_args():
    parser = argparse.ArgumentParser(description=globals()['__doc__'])
    parser.add_argument('--test_config', type=str, required=True, help='Path to configuration file')
    args = parser.parse_args()
    return args.test_config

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

def main(cfg : DictConfig) -> None:
    # 初始化accelerator并配置分布式训练参数
    accelerator = Accelerator(
        kwargs_handlers=[DistributedDataParallelKwargs(
            find_unused_parameters=True,           # 允许未使用的参数
            gradient_as_bucket_view=True,          # 优化梯度同步
            static_graph=False,                    # 允许动态图结构
            broadcast_buffers=False                # 避免缓冲区广播导致的死锁
        )]
    )
    device = accelerator.device
    
    # 添加更详细的调试信息
    logger.info(f"Process ID: {os.getpid()}")
    logger.info(f"Process rank: {accelerator.process_index}")
    logger.info(f"Local process rank: {accelerator.local_process_index}")
    logger.info(f"Number of processes: {accelerator.num_processes}")
    logger.info(f"Device: {accelerator.device}")
    logger.info(f"Distributed type: {accelerator.distributed_type}")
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

    ckpt_path = cfg.TestCfg.ckpt_path
    r_save_path = cfg.TestCfg.test_results_path
    if not Path(r_save_path).exists():
        Path(r_save_path).mkdir(parents=True, exist_ok=True) 

    #load stdiff model
    stdiff = STDiffDiffusers.from_pretrained(ckpt_path, subfolder='stdiff').eval()
    #Print the number of parameters
    num_params = sum(p.numel() for p in stdiff.parameters() if p.requires_grad)
    print('Number of parameters is: ', num_params)

    #init scheduler
    if cfg.TestCfg.scheduler.name == 'DDPM':
        scheduler = DDPMScheduler.from_pretrained(ckpt_path, subfolder = 'scheduler')
    elif cfg.TestCfg.scheduler.name == 'DPMMS':
        scheduler = DPMSolverMultistepScheduler.from_pretrained(ckpt_path, subfolder="scheduler", solver_order=3)
    else:
        raise NotImplementedError("Scheduler is not supported")

    stdiff_pipeline = STDiffPipeline(stdiff, scheduler).to(device)
    if not accelerator.is_main_process:
        stdiff_pipeline.disable_pgbar()
    
    # 使用与训练文件相同的方式加载数据
    logger.info("Creating data loaders...")
    _, _, test_loader = get_lightning_module_dataloader(cfg)
    logger.info(f"Test data loader created. Test batches: {len(test_loader)}")
    
    # Prepare everything with accelerator
    logger.info("Preparing components with accelerator...")
    stdiff_pipeline, test_loader = accelerator.prepare(stdiff_pipeline, test_loader)
    logger.info("Components prepared with accelerator")

    To = cfg.Dataset.test_num_observed_frames
    assert To == cfg.Dataset.num_observed_frames, 'invalid configuration'
    Tp = cfg.Dataset.test_num_predict_frames
    idx_o = torch.linspace(0, To-1 , To).to(device)
    if cfg.TestCfg.fps == 1:
        idx_p = torch.linspace(To, cfg.Dataset.num_predict_frames+To-1, cfg.Dataset.num_predict_frames).to(device)
    elif cfg.TestCfg.fps == 2:
        idx_p = torch.linspace(To, cfg.Dataset.num_predict_frames+To-1, 2*cfg.Dataset.num_predict_frames-1).to(device)
    #steps = cfg.TestCfg.fps*(cfg.Dataset.num_predict_frames-1) + 1
    #idx_p = torch.linspace(To, cfg.Dataset.num_predict_frames+To-1, steps).to(device)

    autoreg_iter = cfg.Dataset.test_num_predict_frames // cfg.Dataset.num_predict_frames
    autoreg_rem = cfg.Dataset.test_num_predict_frames % cfg.Dataset.num_predict_frames
    if autoreg_rem > 0:
        autoreg_iter = autoreg_iter + 1

    if accelerator.is_main_process:
        print('idx_o', idx_o)
        print('idx_p', idx_p)
        test_config = {'cfg': cfg, 'idx_o': idx_o.to('cpu'), 'idx_p': idx_p.to('cpu')}
        torch.save(test_config, f = Path(r_save_path).joinpath('TestConfig.pt'))
    
    def get_resume_batch_idx(r_save_path):
        save_path = Path(r_save_path)
        saved_preds = sorted(list(save_path.glob('Preds_*')))
        saved_batches = sorted([int(str(p.name).split('_')[1].split('.')[0]) for p in saved_preds])
        try:
            return saved_batches[-1]
        except IndexError:
            return -1
            
    resume_batch_idx = get_resume_batch_idx(r_save_path)
    logger.info(f'number of test batches: {len(test_loader)}')
    logger.info(f'resume batch index: {resume_batch_idx}')

    #Predict and save the predictions to disk for evaluation
    with torch.no_grad():
        progress_bar = tqdm(total=len(test_loader), disable=not accelerator.is_local_main_process)
        progress_bar.set_description(f"Testing...") 
        
        # 在测试开始时添加同步点
        try:
            logger.info("Waiting for all processes to start testing")
            accelerator.wait_for_everyone()
            logger.info("All processes ready for testing")
        except Exception as e:
            logger.error(f"Synchronization error at test start: {e}")
            logger.error(f"Error type: {type(e).__name__}")
            logger.error(f"Traceback: {traceback.format_exc()}")
            
        for idx, batch in enumerate(test_loader):
            try:
                logger.info(f"Processing test batch {idx}")
                
                # 添加GPU内存监控
                if torch.cuda.is_available() and idx % 10 == 0:
                    mem_allocated = torch.cuda.memory_allocated(accelerator.device) / 1024**3
                    mem_cached = torch.cuda.memory_reserved(accelerator.device) / 1024**3
                    logger.info(f"Test batch {idx} - GPU Memory: {mem_allocated:.2f} GB allocated, {mem_cached:.2f} GB cached")
                
                if idx > resume_batch_idx: #resume test
                    # 正确处理batch数据，包括可能的云类型数据
                    if len(batch) >= 5:
                        Vo, Vp, Vo_last_frame, _, _ = batch[:5]
                        # 检查是否有云类型数据（第6个元素）
                        cloud_types = batch[5] if len(batch) > 5 else None
                        
                        if cloud_types is not None:
                            logger.debug(f"Cloud types data shape: {cloud_types.shape}")
                            logger.debug(f"Cloud types data type: {cloud_types.dtype}")
                            logger.debug(f"Cloud types data range: [{cloud_types.min()}, {cloud_types.max()}]")
                    else:
                        logger.error(f"Batch has insufficient elements: {len(batch)}")
                        if torch.cuda.is_available():
                            safe_empty_cache(accelerator.device)
                            gc.collect()
                        continue

                    preds = []
                    if cfg.TestCfg.random_predict.first_pred_sample_num >= 2:
                        # filter_first_out = stdiff_pipeline.filter_best_first_pred(cfg.TestCfg.random_predict.first_pred_sample_num, Vo.clone(),
                        #                                                         Vo_last_frame, Vp[:, 0:1, ...], idx_o, idx_p,
                        #                                                         num_inference_steps = cfg.TestCfg.scheduler.sample_steps,
                        #                                                         fix_init_noise=cfg.TestCfg.random_predict.fix_init_noise,
                        #                                                         bs = cfg.TestCfg.random_predict.first_pred_parralle_bs)
                        # todo 修改后：
                        filter_first_out = stdiff_pipeline.filter_best_first_pred(
                            cfg.TestCfg.random_predict.first_pred_sample_num, Vo.clone(),
                            Vo_last_frame, Vp[:, 0:1, ...], idx_o, idx_p, cloud_types,
                            num_inference_steps=cfg.TestCfg.scheduler.sample_steps,
                            fix_init_noise=cfg.TestCfg.random_predict.fix_init_noise,
                            bs=cfg.TestCfg.random_predict.first_pred_parralle_bs)
                    for i in range(cfg.TestCfg.random_predict.sample_num):
                        pred_clip = []
                        Vo_input = Vo.clone()
                        for j in range(autoreg_iter):
                            if j == 0 and cfg.TestCfg.random_predict.first_pred_sample_num >= 2:
                                temp_pred = stdiff_pipeline.pred_remainig_frames(*(filter_first_out + (cfg.TestCfg.random_predict.fix_init_noise,"pil", False)))
                            else:
                                # temp_pred = stdiff_pipeline(Vo_input, Vo_last_frame, idx_o, idx_p, num_inference_steps = cfg.TestCfg.scheduler.sample_steps,
                                #                         to_cpu=False, fix_init_noise=cfg.TestCfg.random_predict.fix_init_noise) #Torch Tensor (N, Tp, C, H, W), range (0, 1)
                                # todo 修改后：
                                temp_pred = stdiff_pipeline(Vo_input, Vo_last_frame, idx_o, idx_p, cloud_types,
                                                            num_inference_steps=cfg.TestCfg.scheduler.sample_steps,
                                                            to_cpu=False,
                                                            fix_init_noise=cfg.TestCfg.random_predict.fix_init_noise)
                            pred_clip.append(temp_pred)
                            Vo_input = temp_pred[:, -To:, ...]*2. - 1.
                            Vo_last_frame = temp_pred[:, -1:, ...]*2. -1.

                        pred_clip = torch.cat(pred_clip, dim = 1)
                        if autoreg_rem > 0:
                            pred_clip = pred_clip[:, 0:(autoreg_rem - cfg.Dataset.num_predict_frames), ...]
                        preds.append(pred_clip)
                        
                    preds = torch.stack(preds, 0) #(sample_num, N, Tp, C, H, W)
                    preds = preds.permute(1, 0, 2, 3, 4, 5).contiguous() #(N, sample_num, num_predict_frames, C, H, W)
                    Vo = (Vo / 2 + 0.5).clamp(0, 1)
                    Vp = (Vp / 2 + 0.5).clamp(0, 1)

                    g_preds = accelerator.gather(preds)
                    g_Vo = accelerator.gather(Vo)
                    g_Vp = accelerator.gather(Vp)

                    if accelerator.is_main_process:
                        dump_obj = {'Vo': g_Vo.detach().cpu(), 'g_Vp': g_Vp.detach().cpu(), 'g_Preds': g_preds.detach().cpu()}
                        torch.save(dump_obj, f=Path(r_save_path).joinpath(f'Preds_{idx}.pt'))
                        progress_bar.update(1)
                        for i  in range(min(cfg.TestCfg.random_predict.sample_num, 4)):
                            visualize_batch_clips(Vo, Vp, preds[:, i, ...], file_dir=Path(r_save_path).joinpath(f'test_examples_{idx}_traj{i}'))

                        del g_Vo
                        del g_Vp
                        del g_preds
                        
                    # 定期清理GPU缓存
                    if idx % 10 == 0 and torch.cuda.is_available():
                        safe_empty_cache(accelerator.device)
                        gc.collect()
                        
            except Exception as e:
                logger.error(f"Error at test batch {idx}: {e}")
                logger.error(f"Error type: {type(e).__name__}")
                logger.error(f"Traceback: {traceback.format_exc()}")
                # 清理GPU内存并继续训练
                if torch.cuda.is_available():
                    safe_empty_cache(accelerator.device)
                    gc.collect()
                continue

        # 在测试结束时添加同步点
        try:
            logger.info("Waiting for all processes to complete testing")
            accelerator.wait_for_everyone()
            logger.info("All processes completed testing")
        except Exception as e:
            logger.error(f"Synchronization error at test end: {e}")
            logger.error(f"Error type: {type(e).__name__}")
            logger.error(f"Traceback: {traceback.format_exc()}")
            
    print("Inference finished")
    print("Start evaluation metrics")

if __name__ == '__main__':
    config_path = Path(parse_args())
    initialize(version_base=None, config_path=str(config_path.parent))
    cfg = compose(config_name=str(config_path.name))

    main(cfg)
    eval_metrics(cfg)
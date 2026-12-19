#!/usr/bin/env python3
"""Check the actual segmentation model on ROCm before migrating training."""
import argparse
import json
from pathlib import Path
import sys
import time
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'src'))
from psib.learning.unet3d import UNet3D
from psib.learning.unet import masked_loss


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',required=True)
    args=p.parse_args();torch.set_num_threads(2)
    if not torch.cuda.is_available() or not torch.version.hip:
        raise RuntimeError('ROCm GPU unavailable')
    properties=torch.cuda.get_device_properties(0)
    print('Testing',properties.name,flush=True)
    if '7800' not in properties.name:
        raise RuntimeError('Expected the RX 7800 XT, not the integrated GPU')
    torch.manual_seed(2026)
    small=UNet3D(width=4);sample=torch.randn(1,3,8,16,16)
    with torch.no_grad():reference=small(sample)
    small=small.cuda()
    with torch.no_grad():actual=small(sample.cuda()).cpu()
    torch.testing.assert_close(actual,reference,rtol=2e-3,atol=2e-4)
    del small,sample
    model=UNet3D(width=12).cuda();optimizer=torch.optim.AdamW(model.parameters(),lr=.0005)
    x=torch.randn(2,3,16,96,96,device='cuda')
    y=torch.rand(2,16,96,96,device='cuda')>.8;valid=torch.ones_like(y)
    durations=[];losses=[]
    for i in range(12):
        torch.cuda.synchronize();start=time.monotonic()
        optimizer.zero_grad(set_to_none=True);loss=masked_loss(model(x),y,valid)
        loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5,error_if_nonfinite=True)
        optimizer.step();torch.cuda.synchronize()
        if i>=2:durations.append(time.monotonic()-start)
        losses.append(float(loss.detach()))
        if not torch.isfinite(loss):raise RuntimeError('Nonfinite GPU loss')
    optimizer.zero_grad(set_to_none=True)
    with torch.autocast(device_type='cuda',dtype=torch.float16):
        mixed_loss=masked_loss(model(x),y,valid)
    mixed_loss.backward();torch.cuda.synchronize()
    if not torch.isfinite(mixed_loss) or not all(torch.isfinite(p.grad).all() for p in model.parameters()):
        raise RuntimeError('Mixed-precision stability check failed')
    result=dict(torch=str(torch.__version__),hip=torch.version.hip,gpu=properties.name,
        vram_bytes=properties.total_memory,peak_memory_bytes=torch.cuda.max_memory_allocated(),
        fp32_step_mean_seconds=sum(durations)/len(durations),fp32_losses=losses,
        cpu_gpu_max_abs_difference=float((actual-reference).abs().max()),mixed_precision_loss=float(mixed_loss.detach()),
        policy='FP32 remains the training default; mixed precision tested only')
    Path(args.output).write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2),flush=True)


if __name__=='__main__':main()

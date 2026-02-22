"""
DeepSpeed training script — works on 1 GPU or N GPUs with NO code changes.

Launch:
  1 GPU:  deepspeed --num_gpus=1 train.py --deepspeed --deepspeed_config ds_config.json
  4 GPUs: deepspeed --num_gpus=4 train.py --deepspeed --deepspeed_config ds_config.json
  Multi-node: deepspeed --num_nodes=2 --hostfile=hostfile train.py --deepspeed --deepspeed_config ds_config.json

The deepspeed launcher sets RANK, LOCAL_RANK, WORLD_SIZE automatically.
"""

import os
import argparse
import torch
import deepspeed
import torch.distributed as dist
from torch.nn import CrossEntropyLoss
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from torchvision.models import VisionTransformer
from torchvision.datasets import FashionMNIST
from torchvision.transforms import ToTensor, Normalize, Compose


# ── Model ──────────────────────────────────────────────────────
def init_model(hidden_dim):
    model = VisionTransformer(
        image_size=28,
        patch_size=7,
        num_layers=12,
        num_heads=8,
        hidden_dim=hidden_dim,
        mlp_dim=768,
        num_classes=10,
    )
    model.conv_proj = torch.nn.Conv2d(1, hidden_dim, kernel_size=7, stride=7)
    return model


def main():
    # ── Parse args (DeepSpeed adds its own args automatically) ─
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--hidden_dim", type=int, default=256)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--local_rank", type=int, default=int(os.environ.get("LOCAL_RANK", 0)))
    parser.add_argument("--checkpoint_dir", type=str, default="checkpoints")
    parser = deepspeed.add_config_arguments(parser)
    args = parser.parse_args()

    # ── Distributed setup (deepspeed launcher handles env vars) ─
    deepspeed.init_distributed()
    world_rank = dist.get_rank()
    world_size = dist.get_world_size()
    torch.cuda.set_device(args.local_rank)

    if world_rank == 0:
        print(f"World size: {world_size} | Using ZeRO across {world_size} GPU(s)")

    # ── Data with DistributedSampler ───────────────────────────
    # DistributedSampler splits the dataset across GPUs automatically.
    # 1 GPU:  sampler gives all data to the single worker
    # N GPUs: sampler gives each worker 1/N of the data (no overlap)
    transform = Compose([ToTensor(), Normalize((0.5,), (0.5,))])
    train_dataset = FashionMNIST(root="/tmp/data", train=True, download=True, transform=transform)
    test_dataset = FashionMNIST(root="/tmp/data", train=False, download=True, transform=transform)

    train_sampler = DistributedSampler(train_dataset, num_replicas=world_size, rank=world_rank, shuffle=True)
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, sampler=train_sampler, num_workers=2)

    test_sampler = DistributedSampler(test_dataset, num_replicas=world_size, rank=world_rank, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=256, sampler=test_sampler, num_workers=2)

    # ── Model + DeepSpeed Engine ──────────────────────────────
    model = init_model(args.hidden_dim)

    model_engine, optimizer, _, _ = deepspeed.initialize(
        args=args,
        model=model,
        model_parameters=model.parameters(),
    )

    # Determine dtype: fp16 if enabled in config, otherwise fp32
    model_dtype = torch.float16 if model_engine.fp16_enabled() else torch.float32

    # ── Resume from checkpoint if exists ──────────────────────
    start_epoch = 0
    _, client_state = model_engine.load_checkpoint(args.checkpoint_dir, tag=None)
    if client_state is not None:
        start_epoch = client_state["epoch"]
        if world_rank == 0:
            print(f"Resumed from checkpoint at epoch {start_epoch}")

    if world_rank == 0:
        print(f"Model params: {sum(p.numel() for p in model.parameters()):,}")
        print(f"Device: {model_engine.device} | dtype: {model_dtype}")
        print(f"Training epochs {start_epoch + 1} to {args.epochs}")

    criterion = CrossEntropyLoss()

    # ── Training Loop ──────────────────────────────────────────
    for epoch in range(start_epoch, args.epochs):
        model_engine.train()
        train_sampler.set_epoch(epoch)  # Ensures different shuffle per epoch per GPU
        total_loss = 0.0
        correct = 0
        total = 0

        for batch_idx, (images, labels) in enumerate(train_loader):
            images = images.to(device=model_engine.device, dtype=model_dtype)
            labels = labels.to(model_engine.device)

            outputs = model_engine(images)
            loss = criterion(outputs, labels)

            model_engine.backward(loss)
            model_engine.step()

            total_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

        avg_loss = total_loss / (batch_idx + 1)
        accuracy = 100.0 * correct / total

        # Only rank 0 prints (avoid duplicate output from every GPU)
        if world_rank == 0:
            print(f"Epoch {epoch+1}/{args.epochs} | Loss: {avg_loss:.4f} | Train Acc: {accuracy:.2f}%")

        # ── Save checkpoint after every epoch ─────────────────
        # DeepSpeed saves model weights, optimizer states, and ZeRO partitions.
        # client_state stores your custom data (epoch number) for resuming.
        model_engine.save_checkpoint(
            args.checkpoint_dir,
            tag=f"epoch_{epoch+1}",
            client_state={"epoch": epoch + 1},
        )
        if world_rank == 0:
            print(f"  Checkpoint saved: {args.checkpoint_dir}/epoch_{epoch+1}")

    # ── Evaluate ───────────────────────────────────────────────
    model_engine.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device=model_engine.device, dtype=model_dtype)
            labels = labels.to(model_engine.device)
            outputs = model_engine(images)
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

    # Gather accuracy across all GPUs
    correct_tensor = torch.tensor([correct], device=model_engine.device)
    total_tensor = torch.tensor([total], device=model_engine.device)
    dist.all_reduce(correct_tensor)
    dist.all_reduce(total_tensor)

    if world_rank == 0:
        test_acc = 100.0 * correct_tensor.item() / total_tensor.item()
        print(f"Test Accuracy: {test_acc:.2f}%")

    # ── Save model (rank 0 only) ──────────────────────────────
    if world_rank == 0:
        torch.save(model_engine.module.state_dict(), "vit_fashionmnist.pt")
        print("Model saved to vit_fashionmnist.pt")

    dist.barrier()


if __name__ == "__main__":
    main()

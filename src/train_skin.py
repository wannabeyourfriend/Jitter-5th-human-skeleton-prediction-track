import jittor as jt
import numpy as np
import os
import argparse
import time
import random
import wandb

from jittor import nn
from jittor import optim

from dataset.dataset import get_dataloader, transform
from dataset.format import id_to_name
from dataset.sampler import SamplerMix
from dataset.format import num_joints
from models.skin import create_model
from models.loss import L1Loss

from dataset.exporter import Exporter

# Set Jittor flags
jt.flags.use_cuda = 1

def adjust_learning_rate(optimizer, epoch, args):
    """Adjust learning rate with warmup and decay"""
    if epoch < args.lr_warmup_epochs:
        lr = args.learning_rate
    else:
        decay_progress = (epoch - args.lr_warmup_epochs) / (args.epochs - args.lr_warmup_epochs)
        lr_range = args.learning_rate - args.lr_end
        lr = args.learning_rate - lr_range * decay_progress
    optimizer.lr = lr
    return lr

def train(args):
    """
    Main training function with MPI support
    
    Args:
        args: Command line arguments
    """
    # Initialize wandb only on rank 0
    # 修改 wandb 初始化部分
    if jt.rank == 0:
        if os.getenv('WANDB_API_KEY'):
            wandb.init(
                project=args.wandb_project,
                name=args.wandb_run_name,
                config=vars(args),
                tags=["skin_training_mpi", args.model_name]
            )
    
    # Create output directory if it doesn't exist
    log_file = None
    if jt.rank == 0:
        if not os.path.exists(args.output_dir):
            os.makedirs(args.output_dir)
        log_file = os.path.join(args.output_dir, 'training_log.txt')
        with open(log_file, 'w') as f:
            f.write(f"Starting MPI training with {jt.world_size} processes...\n")
    
    def log_message(message):
        """Helper function to log messages to file and print to console (only rank 0)"""
        if jt.rank == 0:
            with open(log_file, 'a') as f:
                f.write(f"{message}\n")
            print(message)
    
    # Log training parameters
    log_message(f"Starting training with parameters: {args}")
    log_message(f"Global batch size: {args.batch_size} across {jt.world_size} GPUs.")
    
    # Create model
    model = create_model(
        model_name=args.model_name,
        num_joints=num_joints,
    )
    
    # Log model info to wandb (only rank 0)
    if jt.rank == 0:
        total_params = sum(p.numel() for p in model.parameters())
        if os.getenv('WANDB_API_KEY'):
            wandb.log({"model/total_parameters": total_params})
    
    # Load pre-trained model if specified
    if args.pretrained_model:
        log_message(f"Loading pretrained model from {args.pretrained_model}")
        model.load(args.pretrained_model)
    
    # Create optimizer
    if args.optimizer == 'sgd':
        optimizer = optim.SGD(model.parameters(), lr=args.learning_rate, momentum=args.momentum, weight_decay=args.weight_decay)
    elif args.optimizer == 'adam':
        optimizer = optim.Adam(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    else:
        raise ValueError(f"Unknown optimizer: {args.optimizer}")
    
    # Create loss function
    criterion_mse = nn.MSELoss()
    criterion_l1 = L1Loss()
    
    # Create dataloaders
    train_loader = get_dataloader(
        data_root=args.data_root,
        data_list=args.train_data_list,
        train=True,
        batch_size=args.batch_size,
        shuffle=True,
        sampler=SamplerMix(num_samples=1024, vertex_samples=512),
        transform=transform,
        random_pose=args.random_pose,
    )
    
    if args.val_data_list:
        val_loader = get_dataloader(
            data_root=args.data_root,
            data_list=args.val_data_list,
            train=False,
            batch_size=args.batch_size,
            shuffle=False,
            sampler=SamplerMix(num_samples=1024+512, vertex_samples=512+256),
            transform=transform,
        )
    else:
        val_loader = None
    
    # Training loop
    best_loss = 99999999
    global_step = 0
    
    for epoch in range(args.epochs):
        # Adjust learning rate
        current_lr = adjust_learning_rate(optimizer, epoch, args)
        
        # Training phase
        model.train()
        epoch_train_loss_mse = jt.Var(0.0)
        epoch_train_loss_l1 = jt.Var(0.0)
        
        start_time = time.time()
        for batch_idx, data in enumerate(train_loader):
            # Get data and labels
            vertices, joints, skin = data['vertices'], data['joints'], data['skin']

            outputs = model(vertices, joints)
            loss_mse = criterion_mse(outputs, skin)
            loss_l1 = criterion_l1(outputs, skin)
            loss = 0.1 * loss_mse + loss_l1
            
            # Backward pass and optimize
            optimizer.step(loss)
            
            # Calculate statistics
            epoch_train_loss_mse += loss_mse
            epoch_train_loss_l1 += loss_l1
            
            # Log batch-level metrics to wandb (only rank 0)
            if jt.rank == 0 and global_step % args.wandb_log_freq == 0:
                wandb.log({
                    "batch/train_loss_mse": loss_mse.item(),
                    "batch/train_loss_l1": loss_l1.item(),
                    "batch/train_loss_total": loss.item(),
                    "batch/learning_rate": optimizer.lr,
                    "batch/epoch": epoch,
                    "batch/batch_idx": batch_idx
                }, step=global_step)
            
            global_step += 1
            
            # Print progress (only rank 0)
            if (batch_idx + 1) % args.print_freq == 0:
                if jt.rank == 0:
                    log_message(f"Epoch [{epoch+1}/{args.epochs}] Batch [{batch_idx+1}/{len(train_loader)}] "
                               f"Loss MSE: {loss_mse.item():.6f} L1: {loss_l1.item():.6f}")
        
        # Calculate epoch statistics with MPI reduction
        avg_train_loss_mse_local = epoch_train_loss_mse / len(train_loader)
        avg_train_loss_l1_local = epoch_train_loss_l1 / len(train_loader)

        if jt.in_mpi:
            final_avg_train_mse = avg_train_loss_mse_local.mpi_all_reduce(op='mean')
            final_avg_train_l1 = avg_train_loss_l1_local.mpi_all_reduce(op='mean')
        else:
            final_avg_train_mse = avg_train_loss_mse_local
            final_avg_train_l1 = avg_train_loss_l1_local
        
        if jt.rank == 0:
            epoch_time = time.time() - start_time
            
            # Log epoch-level training metrics to wandb
            epoch_metrics = {
                "epoch/train_loss_mse": final_avg_train_mse.item(),
                "epoch/train_loss_l1": final_avg_train_l1.item(),
                "epoch/train_loss_total": final_avg_train_mse.item() + final_avg_train_l1.item(),
                "epoch/epoch_time": epoch_time,
                "epoch/learning_rate": current_lr,
                "epoch/epoch": epoch + 1
            }
            
            log_message(f"Epoch [{epoch+1}/{args.epochs}] "
                       f"Train Loss MSE: {final_avg_train_mse.item():.6f} "
                       f"L1: {final_avg_train_l1.item():.6f} "
                       f"Time: {epoch_time:.2f}s "
                       f"LR: {current_lr:.6f}")

        # Validation phase
        if val_loader is not None and (epoch + 1) % args.val_freq == 0:
            model.eval()
            epoch_val_loss_mse = jt.Var(0.0)
            epoch_val_loss_l1 = jt.Var(0.0)
            
            show_id = np.random.randint(0, len(val_loader))
            for batch_idx, data in enumerate(val_loader):
                # Get data and labels
                vertices, joints, skin = data['vertices'], data['joints'], data['skin']
                
                # Forward pass
                outputs = model(vertices, joints)
                loss_mse = criterion_mse(outputs, skin)
                loss_l1 = criterion_l1(outputs, skin)
                
                epoch_val_loss_mse += loss_mse
                epoch_val_loss_l1 += loss_l1
                
                # export render results (only rank 0)
                if jt.rank == 0 and batch_idx == show_id and args.log_images:
                    exporter = Exporter()
                    images_to_log = {}
                    render_path = f"tmp/skin_mpi/epoch_{epoch}"
                    os.makedirs(render_path, exist_ok=True)
                    
                    for i in id_to_name:
                        name = id_to_name[i]
                        # export every joint's corresponding skinning
                        ref_path = f"{render_path}/{name}_ref.png"
                        pred_path = f"{render_path}/{name}_pred.png"
                        
                        exporter._render_skin(path=ref_path, vertices=vertices.numpy()[0], skin=skin.numpy()[0, :, i], joint=joints[0, i])
                        exporter._render_skin(path=pred_path, vertices=vertices.numpy()[0], skin=outputs.numpy()[0, :, i], joint=joints[0, i])
                        
                        # Log images to wandb
                        if os.path.exists(ref_path) and os.path.exists(pred_path):
                            images_to_log[f"validation/{name}_reference"] = wandb.Image(ref_path)
                            images_to_log[f"validation/{name}_prediction"] = wandb.Image(pred_path)
                    
                    if images_to_log:
                        wandb.log(images_to_log, step=global_step)
            
            # Calculate validation statistics with MPI reduction
            avg_val_loss_mse_local = epoch_val_loss_mse / len(val_loader)
            avg_val_loss_l1_local = epoch_val_loss_l1 / len(val_loader)

            if jt.in_mpi:
                final_avg_val_mse = avg_val_loss_mse_local.mpi_all_reduce(op='mean')
                final_avg_val_l1 = avg_val_loss_l1_local.mpi_all_reduce(op='mean')
            else:
                final_avg_val_mse = avg_val_loss_mse_local
                final_avg_val_l1 = avg_val_loss_l1_local
            
            if jt.rank == 0:
                avg_val_l1_value = final_avg_val_l1.item()
                
                # Add validation metrics to epoch metrics
                epoch_metrics.update({
                    "epoch/val_loss_mse": final_avg_val_mse.item(),
                    "epoch/val_loss_l1": avg_val_l1_value,
                    "epoch/val_loss_total": final_avg_val_mse.item() + avg_val_l1_value
                })
                
                log_message(f"Validation Loss --> MSE: {final_avg_val_mse.item():.6f} L1: {avg_val_l1_value:.6f}")
                
                # Save best model
                if avg_val_l1_value < best_loss:
                    best_loss = avg_val_l1_value
                    model_path = os.path.join(args.output_dir, 'best_model.pkl')
                    model.save(model_path)
                    log_message(f"Saved best model with L1 loss {best_loss:.6f} to {model_path}")
                    
                    # Log best model metrics to wandb
                    wandb.log({
                        "best_model/best_val_loss_l1": best_loss,
                        "best_model/epoch": epoch + 1
                    }, step=global_step)
                    
                    # Save model artifact to wandb
                    if args.save_model_to_wandb:
                        artifact = wandb.Artifact(f"best_model_epoch_{epoch+1}", type="model")
                        artifact.add_file(model_path)
                        wandb.log_artifact(artifact)
        
        # Log epoch metrics to wandb (only rank 0)
        if jt.rank == 0:
            wandb.log(epoch_metrics, step=global_step)
        
        # Save checkpoint (only rank 0)
        if jt.rank == 0 and (epoch + 1) % args.save_freq == 0:
            checkpoint_path = os.path.join(args.output_dir, f'checkpoint_epoch_{epoch+1}.pkl')
            model.save(checkpoint_path)
            log_message(f"Saved checkpoint to {checkpoint_path}")
            
            # Save checkpoint artifact to wandb
            if args.save_model_to_wandb:
                artifact = wandb.Artifact(f"checkpoint_epoch_{epoch+1}", type="model")
                artifact.add_file(checkpoint_path)
                wandb.log_artifact(artifact)
    
    # Save final model (only rank 0)
    if jt.rank == 0:
        final_model_path = os.path.join(args.output_dir, 'final_model.pkl')
        model.save(final_model_path)
        log_message(f"Training completed. Saved final model to {final_model_path}")
        
        # Save final model artifact to wandb
        if args.save_model_to_wandb:
            artifact = wandb.Artifact("final_model", type="model")
            artifact.add_file(final_model_path)
            wandb.log_artifact(artifact)
        
        # Log final training summary
        wandb.log({
            "summary/final_best_val_loss": best_loss,
            "summary/total_epochs": args.epochs,
            "summary/total_steps": global_step
        })
        
        # 修改 wandb.finish 调用
        if jt.rank == 0:
            wandb.finish()
    
    return model, best_loss

def main():
    """Parse arguments and start training"""
    parser = argparse.ArgumentParser(description='Train a point cloud model with MPI support')
    
    # Dataset parameters
    parser.add_argument('--train_data_list', type=str, required=True,
                        help='Path to the training data list file')
    parser.add_argument('--val_data_list', type=str, default='',
                        help='Path to the validation data list file')
    parser.add_argument('--data_root', type=str, default='data',
                        help='Root directory for the data files')
    
    # Model parameters
    parser.add_argument('--model_name', type=str, default='ptcnn',
                        choices=['pct', 'ptcnn', 'pct2', 'pct3', 'pctlast', 'custom_pct', 'skeleton', 'ptcnn_adv'],
                        help='Model architecture to use')
    parser.add_argument('--model_type', type=str, default='standard',
                        choices=['standard', 'enhanced'],
                        help='Model type for skeleton model')
    parser.add_argument('--pretrained_model', type=str, default='',
                        help='Path to pretrained model')
    
    # Training parameters
    parser.add_argument('--batch_size', type=int, default=128,
                        help='Global batch size for training across all GPUs')
    parser.add_argument('--epochs', type=int, default=100,
                        help='Number of training epochs')
    parser.add_argument('--optimizer', type=str, default='adam',
                        choices=['sgd', 'adam'],
                        help='Optimizer to use')
    parser.add_argument('--learning_rate', type=float, default=2e-4,
                        help='Initial learning rate (at the beginning of training)')
    parser.add_argument('--lr_end', type=float, default=1e-5,
                        help='Final learning rate (at the end of training)')
    parser.add_argument('--lr_warmup_epochs', type=int, default=10,
                        help='Number of epochs to keep the initial learning rate')
    parser.add_argument('--weight_decay', type=float, default=1e-4,
                        help='Weight decay (L2 penalty)')
    parser.add_argument('--momentum', type=float, default=0.9,
                        help='Momentum for SGD optimizer')
    parser.add_argument('--random_pose', type=int, default=0,
                        help='Apply random pose to asset')
    
    # Output parameters
    parser.add_argument('--output_dir', type=str, default='output/skin_mpi',
                        help='Directory to save output files')
    parser.add_argument('--print_freq', type=int, default=10,
                        help='Print frequency')
    parser.add_argument('--save_freq', type=int, default=10,
                        help='Save frequency')
    parser.add_argument('--val_freq', type=int, default=1,
                        help='Validation frequency')
    
    # Wandb parameters
    parser.add_argument('--wandb_project', type=str, default='skin-training-mpi',
                        help='Wandb project name')
    parser.add_argument('--wandb_run_name', type=str, default=None,
                        help='Wandb run name (auto-generated if not specified)')
    parser.add_argument('--wandb_log_freq', type=int, default=10,
                        help='Frequency of logging to wandb (in steps)')
    parser.add_argument('--log_images', action='store_true',
                        help='Log validation images to wandb')
    parser.add_argument('--save_model_to_wandb', action='store_true',
                        help='Save model checkpoints as wandb artifacts')
    
    args = parser.parse_args()
    
    # Auto-generate run name if not specified (only rank 0)
    if args.wandb_run_name is None:
        args.wandb_run_name = f"{args.model_name}_mpi_lr{args.learning_rate}_bs{args.batch_size}_{int(time.time())}"
    
    # Start training
    train(args)

def seed_all(seed):
    """Set random seeds for reproducibility with MPI support"""
    jt.set_global_seed(seed + jt.rank)
    np.random.seed(seed + jt.rank)
    random.seed(seed + jt.rank)

if __name__ == '__main__':
    seed_all(123)
    main()
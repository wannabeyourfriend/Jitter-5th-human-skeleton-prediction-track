def adjust_learning_rate(optimizer, epoch, args):
    """Sets the learning rate for the optimizer based on the current epoch."""
    if epoch < args.lr_warmup_epochs:
        lr = args.learning_rate
    else:
        # Linear decay
        decay_progress = (epoch - args.lr_warmup_epochs) / (args.epochs - args.lr_warmup_epochs)
        lr_range = args.learning_rate - args.lr_end
        lr = args.learning_rate - lr_range * decay_progress
    optimizer.lr = lr
    return lr
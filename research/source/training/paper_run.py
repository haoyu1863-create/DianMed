"""Matched full FT, optional fresh sample order and low-memory validation."""
import argparse
import os
import random
from pathlib import Path
import run_weight_ablation as a

u = a.u
original_verify = a.verify_inputs
original_plan = a.plan


def inputs():
    cfg, rows, batches, dev = original_verify()
    if args.order:
        # Keep the exact same training subset and batch sizes across orders.
        block = batches[:args.steps]
        random.Random(args.order).shuffle(block)
        batches[:args.steps] = block
    return cfg, rows, batches, dev


def plan(cfg, rows, batches, command):
    return dict(original_plan(cfg, rows, batches, command),
                order_seed=args.order, order_hash=u.digest(batches[:args.steps]),
                script=u.sha(Path(__file__)), checkpoint_above=512)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--order', type=int, default=0)
    p.add_argument('--steps', type=int, default=400)
    p.add_argument('--passage-weights', type=int, nargs='+', default=[10,30,50,70,0,100], choices=range(101))
    p.add_argument('--stage', choices=['prepare','train','preflight'], default='train')
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    args.save_every = 0
    args.keep_resume = args.download_model = False
    a.verify_inputs, a.plan = inputs, plan
    if args.stage != 'prepare':
        import run_fullft as r
        original_loss = u.assistant_loss

        def loss(model, row, device, chunk):
            # Recompute only on long samples. Never change data, scaling or precision.
            long = len(row['ids']) > 512
            if long != model.is_gradient_checkpointing:
                if long:
                    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
                else:
                    model.gradient_checkpointing_disable()
            return original_loss(model, row, device, chunk)

        u.assistant_loss = loss
    a.run(args)

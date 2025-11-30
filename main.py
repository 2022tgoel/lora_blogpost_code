from datasets import load_dataset
from peft import LoraConfig
from trl import SFTTrainer, SFTConfig
from transformers import (
    TrainerCallback,
    TrainerControl,
    TrainerState,
    TrainingArguments,
)
import torch
import matplotlib.pyplot as plt
import numpy as np
import os
from tqdm import tqdm
from data_prep import prepare_data
from transformers import AutoTokenizer


# Load dataset once
tokenizer = AutoTokenizer.from_pretrained("meta-llama/Llama-3.2-1B")
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token
train_tok, eval_tok, data_collator = prepare_data(
    tokenizer,
    dataset_name="allenai/tulu-3-sft-mixture",
    train_split="train",
    eval_split="train",
    max_len=2048,
    max_train_samples=20000,
    max_eval_samples=1000,
)


# Custom trainer that optimizes only LoRA adapter params, excluding base weights if in lora mode, otherwise all weights
class CustomSFTTrainer(SFTTrainer):
    def __init__(self, *args, **kwargs):
        self.use_lora = kwargs.get("use_lora", True)
        del kwargs["use_lora"]
        super().__init__(*args, **kwargs)

    def create_optimizer(self):
        if self.optimizer is not None:
            return
        opt_cls, opt_kwargs = self.get_optimizer_cls_and_kwargs(self.args)
        decay_parameters = self.get_decay_parameter_names(self.model)
        lora_named_params = [
            (n, p)
            for n, p in self.model.named_parameters()
            if ((not self.use_lora or "lora_" in n) and p.requires_grad)
            or (not self.use_lora and p.requires_grad)
        ]

        decay_group = [p for n, p in lora_named_params if n in decay_parameters]
        nodecay_group = [p for n, p in lora_named_params if n not in decay_parameters]
        param_groups = [
            {"params": decay_group},
            {"params": nodecay_group, "weight_decay": 0.0},
        ]

        self.optimizer = opt_cls(param_groups, **opt_kwargs)


def top_singular_vector(M):
    # M: [m, n] matrix
    U, S, Vh = torch.linalg.svd(M, full_matrices=False)
    if Vh[0, 0] < 0:
        Vh = -Vh
        S = -S
    if U[0, 0] < 0:
        U = -U
        S = -S
    v0 = Vh[0]
    u0 = U[:, 0]
    s0 = S[0]
    return v0, u0, s0


def run_lora_experiment(lr, use_lora: bool = True, use_better_init: bool = False):
    """Run LoRA experiment with given learning rate"""
    print(f"Running LoRA experiment with LR={lr}")

    peft_config = LoraConfig(r=1, lora_alpha=32, target_modules="all-linear")

    training_args = SFTConfig(
        learning_rate=lr,
        per_device_train_batch_size=16,
        gradient_accumulation_steps=1,
        num_train_epochs=1,
        max_steps=100,
        lr_scheduler_type="constant",
    )

    trainer = CustomSFTTrainer(
        model="meta-llama/Llama-3.2-3B",
        train_dataset=train_tok,
        eval_dataset=eval_tok,
        peft_config=peft_config if use_lora else None,
        args=training_args,
        data_collator=data_collator,
        use_lora=use_lora,
    )

    # Register hooks on base weights of LoRA layers
    for name, module in trainer.model.named_modules():
        if (
            hasattr(module, "lora_A")
            and hasattr(module, "lora_B")
            and hasattr(module, "weight")
        ):
            module.get_base_layer().weight.requires_grad_(True)

    # Track final NLL
    final_nll = None

    class NLLCallback(TrainerCallback):
        def __init__(self):
            self.grads = {}

        def on_optimizer_step(self, args, state, control, **kwargs):
            step = state.global_step
            if step == 0 and use_better_init:
                for name, module in trainer.model.named_modules():
                    if (
                        hasattr(module, "lora_A")
                        and hasattr(module, "lora_B")
                        and hasattr(module, "weight")
                        and module.weight.requires_grad
                    ):
                        self.grads[name] = module.weight.grad.detach().clone()

        def on_step_end(self, args, state, control, logs=None, **kwargs):
            step = state.global_step
            if step == 1 and use_better_init:
                for name, module in trainer.model.named_modules():
                    if (
                        hasattr(module, "lora_A")
                        and hasattr(module, "lora_B")
                        and hasattr(module, "weight")
                        and module.weight.requires_grad
                    ):
                        with torch.no_grad():
                            g = self.grads[name]
                            v, u, s = top_singular_vector(g)
                            module.lora_A["default"].weight.data = (
                                v[None, :] * module.lora_A["default"].weight.data.norm()
                            )

        def on_log_end(self, args, state, control, logs=None, **kwargs):
            nonlocal final_nll
            if logs and "train_loss" in logs:
                final_nll = logs["train_loss"]

        def on_train_end(self, args, state, control, **kwargs):
            nonlocal final_nll
            # Get the final loss from the training state if not already set
            if (
                final_nll is None
                and hasattr(state, "log_history")
                and state.log_history
            ):
                # Get the last logged loss
                for log_entry in reversed(state.log_history):
                    if "train_loss" in log_entry:
                        final_nll = log_entry["train_loss"]
                        break
            # If still None, try to get from the last metrics
            if (
                final_nll is None
                and hasattr(state, "log_history")
                and state.log_history
            ):
                # Fallback to any loss metric
                for log_entry in reversed(state.log_history):
                    if "loss" in log_entry:
                        final_nll = log_entry["loss"]
                        break

    trainer.add_callback(NLLCallback())
    trainer.train()

    return final_nll


if __name__ == "__main__":
    lora_results = []
    lora_results_better_init = []
    fullft_results = []
    # Run experiments
    print("Starting learning rate sweep...")

    # lora_lrs = [0.01, 0.05, 0.1, 0.5, 1, 5]
    lora_lrs = [1e-6, 5e-6, 1e-5, 5e-5, 1e-4, 5e-4, 1e-3, 5e-3]
    for lr in tqdm(lora_lrs, desc="Learning Rate Sweep"):
        # Run LoRA experiment
        lora_nll = run_lora_experiment(lr=lr, use_lora=True, use_better_init=False)
        print(f"LoRA NLL: {lora_nll}")
        lora_results.append((lr, lora_nll))

        lora_nll_better_init = run_lora_experiment(
            lr=lr, use_lora=True, use_better_init=True
        )
        print(f"LoRA NLL with better init: {lora_nll_better_init}")
        lora_results_better_init.append((lr, lora_nll_better_init))

        fullft_nll = run_lora_experiment(lr=lr, use_lora=False, use_better_init=False)
        print(f"FullFT NLL: {fullft_nll}")
        fullft_results.append((lr, fullft_nll))

    # Extract results for plotting
    lora_lrs, lora_nlls = zip(*lora_results) if lora_results else ([], [])
    lora_lrs_better_init, lora_nlls_better_init = (
        zip(*lora_results_better_init) if lora_results_better_init else ([], [])
    )
    fullft_lrs, fullft_nlls = zip(*fullft_results) if fullft_results else ([], [])
    # Print summary
    print("\n=== Learning Rate Sweep Results ===")
    print("LoRA Results:")
    for lr, nll in lora_results:
        print(f"  LR={lr}: NLL={nll}")

    print("LoRA Results with better init:")
    for lr, nll in lora_results_better_init:
        print(f"  LR={lr}: NLL={nll}")

    print("FullFT Results:")
    for lr, nll in fullft_results:
        print(f"  LR={lr}: NLL={nll}")

    # Plot results
    plt.plot(lora_lrs, lora_nlls, label="LoRA")
    plt.plot(lora_lrs_better_init, lora_nlls_better_init, label="LoRA with SVD init")
    plt.plot(fullft_lrs, fullft_nlls, label="FullFT")
    plt.xlabel("Learning Rate")
    plt.ylabel("NLL")
    plt.ylim(1.5, 2.6)
    plt.xscale("log")
    plt.legend()
    plt.savefig(f"results/lora_vs_fullft.png")

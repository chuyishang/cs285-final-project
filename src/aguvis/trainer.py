# trainer.py

from datetime import timedelta
from typing import Optional

import torch
import torch.distributed as dist
from torch.utils.data import DataLoader, RandomSampler

import transformers
from accelerate import Accelerator, DataLoaderConfiguration
from accelerate.utils import GradientAccumulationPlugin, InitProcessGroupKwargs
from transformers import Trainer
from transformers.trainer import (
    ALL_LAYERNORM_LAYERS,
    get_parameter_names,
    has_length,
    is_accelerate_available,
    is_datasets_available,
    is_sagemaker_mp_enabled,
)
from transformers.trainer_pt_utils import LengthGroupedSampler as HFLengthGroupedSampler
from transformers.trainer_utils import seed_worker
from transformers.utils import logging

if is_datasets_available():
    import datasets

# --- Helper Functions for Distributed Training (from AGUVISTrainer) ---

def rank0_print(*args):
    """Prints only from the main process (rank 0) in a distributed setting."""
    if dist.is_initialized():
        if dist.get_rank() == 0:
            print(f"Rank {dist.get_rank()}: ", *args)
    else:
        print(*args)

def maybe_zero_3(param, name=None):
    """
    Helper function to safely gather a parameter tensor for saving,
    especially when using DeepSpeed's ZeRO Stage 3 where parameters are partitioned.
    """
    from deepspeed import zero
    from deepspeed.runtime.zero.partition_parameters import ZeroParamStatus
    
    if hasattr(param, "ds_id"):
        # This parameter is managed by DeepSpeed
        if param.ds_status == ZeroParamStatus.NOT_AVAILABLE:
            # This can happen if the parameter is not needed on this rank
            pass
        with zero.GatheredParameters([param]):
            # Gather the full parameter from all GPUs
            param = param.data.detach().cpu().clone()
    else:
        # This is a regular parameter, just move it to CPU
        param = param.detach().cpu().clone()
    return param

def get_mm_adapter_state_maybe_zero_3(named_params, keys_to_match):
    """
    Gathers the state dict for specific parts of the model (e.g., vision adapters)
    under ZeRO Stage 3.
    """
    to_return = {k: t for k, t in named_params if any(key_match in k for key_match in keys_to_match)}
    to_return = {k: maybe_zero_3(v, name=k).cpu() for k, v in to_return.items()}
    return to_return

def safe_save_model_for_hf_trainer(trainer: transformers.Trainer, output_dir: str):
    """Collects the state dict and dump to disk."""
    trainer.accelerator.wait_for_everyone()
    torch.cuda.synchronize()

    if trainer.deepspeed:
        trainer.save_model(output_dir)
        return

    state_dict = trainer.model.state_dict()
    if trainer.args.should_save:
        cpu_state_dict = {key: value.cpu() for key, value in state_dict.items()}
        del state_dict
        trainer._save(output_dir, state_dict=cpu_state_dict)

class GroundingSFTTrainer(Trainer):
    """
    Inspired by Aguvis Trainer setup for SFT
    This trainer includes support for:
    - DeepSpeed and FSDP via Accelerate.
    - A custom data sampler that groups by multimodal length for efficiency.
    - Best-practice optimizer configuration (no weight decay on biases/LayerNorms).
    """

    def create_accelerator_and_postprocess(self):
        """
        Overrides the base method to provide a robust setup for Accelerate,
        enabling DeepSpeed and FSDP with fine-grained control.
        """
        grad_acc_kwargs = {"num_steps": self.args.gradient_accumulation_steps}
        grad_acc_kwargs["sync_with_dataloader"] = False
        gradient_accumulation_plugin = GradientAccumulationPlugin(**grad_acc_kwargs)
        accelerator_kwargs = InitProcessGroupKwargs(timeout=timedelta(weeks=52)) # Long timeout for large clusters

        self.dataloader_config = DataLoaderConfiguration(
            dispatch_batches=self.args.dispatch_batches,
            split_batches=self.args.split_batches,
        )
        self.accelerator = Accelerator(
            dataloader_config=self.dataloader_config,
            deepspeed_plugin=self.args.deepspeed_plugin,
            gradient_accumulation_plugin=gradient_accumulation_plugin,
            kwargs_handlers=[accelerator_kwargs],
        )
        self.gather_function = self.accelerator.gather_for_metrics
        self.is_deepspeed_enabled = getattr(self.accelerator.state, "deepspeed_plugin", None) is not None
        self.is_fsdp_enabled = getattr(self.accelerator.state, "fsdp_plugin", None) is not None

        if self.is_deepspeed_enabled and getattr(self.args, "hf_deepspeed_config", None) is None:
            self.propagate_args_to_deepspeed()

    def _get_train_sampler(self) -> Optional[torch.utils.data.Sampler]:
        """
        Overrides the base method to add a custom sampler that groups batches
        by the combined length of their modalities (text + vision tokens).
        This is a key optimization for multimodal training.
        """
        if self.train_dataset is None or not has_length(self.train_dataset):
            return None

        # This is the custom logic from AGUVISTrainer
        if getattr(self.args, "group_by_modality_length", False):
            rank0_print("Using modality length grouped sampler.")
            # Your dataset must have a 'modality_lengths' attribute for this to work
            lengths = self.train_dataset.modality_lengths
            return HFLengthGroupedSampler(
                self.args.train_batch_size * self.args.gradient_accumulation_steps,
                dataset=self.train_dataset,
                lengths=lengths,
            )
        # Fallback to standard length grouping or random sampling
        elif self.args.group_by_length:
            return super()._get_train_sampler()
        else:
            return RandomSampler(self.train_dataset)

    def get_train_dataloader(self) -> DataLoader:
        """
        Standard implementation, but benefits from the custom _get_train_sampler.
        """
        if self.train_dataset is None:
            raise ValueError("Trainer: training requires a train_dataset.")
        
        train_dataset = self.train_dataset
        if is_datasets_available() and isinstance(train_dataset, datasets.Dataset):
            train_dataset = self._remove_unused_columns(train_dataset, description="training")

        dataloader_params = {
            "batch_size": self._train_batch_size,
            "collate_fn": self.data_collator,
            "num_workers": self.args.dataloader_num_workers,
            "pin_memory": self.args.dataloader_pin_memory,
        }

        if not isinstance(train_dataset, torch.utils.data.IterableDataset):
            dataloader_params["sampler"] = self._get_train_sampler()
            dataloader_params["drop_last"] = self.args.dataloader_drop_last
            dataloader_params["worker_init_fn"] = seed_worker

        return self.accelerator.prepare(DataLoader(train_dataset, **dataloader_params))

    def create_optimizer(self):
        """

        Sets up the AdamW optimizer, separating parameters that should not have
        weight decay applied (biases and LayerNorm weights). This is a standard
        best practice.
        """
        if is_sagemaker_mp_enabled():
            return super().create_optimizer()
        
        if self.optimizer is None:
            decay_parameters = get_parameter_names(self.model, ALL_LAYERNORM_LAYERS)
            decay_parameters = [name for name in decay_parameters if "bias" not in name]
            
            optimizer_grouped_parameters = [
                {
                    "params": [
                        p for n, p in self.model.named_parameters() if (n in decay_parameters and p.requires_grad)
                    ],
                    "weight_decay": self.args.weight_decay,
                },
                {
                    "params": [
                        p for n, p in self.model.named_parameters() if (n not in decay_parameters and p.requires_grad)
                    ],
                    "weight_decay": 0.0,
                },
            ]

            optimizer_cls, optimizer_kwargs = Trainer.get_optimizer_cls_and_kwargs(self.args)
            self.optimizer = optimizer_cls(optimizer_grouped_parameters, **optimizer_kwargs)
        
        return self.optimizer
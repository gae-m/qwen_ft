from transformers import Trainer

class PairedLossLoggingTrainer(Trainer):
    """
    1. Applies differential learning rates (`head_lr` for classifier, `learning_rate` for LoRA).
    2. Accumulates `bce_loss` and `rank_loss` across micro-steps and logs their exact
       window averages alongside `Trainer`'s total `loss` on every `logging_steps`.
    """

    def __init__(self, *args, head_lr: float = 5e-4, **kwargs):
        super().__init__(*args, **kwargs)
        self.head_lr = head_lr
        self._bce_loss_sum = 0.0
        self._rank_loss_sum = 0.0
        self._loss_micro_steps = 0

    def create_optimizer(self):
        if self.optimizer is None:
            decay_params = set(self.get_decay_parameter_names(self.model))
            lora_decay, lora_no_decay, head_decay, head_no_decay = [], [], [], []

            for name, param in self.model.named_parameters():
                if not param.requires_grad:
                    continue
                # Substring check remains safe even if wrapped by DDP or torch.compile
                is_head = "classifier." in name
                is_decay = name in decay_params
                if is_head and is_decay:
                    head_decay.append(param)
                elif is_head:
                    head_no_decay.append(param)
                elif is_decay:
                    lora_decay.append(param)
                else:
                    lora_no_decay.append(param)

            optimizer_grouped_parameters = [
                {"params": lora_decay, "weight_decay": self.args.weight_decay, "lr": self.args.learning_rate},
                {"params": lora_no_decay, "weight_decay": 0.0, "lr": self.args.learning_rate},
                {"params": head_decay, "weight_decay": self.args.weight_decay, "lr": self.head_lr},
                {"params": head_no_decay, "weight_decay": 0.0, "lr": self.head_lr},
            ]
            optimizer_cls, optimizer_kwargs = Trainer.get_optimizer_cls_and_kwargs(self.args)
            self.optimizer = optimizer_cls(optimizer_grouped_parameters, **optimizer_kwargs)
        return self.optimizer

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        outputs = model(**inputs)
        loss = outputs["loss"]

        # Accumulate detached Python floats during training micro-steps (zero graph retention)
        if model.training and "bce_loss" in outputs and "rank_loss" in outputs:
            self._bce_loss_sum += outputs["bce_loss"].float().item()
            self._rank_loss_sum += outputs["rank_loss"].float().item()
            self._loss_micro_steps += 1

        return (loss, outputs) if return_outputs else loss

    def log(self, logs: dict[str, float], *args, **kwargs) -> None:
        # Inject averaged components only on training step logs (which always contain `"loss"`)
        if "loss" in logs and self._loss_micro_steps > 0:
            avg_bce = self._bce_loss_sum / self._loss_micro_steps
            avg_rank = self._rank_loss_sum / self._loss_micro_steps
            rank_weight = getattr(self.accelerator.unwrap_model(self.model), "rank_loss_weight", 1.0)

            logs["bce_loss"] = round(avg_bce, 4)
            logs["rank_loss"] = round(avg_rank, 4)
            logs["rank_loss_weighted"] = round(avg_rank * rank_weight, 4)

            self._bce_loss_sum = 0.0
            self._rank_loss_sum = 0.0
            self._loss_micro_steps = 0

        super().log(logs, *args, **kwargs)
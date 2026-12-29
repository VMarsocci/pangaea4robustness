import hashlib
import os as os
import pathlib
import pprint
import sys
import time

import hydra
import torch
from hydra.conf import HydraConf
from hydra.core.hydra_config import HydraConfig
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from pangaea.datasets.adversarial_cache import AdversarialMixDataset
from pangaea.datasets.base import GeoFMDataset, GeoFMSubset, RawGeoFMDataset
from pangaea.decoders.base import Decoder
from pangaea.encoders.base import Encoder
from pangaea.engine.evaluator import Evaluator
from pangaea.engine.trainer import Trainer
from pangaea.utils.collate_fn import get_collate_fn
from pangaea.utils.logger import init_logger
from pangaea.utils.subset_sampler import get_subset_indices
from pangaea.utils.utils import (
    fix_seed,
    get_best_model_ckpt_path,
    get_final_model_ckpt_path,
    get_generator,
    seed_worker,
)


class _ModelModuleWrapper(torch.nn.Module):
    def __init__(self, module: torch.nn.Module) -> None:
        super().__init__()
        self.module = module

    def forward(self, *args, **kwargs):
        return self.module(*args, **kwargs)


def get_exp_info(hydra_config: HydraConf) -> dict[str, str]:
    """Create a unique experiment name based on the choices made in the config.

    Args:
        hydra_config (HydraConf): hydra config.

    Returns:
        str: experiment information.
    """
    choices = OmegaConf.to_container(hydra_config.runtime.choices)
    cfg_hash = hashlib.sha1(
        OmegaConf.to_yaml(hydra_config).encode(), usedforsecurity=False
    ).hexdigest()[:6]
    timestamp = time.strftime("%Y%m%d_%H%M%S", time.localtime())
    fm = choices["encoder"]
    decoder = choices["decoder"]
    ds = choices["dataset"]
    task = choices["task"]
    exp_info = {
        "timestamp": timestamp,
        "fm": fm,
        "decoder": decoder,
        "ds": ds,
        "task": task,
        "exp_name": f"{timestamp}_{cfg_hash}_{fm}_{decoder}_{ds}",
    }
    return exp_info


@hydra.main(version_base=None, config_path="../configs", config_name="train")
def main(cfg: DictConfig) -> None:
    """Geofm-bench main function.

    Args:
        cfg (DictConfig): main_config
    """
    # fix all random seeds
    fix_seed(cfg.seed)
    train_run = cfg.train
    # distributed training variables
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    use_distributed = world_size > 1

    if torch.cuda.is_available():
        device_count = torch.cuda.device_count()
        if local_rank >= device_count:
            raise ValueError(
                f"LOCAL_RANK={local_rank} but only {device_count} CUDA device(s) available."
            )
        device = torch.device("cuda", local_rank)
        torch.cuda.set_device(device)
    else:
        device = torch.device("cpu")

    if use_distributed:
        backend = "nccl" if device.type == "cuda" else "gloo"
        torch.distributed.init_process_group(backend=backend)
    if train_run:
        exp_info = get_exp_info(HydraConfig.get())
        exp_name = exp_info["exp_name"]
        task_name = exp_info["task"]
        exp_dir = pathlib.Path(cfg.work_dir) / exp_name
        exp_dir.mkdir(parents=True, exist_ok=True)
        logger_path = exp_dir / "train.log"
        config_log_dir = exp_dir / "configs"
        config_log_dir.mkdir(exist_ok=True)
        # init wandb
        if cfg.task.trainer.use_wandb and rank == 0:
            import wandb

            wandb_cfg = OmegaConf.to_container(cfg, resolve=True)
            wandb.init(
                project="geofm-bench",
                name=exp_name,
                config=wandb_cfg,
            )
            cfg["wandb_run_id"] = wandb.run.id
        OmegaConf.save(cfg, config_log_dir / "config.yaml")

    else:
        test_cfg = cfg
        exp_dir = pathlib.Path(cfg.ckpt_dir)
        exp_name = exp_dir.name
        # load training config
        cfg_path = exp_dir / "configs" / "config.yaml"
        cfg = OmegaConf.load(cfg_path)

        cfg.train = False
        cfg.ckpt_dir = str(exp_dir)

        # preserve test-time runtime options from test config
        for key in [
            "use_wandb",
            "use_final_ckpt",
            "test_batch_size",
            "test_num_workers",
            "test_log_name",
            "adv_cache_dir",
            "adv_ratio",
        ]:
            if key in test_cfg:
                cfg[key] = test_cfg[key]

        # optional cross-testing: evaluate checkpoint on another dataset or root
        config_root = pathlib.Path(__file__).resolve().parents[1] / "configs"
        cross_test_dataset = test_cfg.get("cross_test_dataset")
        if cross_test_dataset:
            dataset_cfg_path = config_root / "dataset" / f"{cross_test_dataset}.yaml"
            if not dataset_cfg_path.exists():
                raise ValueError(
                    f"Dataset config not found: {dataset_cfg_path}. "
                    "Check cross_test_dataset."
                )
            cfg.dataset = OmegaConf.load(dataset_cfg_path)

        cross_test_preprocessing = test_cfg.get("cross_test_preprocessing")
        if cross_test_preprocessing:
            preprocessing_cfg_path = (
                config_root / "preprocessing" / f"{cross_test_preprocessing}.yaml"
            )
            if not preprocessing_cfg_path.exists():
                raise ValueError(
                    f"Preprocessing config not found: {preprocessing_cfg_path}. "
                    "Check cross_test_preprocessing."
                )
            cfg.preprocessing = OmegaConf.load(preprocessing_cfg_path)

        cross_test_root_path = test_cfg.get("cross_test_root_path")
        if cross_test_root_path:
            cfg.dataset.root_path = cross_test_root_path

        test_log_name = test_cfg.get("test_log_name")
        if test_log_name:
            logger_path = exp_dir / test_log_name
        else:
            logger_path = exp_dir / "test.log"

        if cfg.task.trainer.use_wandb and rank == 0:
            import wandb

            wandb_cfg = OmegaConf.to_container(cfg, resolve=True)
            wandb.init(
                project="geofm-bench",
                name=exp_name,
                config=wandb_cfg,
                id=cfg.get("wandb_run_id"),
                resume="allow",
            )

    logger = init_logger(logger_path, rank=rank)
    logger.info("============ Initialized logger ============")
    logger.info(pprint.pformat(OmegaConf.to_container(cfg), compact=True).strip("{}"))
    logger.info("The experiment is stored in %s\n" % exp_dir)
    logger.info(f"Device used: {device}")

    encoder: Encoder = instantiate(cfg.encoder)
    encoder.load_encoder_weights(logger)
    logger.info("Built {}.".format(encoder.model_name))

    encoder_param_ids = {id(p) for p in encoder.parameters()}
    if cfg.get("freeze_encoder_weights", False):
        for p in encoder.parameters():
            p.requires_grad_(False)
        logger.info(
            "freeze_encoder_weights=true: encoder weights will not be updated "
            "(finetune must still be true for attack/AT gradients to reach the input)."
        )

    # prepare the decoder (segmentation/regression)
    decoder: Decoder = instantiate(
        cfg.decoder,
        encoder=encoder,
    )
    decoder.to(device)
    if use_distributed:
        ddp_kwargs = {"find_unused_parameters": cfg.finetune}
        if device.type == "cuda":
            ddp_kwargs["device_ids"] = [local_rank]
            ddp_kwargs["output_device"] = local_rank
        decoder = torch.nn.parallel.DistributedDataParallel(
            decoder,
            **ddp_kwargs,
        )
    else:
        decoder = _ModelModuleWrapper(decoder)
    logger.info(
        "Built {} for with {} encoder.".format(
            decoder.module.model_name, type(encoder).__name__
        )
    )

    modalities = list(encoder.input_bands.keys())
    collate_fn = get_collate_fn(modalities)

    # training
    if train_run or cfg.task.trainer.model == "knn_probe":
        # get preprocessor
        train_preprocessor = instantiate(
            cfg.preprocessing.train,
            dataset_cfg=cfg.dataset,
            encoder_cfg=cfg.encoder,
            _recursive_=False,
        )
        val_preprocessor = instantiate(
            cfg.preprocessing.val,
            dataset_cfg=cfg.dataset,
            encoder_cfg=cfg.encoder,
            _recursive_=False,
        )

        # get datasets
        raw_train_dataset: RawGeoFMDataset = instantiate(cfg.dataset, split="train")
        raw_val_dataset: RawGeoFMDataset = instantiate(cfg.dataset, split="val")

        if 0 < cfg.limited_label_train < 1:
            indices = get_subset_indices(
                raw_train_dataset,
                task=task_name,
                strategy=cfg.limited_label_strategy,
                label_fraction=cfg.limited_label_train,
                num_bins=cfg.stratification_bins,
                logger=logger,
            )
            raw_train_dataset = GeoFMSubset(raw_train_dataset, indices)

        if 0 < cfg.limited_label_val < 1:
            indices = get_subset_indices(
                raw_val_dataset,
                task=task_name,
                strategy=cfg.limited_label_strategy,
                label_fraction=cfg.limited_label_val,
                num_bins=cfg.stratification_bins,
                logger=logger,
            )
            raw_val_dataset = GeoFMSubset(raw_val_dataset, indices)

        train_dataset = GeoFMDataset(
            raw_train_dataset, train_preprocessor, cfg.data_replicate
        )
        val_dataset = GeoFMDataset(
            raw_val_dataset, val_preprocessor, cfg.data_replicate
        )

        if cfg.get("adv_cache_dir", None):
            train_dataset = AdversarialMixDataset(
                train_dataset, cfg.adv_cache_dir, cfg.get("adv_ratio", 1.0)
            )
            logger.info(
                f"Static AT enabled: adv_cache_dir={cfg.adv_cache_dir}, "
                f"adv_ratio={cfg.get('adv_ratio', 1.0)}"
            )

        logger.info("Built {} dataset.".format(cfg.dataset.dataset_name))

        logger.info(
            f"Total number of train patches: {len(train_dataset)}\n"
            f"Total number of validation patches: {len(val_dataset)}\n"
        )

        # get train val data loaders
        train_loader = DataLoader(
            train_dataset,
            sampler=DistributedSampler(
                train_dataset,
                **({} if use_distributed else {"num_replicas": 1, "rank": 0}),
            ),
            batch_size=cfg.batch_size,
            num_workers=cfg.num_workers,
            pin_memory=True,
            # persistent_workers=True causes memory leak
            persistent_workers=False,
            worker_init_fn=seed_worker,
            generator=get_generator(cfg.seed),
            drop_last=True,
            collate_fn=collate_fn,
        )

        val_loader = DataLoader(
            val_dataset,
            sampler=DistributedSampler(
                val_dataset,
                **({} if use_distributed else {"num_replicas": 1, "rank": 0}),
            ),
            batch_size=cfg.test_batch_size,
            num_workers=cfg.test_num_workers,
            pin_memory=True,
            persistent_workers=False,
            worker_init_fn=seed_worker,
            # generator=g,
            drop_last=False,
            collate_fn=collate_fn,
        )

        criterion = instantiate(cfg.criterion)
        if cfg.get("freeze_encoder_weights", False):
            optim_params = [p for p in decoder.parameters() if id(p) not in encoder_param_ids]
        else:
            optim_params = decoder.parameters()
        optimizer = instantiate(cfg.optimizer, params=optim_params)
        lr_scheduler = instantiate(
            cfg.lr_scheduler,
            optimizer=optimizer,
            total_iters=len(train_loader) * cfg.task.trainer.n_epochs,
        )

        val_evaluator: Evaluator = instantiate(
            cfg.task.evaluator,
            val_loader=val_loader,
            exp_dir=exp_dir,
            device=device,
        )
        trainer: Trainer = instantiate(
            cfg.task.trainer,
            model=decoder,
            train_loader=train_loader,
            lr_scheduler=lr_scheduler,
            optimizer=optimizer,
            criterion=criterion,
            evaluator=val_evaluator,
            exp_dir=exp_dir,
            device=device,
        )
        adv_train_cfg = cfg.get("adv_train", None)
        if adv_train_cfg is not None and adv_train_cfg.get("enabled", False):
            if cfg.get("adv_cache_dir", None):
                raise ValueError("adv_train.enabled (min-max AT) and adv_cache_dir (static AT) are mutually exclusive")
            if adv_train_cfg.get("mix", "replace") not in ("replace", "half"):
                raise ValueError(f"adv_train.mix must be 'replace' or 'half', got {adv_train_cfg.mix!r}")
            trainer.adv_train = OmegaConf.to_container(adv_train_cfg, resolve=True)
            logger.info(f"Min-max AT enabled: {trainer.adv_train}")

        # resume training if model_checkpoint is provided
        if cfg.ckpt_dir is not None:
            trainer.load_model(cfg.ckpt_dir)

        trainer.train()

    
    # Evaluation
    test_preprocessor = instantiate(
        cfg.preprocessing.test,
        dataset_cfg=cfg.dataset,
        encoder_cfg=cfg.encoder,
        _recursive_=False,
    )

    # get datasets
    raw_test_dataset: RawGeoFMDataset = instantiate(cfg.dataset, split="test")
    test_dataset = GeoFMDataset(raw_test_dataset, test_preprocessor)

    # NOTE: guarded on `not train_run` -- when train_run is True, cfg.adv_cache_dir (if set) was
    # supplied on the CLI to wrap the TRAIN dataset for static AT (see the analogous block above)
    # and is never reset before this post-training auto-eval runs in the same process. Applying it
    # here too would silently score the post-training test against the cached *train*-split
    # adversarial set instead of the real test set. Genuine `--config-name=test` runs are unaffected:
    # there train_run is False and cfg.adv_cache_dir has already gone through the whitelist-restore
    # above, which is the only place it's meant to drive this block.
    if not train_run and cfg.get("adv_cache_dir", None):
        test_dataset = AdversarialMixDataset(
            test_dataset, cfg.adv_cache_dir, cfg.get("adv_ratio", 1.0)
        )
        logger.info(
            f"Evaluating against cached adversarial test set: adv_cache_dir={cfg.adv_cache_dir}, "
            f"adv_ratio={cfg.get('adv_ratio', 1.0)}"
        )

    test_loader = DataLoader(
        test_dataset,
        sampler=DistributedSampler(
            test_dataset,
            shuffle=False,
            **({} if use_distributed else {"num_replicas": 1, "rank": 0}),
        ),
        batch_size=cfg.test_batch_size,
        num_workers=cfg.test_num_workers,
        pin_memory=True,
        persistent_workers=False,
        drop_last=False,
        collate_fn=collate_fn,
    )
    test_evaluator: Evaluator = instantiate(
        cfg.task.evaluator,
        val_loader=test_loader,
        exp_dir=exp_dir,
        device=device,
    )

    if cfg.use_final_ckpt:
        model_ckpt_path = get_final_model_ckpt_path(exp_dir)
    else:
        model_ckpt_path = get_best_model_ckpt_path(exp_dir)
        
    if model_ckpt_path is None and not cfg.task.trainer.model_name == "knn_probe":
        raise ValueError(f"No model checkpoint found in {exp_dir}")
    
    test_evaluator.evaluate(decoder, "test_model", model_ckpt_path)

    if cfg.use_wandb and rank == 0:
        wandb.finish()

    if use_distributed and torch.distributed.is_initialized():
        torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()

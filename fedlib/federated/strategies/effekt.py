"""
Implementation of the Effekt strategy.
The Effekt strategy is a federated learning strategy that performs
knowledge distillation to aggregate model updates from multiple clients.

Classes:
    Effekt: The Effekt strategy.

Functions:
    get_distill_fn: Function to get the distillation function.

Constants:
    None

Exceptions:
    None

Author: Matteo Caligiuri
        Francesco Barbato
"""

from copy import deepcopy as cp
from logging import INFO, WARNING
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import torch
from flwr.common import (
    FitIns,
    FitRes,
    MetricsAggregationFn,
    Parameters,
    Scalar,
    ndarrays_to_parameters,
    parameters_to_ndarrays,
)
from flwr.common.logger import log
from flwr.common.typing import NDArrays
from flwr.server.client_manager import ClientManager
from flwr.server.client_proxy import ClientProxy
from flwr.server.strategy import FedAvg
from flwr.server.strategy.aggregate import aggregate, aggregate_inplace
from hydra.utils import instantiate
from omegaconf import DictConfig

from fedlib.common.auxiliary_fn import parse_ckpt_uri
from fedlib.common.data_types import TorchModule, TorchOptim, TorchOptimObj
from fedlib.common.training_utils import clean_grad, set_eval_mode, set_optimizer
from fedlib.datasets.data_handler import load_dts
from fedlib.decorators import no_embeddings
from fedlib.federated.clients.utils import get_weights, set_weights

# Define what to export
__all__ = ["Effekt", "get_distill_fn"]


@no_embeddings
class Effekt(FedAvg):
    """
    The Effekt strategy.

    Args:
        model(TorchModule): The model to train.
        s_model(TorchModule): The source model.
        head(TorchModule): The head of the model.
        optimizer(TorchOptimObj): The optimizer to use for the training.
        generator(torch.Generator): The generator to use for the alignment.
        cross_distill_freq (int): The frequency of cross-model distillation (number of rounds).
        fat_round_length (int): The number of effective fat rounds in the cross_distill_freq period
        warmup_rounds (int): The number of initial rounds without distillation.
            After the warm-up period, distillation will be performed following the
            cross_distill_freq and fat_round_length settings.
            Defaults to 0.
        lora_config: Configuration values for the LoRA
            - enabled (bool): Whether to enable LoRA. Defaults to False.
            - alpha (float): The scaling factor for the LoRA. Defaults to 1.0.
            - rank (int): The rank for the LoRA. Defaults to 8.
            - projections (str): The projections to apply LoRA to. Defaults to "qk".
        store_s_model_weights (bool): Whether to store the server model weights.
            If LoRA is enabled it will save only the LoRA weights.
            Defaults to True
        distill_round_fn (Optional[Callable]): The function to use for the distillation round.
        fraction_fit : float, optional
            Fraction of clients used during training. In case `min_fit_clients`
            is larger than `fraction_fit * available_clients`, `min_fit_clients`
            will still be sampled. Defaults to 1.0.
        fraction_evaluate : float, optional
            Fraction of clients used during validation. In case `min_evaluate_clients`
            is larger than `fraction_evaluate * available_clients`,
            `min_evaluate_clients` will still be sampled. Defaults to 1.0.
        min_fit_clients : int, optional
            Minimum number of clients used during training. Defaults to 2.
        min_evaluate_clients : int, optional
            Minimum number of clients used during validation. Defaults to 2.
        min_available_clients : int, optional
            Minimum number of total clients in the system. Defaults to 2.
        evaluate_fn : Optional[
            Callable[[int, NDArrays, Dict[str, Scalar]],Optional[Tuple[float, Dict[str, Scalar]]]]
            ]
            Optional function used for validation. Defaults to None.
        on_fit_config_fn : Callable[[int], Dict[str, Scalar]], optional
            Function used to configure training. Defaults to None.
        on_evaluate_config_fn : Callable[[int], Dict[str, Scalar]], optional
            Function used to configure validation. Defaults to None.
        accept_failures : bool, optional
            Whether or not accept rounds containing failures. Defaults to True.
        initial_parameters : Parameters, optional
            Initial global model parameters.
        fit_metrics_aggregation_fn : Optional[MetricsAggregationFn]
            Metrics aggregation function, optional.
        evaluate_metrics_aggregation_fn : Optional[MetricsAggregationFn]
            Metrics aggregation function, optional.
        inplace : bool (default: True)
            Enable (True) or disable (False) in-place aggregation of model updates.
    """

    def __init__(
        self,
        *,
        model: TorchModule,
        s_model: TorchModule,
        head: TorchModule,
        optimizer: TorchOptimObj,
        generator: Optional[torch.Generator] = None,
        cross_distill_freq: int = 10,
        fat_round_length: int = 5,
        warmup_rounds: int = 0,
        lora_config: Optional[Dict[str, Any]] = None,
        store_s_model_weights: bool = True,
        distill_round_fn: Optional[Callable] = None,
        fraction_fit: float = 1.0,
        fraction_evaluate: float = 1.0,
        min_fit_clients: int = 2,
        min_evaluate_clients: int = 2,
        min_available_clients: int = 2,
        evaluate_fn: Optional[
            Callable[
                [int, NDArrays, dict[str, Scalar]],
                Optional[tuple[float, dict[str, Scalar]]],
            ]
        ] = None,
        on_fit_config_fn: Optional[Callable[[int], dict[str, Scalar]]] = None,
        on_evaluate_config_fn: Optional[Callable[[int], dict[str, Scalar]]] = None,
        accept_failures: bool = True,
        initial_parameters: Optional[Parameters] = None,
        fit_metrics_aggregation_fn: Optional[MetricsAggregationFn] = None,
        evaluate_metrics_aggregation_fn: Optional[MetricsAggregationFn] = None,
        inplace: bool = True,
    ) -> None:
        # Call the super class
        super().__init__(
            fraction_fit=fraction_fit,
            fraction_evaluate=fraction_evaluate,
            min_fit_clients=min_fit_clients,
            min_evaluate_clients=min_evaluate_clients,
            min_available_clients=min_available_clients,
            evaluate_fn=evaluate_fn,
            on_fit_config_fn=on_fit_config_fn,
            on_evaluate_config_fn=on_evaluate_config_fn,
            accept_failures=accept_failures,
            initial_parameters=initial_parameters,
            fit_metrics_aggregation_fn=fit_metrics_aggregation_fn,
            evaluate_metrics_aggregation_fn=evaluate_metrics_aggregation_fn,
            inplace=inplace,
        )

        # Define the generator
        self.generator = generator

        # Define the modules
        self.model = model
        self.s_model = s_model
        self.head = head
        self.s_head = None

        # Apply the LoRA if required
        if lora_config is None:
            lora_config = {
                "enabled": False,
                "alpha": 1.0,
                "rank": 16,
                "projections": "qk",
            }
        if lora_config["enabled"]:
            self.s_model.apply_lora(
                alpha=lora_config["alpha"],
                rank=lora_config["rank"],
                projections=lora_config["projections"],
            )

        # Set the variable to store also the server model weights or just the LoRA
        self.store_s_model_weights = store_s_model_weights

        # Define the optimizer
        self.optimizer = optimizer

        # Check that the cross_distill freq and the fat_round length are corretly set
        assert cross_distill_freq > 0, "Invalid cross_distill_freq, must be positive"
        assert fat_round_length > 0, "Invalid fat_round_length, must be positive"
        assert (
            fat_round_length <= cross_distill_freq
        ), "Invalid fat_round_length, must be less than or equal to cross_distill_freq"

        # Define the cross_distill freq const
        self.cross_distill_freq = cross_distill_freq

        # Define the fat_round length
        self.fat_round_length = fat_round_length

        # Define the pretrain data
        self.pretrain_data = None

        # Define the distill function
        self.distill_round_fn = distill_round_fn

        # Initialize the scheduler scale
        self.lr_scheduler_scale = 1.0

        # Define the number of warmup rounds (optional)
        self.warmup_rounds = warmup_rounds

    def configure_fit(
        self, server_round: int, parameters: Parameters, client_manager: ClientManager
    ) -> list[tuple[ClientProxy, FitIns]]:
        """
        Configure the next round of training.

        Args:
            server_round (int): The current round number.
            parameters (Parameters): The current global model parameters.
            client_manager (ClientManager): The client manager.

        Returns:
            list[tuple[ClientProxy, FitIns]]: A list of tuples containing the client
                and the fit instruction.
        """

        config = {}
        if self.on_fit_config_fn is not None:
            # Custom fit config function provided
            config = self.on_fit_config_fn(server_round)
        fit_ins = FitIns(parameters, config)

        # Sample clients
        sample_size, min_num_clients = self.num_fit_clients(
            client_manager.num_available()
        )

        clients = client_manager.sample(
            num_clients=sample_size, min_num_clients=min_num_clients
        )

        # Update the lr scheduler scale
        if "scheduler_scale" in config and config["use_lr_scheduler"]:
            self.lr_scheduler_scale = config["scheduler_scale"]

        # Return client/config pairs
        return [(client, fit_ins) for client in clients]

    def aggregate_fit(
        self,
        server_round: int,
        results: list[tuple[ClientProxy, FitRes]],
        failures: list[Union[tuple[ClientProxy, FitRes], BaseException]],
    ) -> tuple[Optional[Parameters], dict[str, Scalar]]:
        """
        Aggregate fit results using distillation.

        Args:
            server_round (int): The current round number.
            results (list[tuple[ClientProxy, FitRes]]): The fit results from the clients.
            failures (list[Union[tuple[ClientProxy, FitRes], BaseException]]):
                The failures that occurred during training.

        Returns:
            tuple[Optional[Parameters], dict[str, Scalar]]: The aggregated parameters and metrics.
        """
        if not results:
            return None, {}
        # Do not aggregate if there are failures and failures are not accepted
        if not self.accept_failures and failures:
            return None, {}

        if server_round <= self.warmup_rounds:
            log(
                INFO,
                "Warm-up round %d/%d: Aggregating using FedAvg",
                server_round,
                self.warmup_rounds,
            )
            aggregated_ndarrays, aggregation_metrics = self.thin_round(results)
        elif server_round % self.cross_distill_freq in [
            (self.cross_distill_freq - i) % self.cross_distill_freq
            for i in range(self.fat_round_length)
        ]:
            # Perform cross-model distillation
            log(INFO, "Performing cross-model distillation")
            aggregated_ndarrays, aggregation_metrics = self.distill_round_fn(
                self, results
            )
        else:
            log(INFO, "Aggregate using FedAvg")
            aggregated_ndarrays, aggregation_metrics = self.thin_round(results)

        parameters_aggregated = ndarrays_to_parameters(aggregated_ndarrays)

        # Aggregate custom metrics if aggregation fn was provided
        metrics_aggregated = {}
        if self.fit_metrics_aggregation_fn:
            fit_metrics = [(res.num_examples, res.metrics) for _, res in results]
            metrics_aggregated = self.fit_metrics_aggregation_fn(fit_metrics)
        elif server_round == 1:  # Only log this warning once
            log(WARNING, "No fit_metrics_aggregation_fn provided")

        # Append the two metrics dict
        metrics_aggregated.update(aggregation_metrics)

        return parameters_aggregated, metrics_aggregated

    def thin_round(
        self, results: list[tuple[ClientProxy, FitRes]]
    ) -> Tuple[NDArrays, Dict[str, float]]:
        """
        Perform a thin round: standard FedAvg.

        Args:
            results (list[tuple[ClientProxy, FitRes]]): The results from the clients.

        Returns:
            Tuple[NDArrays, Dict[str, float]]: The aggregated parameters and metrics.
        """

        if self.inplace:
            # Does in-place weighted average of results
            aggregated_ndarrays = aggregate_inplace(results)
        else:
            # Convert results
            weights_results = [
                (parameters_to_ndarrays(fit_res.parameters), fit_res.num_examples)
                for _, fit_res in results
            ]
            aggregated_ndarrays = aggregate(weights_results)

        return aggregated_ndarrays, {}


def get_distill_fn(
    supervised_loss: Union[DictConfig, TorchModule],
    kd_loss: Union[DictConfig, TorchModule],
    unsupervised_loss: Union[DictConfig, TorchModule],
    pretrain_dts_info: DictConfig,
    batch_size: int,
    data_folder: str,
    ckpt_path: str,
    perform_c2s_distill: bool = True,
    perform_ja_distill: bool = True,
    c2s_server_lr: Optional[float] = 0.00001,
    ja_server_lr: Optional[float] = 0.00001,
    ja_client_lr: Optional[float] = 0.00001,
    ja_sup_loss_weight: float = 1.0,
    ja_kd_loss_weight: float = 1.0,
    ja_unsup_loss_weight: float = 1e-2,
    transforms: Optional[DictConfig] = None,
    dataloader_workers: Optional[int] = 0,
    log_every: Optional[int] = None,
    max_iters: Optional[int] = None,
    use_amp: bool = True,
) -> Callable[[Parameters], Parameters]:
    """
    Instantiate the align function.

    Args:
        supervised_loss: Union[DictConfig, TorchModule]: The supervised loss function.
        kd_loss: Union[DictConfig, TorchModule]: The knowledge distillation loss function.
        unsupervised_loss: Union[DictConfig, TorchModule]: The unsupervised loss function.
        pretrain_dts_info (DictConfig): The information about the alignment dataset.
        batch_size (int): The batch size to use for the alignment.
        data_folder (str): The folder where the data is stored.
        seed (Optional[int], optional): The seed to use for the alignment. Defaults to 42.
        generator (Optional[torch.Generator], optional): The generator to use for the alignment.
        ckpt_path (str): The path to the checkpoint to load the head weights from.
        perform_c2s_distill (bool): Whether to perform the Clients-to-Server (C2S) distillation.
            Defaults to True.
        perform_ja_distill (bool): Whether to perform the Joint Alignment (JA) distillation.
            Defaults to True.
        c2s_server_lr: Optional[float], optional): The learning rate to use for the C2S distillation pass of the server model.
            Defaults to 0.00001.
        ja_server_lr: Optional[float], optional): The learning rate to use for the JA distillation pass of the server model.
            Defaults to 0.00001.
        ja_client_lr: Optional[float], optional): The learning rate to use for the JA distillation pass of the client model.
            Defaults to 0.00001.
        ja_sup_loss_weight: float: The weight for the supervised loss in the JA distillation.
            Defaults to 1.0.
        ja_kd_loss_weight: float: The weight for the knowledge distillation loss in the JA distillation.
            Defaults to 1.0.
        ja_unsup_loss_weight: float: The weight for the unsupervised loss in the JA distillation.
            Defaults to 1e-2.
        transforms (Optional[DictConfig], optional): The transforms to use for the alignment.
            Defaults to None.
        dataloader_workers (Optional[int], optional): The number of workers to use
            for the dataloader.
            Defaults to 0.
        log_every (Optional[int], optional): The frequency to log the loss. Defaults to None.
        max_iters (Optional[int], optional): The maximum number of iterations. Defaults to None.
        use_amp (bool): Whether to use mixed precision training.
            Defaults to True.

    Returns:
        Callable[[Parameters], Parameters]: The align function.
    """

    # Instantiate the criterions
    criterions = {
        "supervised": (
            instantiate(supervised_loss)
            if isinstance(supervised_loss, DictConfig)
            else supervised_loss
        ),
        "kd": instantiate(kd_loss) if isinstance(kd_loss, DictConfig) else kd_loss,
        "unsupervised": (
            instantiate(unsupervised_loss)
            if isinstance(unsupervised_loss, DictConfig)
            else unsupervised_loss
        ),
    }

    # Instantiate the transforms
    if transforms is not None and isinstance(transforms, DictConfig):
        transforms = instantiate(transforms)
    if not isinstance(transforms, Dict):
        transforms = {"train": transforms, "val": transforms}

    # Parse the checkpoint uri and download it if necessary
    checkpoint_path = parse_ckpt_uri(ckpt_path.uri, Path(f"{data_folder}/tmp"))
    # Load pretrain heads from checkpoints
    checkpoint_data = torch.load(
        checkpoint_path, weights_only=False, map_location="cpu"
    )[
        "heads"
    ]  # Load only the heads ckp

    def distill_round_fn(
        ctx,
        results: List[Tuple[ClientProxy, FitRes]],
    ) -> Tuple[NDArrays, Dict[str, float]]:
        """
        Perform a distillation round: cross-model distillation.

        Args:
        ctx: self of calling obj.
        model (TorchModule): The model to align.
            results (list[tuple[ClientProxy, FitRes]]): The results from the clients.

        Returns:
            Dict[str, float]: The aggregated parameters and metrics.
        """

        # Defien the generator if not provided
        if ctx.generator is None:
            ctx.generator = torch.Generator().manual_seed(42)

        # Schedule the learning rate
        s_c2s_lr = ctx.lr_scheduler_scale * c2s_server_lr
        s_ja_lr = ctx.lr_scheduler_scale * ja_server_lr
        c_ja_lr = ctx.lr_scheduler_scale * ja_client_lr

        # Define the device
        m_device = next(ctx.s_model.parameters()).device

        # Initialize the local metrics dict
        local_metrics = {}

        # Load the alignment data
        if ctx.pretrain_data is None:
            ctx.pretrain_data = load_dts(
                dts_info=pretrain_dts_info,
                batch_size=batch_size,
                cache_dir=data_folder,
                teacher_name=ctx.s_model.__class__.__name__.lower(),
                transforms=transforms,
                generator=ctx.generator,
                num_workers=dataloader_workers,
                load_embeddings=False,
            )[0]["train"]

        # Initialize the max_iters var
        if max_iters is None:
            m_iters = len(ctx.pretrain_data)
        else:
            m_iters = min(max_iters, len(ctx.pretrain_data))

        # Parse the params to NDArray
        weights_results = [
            (parameters_to_ndarrays(fit_res.parameters), fit_res.num_examples)
            for _, fit_res in results
        ]

        ## CLIENTS-TO-SERVER (C2S) DISTILLATION
        # Distill the client to the server
        if perform_c2s_distill:
            # Instantiate the optimizer
            s_optim, _ = set_optimizer(
                model=ctx.s_model,
                head=None,
                optimizer=ctx.optimizer,
                lr=s_c2s_lr,
                module2train="main",
            )

            local_metrics.update(
                c2s_distill(
                    model=ctx.model,
                    s_model=ctx.s_model,
                    head=ctx.head,
                    weights=weights_results,
                    optim=s_optim,
                    criterion=criterions["unsupervised"],
                    dataloader=ctx.pretrain_data,
                    m_iters=m_iters,
                    device=m_device,
                    log_every=log_every,
                    use_amp=use_amp,
                )
            )

            # Add the C2S server lr to the metrics
            local_metrics["c2s_kd_server_lr"] = s_optim.param_groups[0]["lr"]
        else:
            # Logging
            log(INFO, "Skipping C2S distillation step")

        ## JOINT ALIGNMENT (JA) DISTILLATION
        # Distill the server to the client
        if perform_ja_distill:
            # Define the server head
            ctx.s_head = ctx.head.__class__(
                num_layers=ctx.head.num_layers,
                dropouts=ctx.head.dropouts,
                features=ctx.s_model.get_feats_shape(),
                num_classes=ctx.pretrain_data.dataset.num_classes,
            ).to(m_device)

            # Load pretraining head checkpoint
            if (
                "fcn.0.bias"
                in checkpoint_data[ctx.pretrain_data.dataset.__class__.__name__]
            ):
                ctx.s_head.fcn[0].bias = torch.nn.Parameter(
                    checkpoint_data[ctx.pretrain_data.dataset.__class__.__name__][
                        "fcn.0.bias"
                    ]
                )
            ctx.s_head.load_state_dict(
                checkpoint_data[ctx.pretrain_data.dataset.__class__.__name__]
            )

            # Instantiate the optimizers
            optim, _ = set_optimizer(
                model=ctx.model,
                head=ctx.head,
                optimizer=ctx.optimizer,
                lr=c_ja_lr,
                module2train="main",
            )
            s_optim, _ = set_optimizer(
                model=ctx.s_model,
                head=ctx.s_head,
                optimizer=ctx.optimizer,
                lr=s_ja_lr,
                module2train="main",
            )

            local_metrics.update(
                ja_distill(
                    model=ctx.model,
                    s_model=ctx.s_model,
                    head=ctx.head,
                    s_head=ctx.s_head,
                    weights=weights_results,
                    optim=optim,
                    s_optim=s_optim,
                    criterions=criterions,
                    dataloader=ctx.pretrain_data,
                    m_iters=m_iters,
                    device=m_device,
                    sup_loss_weight=ja_sup_loss_weight,
                    kd_loss_weight=ja_kd_loss_weight,
                    unsup_loss_weight=ja_unsup_loss_weight,
                    log_every=log_every,
                    use_amp=use_amp,
                )
            )

            # Add the JA client and server lr to the metrics
            local_metrics["ja_kd_client_lr"] = optim.param_groups[0]["lr"]
            local_metrics["ja_kd_server_lr"] = s_optim.param_groups[0]["lr"]
        else:
            # Logging
            log(INFO, "Skipping JA distillation step")

            # Aggregate the client models
            aggregated_params = aggregate(weights_results)
            set_weights({"model": ctx.model, "head": ctx.head}, aggregated_params)

        # Get the parameters
        parameters = get_weights({"model": ctx.model, "head": ctx.head})

        # Set the model in evaluation mode
        set_eval_mode(
            model=ctx.model, head=ctx.head, s_model=ctx.s_model, s_head=ctx.s_head
        )

        return parameters, local_metrics

    return distill_round_fn


def multi_heads_load(
    head_model: TorchModule, weights: List[NDArrays]
) -> List[TorchModule]:
    """
    Function that given in input the head model and the results from the client
    after the federated round returns a list of head models, one for each client

    Args:
        head_model (TorchModule): The head model to copy.
        weights (List[NDArrays]): The weights to load into the head models.

    Returns:
        List[TorchModule]: A list of head models, one for each client.
    """

    # Clone the head model n_client times
    heads = [cp(head_model) for _ in weights]

    # Load on each head the corresponding weights
    for head, weight in zip(heads, weights):
        set_weights({"head": head}, weight[0])

    return heads


def c2s_distill(
    model: TorchModule,
    s_model: TorchModule,
    head: TorchModule,
    weights: NDArrays,
    optim: TorchOptim,
    criterion: TorchModule,
    dataloader: torch.utils.data.DataLoader,
    m_iters: int,
    device: torch.device,
    log_every: Optional[int] = 10,
    use_amp: bool = True,
) -> Dict[str, float]:
    """
    Function to perform Clients-to-Server (C2S) distillation.
    Distill the client models from the previous fed step to the server model.

    Args:
        model (TorchModule): The client model.
        s_model (TorchModule): The server model.
        head (TorchModule): The head model.
        weights (NDArrays): The weights to load into the head model.
        optim (TorchOptim): The optimizer.
        criterion (TorchModule): The loss function.
        dataloader (torch.utils.data.DataLoader): The data loader.
        m_iters (int): The number of iterations.
        device (torch.device): The device to use.
        log_every (Optional[int]): The logging frequency.
        use_amp (bool): Whether to use mixed precision.
            Defaults to True.

    Returns:
        Dict[str, float]: The final metrics.
    """

    # Initial log
    log(INFO, "Beginning C2S distillation step...")

    # Load the model weights
    set_weights({"model": model}, weights[0][0])
    model.to(device)

    # Load all the heads
    heads = multi_heads_load(head, weights)
    for h in heads:
        h.to(device)

    # Set the correct module in training mode
    model.eval()
    s_model.eval()
    for head in heads:  # noqa
        head.eval()

    # Define the scaler
    scaler = torch.GradScaler(enabled=use_amp)

    # Initialize the losses dict
    loss = torch.zeros(len(dataloader))

    # Perform the training loop
    for index, batch in enumerate(dataloader):
        # Check if the max iterations is reached
        if index >= m_iters:
            break

        # Zero the gradients
        optim.zero_grad()

        # Get the data
        images = batch["image"].to(device)

        # Set the mixed precision context
        with torch.autocast("cuda", enabled=use_amp):
            # Compute model features with no grad
            with torch.no_grad():
                feats = model(images)

            # Compute server features
            s_feats = s_model.forward(images, normalize=True)

            iter_loss = 0
            for head in heads:
                # Perform the forward pass on the model with no grad
                with torch.no_grad():
                    out_unsupp = head(feats)

                # Perform the forward pass on server
                s_out_unsupp = head(s_feats)

                # Compute the losses
                s_unsupp_loss = criterion(s_out_unsupp, out_unsupp) / len(heads)

                # Perform the backward pass
                scaler.scale(s_unsupp_loss).backward(retain_graph=True)

                # Accumulate the loss
                iter_loss += s_unsupp_loss.item()

        # Log the loss
        loss[index] = iter_loss

        # Log the loss
        if log_every is not None and index % log_every == 0:
            log(
                INFO,
                "[Batch %03d/%03d] Batch loss: %.4e",
                index + 1,
                m_iters,
                loss[index],
            )

        # Clean the gradients
        scaler.unscale_(optim)

        for pg in optim.param_groups:
            for param in pg["params"]:
                if param.requires_grad and param.grad is not None:
                    param.grad = clean_grad(param.grad)

        # Perform the optimization step
        scaler.step(optim)

        # Update the scaler
        scaler.update()

    # Define the local metrics dict
    local_metrics = {"c2s_distillation_loss": loss.mean().item()}

    # Clean CUDA cache
    torch.cuda.empty_cache()

    return local_metrics


def ja_distill(
    model: TorchModule,
    s_model: TorchModule,
    head: TorchModule,
    s_head: TorchModule,
    weights: NDArrays,
    optim: TorchOptim,
    s_optim: TorchOptim,
    criterions: Dict[str, TorchModule],
    dataloader: torch.utils.data.DataLoader,
    m_iters: int,
    device: torch.device,
    sup_loss_weight: float = 1.0,
    kd_loss_weight: float = 1.0,
    unsup_loss_weight: float = 1e-2,
    log_every: Optional[int] = 10,
    use_amp: bool = True,
) -> Dict[str, float]:
    """
    Function to perform Joint Alignment (JA) distillation.
    Distill the updated server model to the client.

    Args:
        model (TorchModule): The client model.
        s_model (TorchModule): The server model.
        head (TorchModule): The head model.
        s_head (TorchModule): The server head model.
        weights (NDArrays): The weights to load into the head model.
        optim (TorchOptim): The optimizer.
        s_optim (TorchOptim): The server optimizer.
        criterions (Dict[str, TorchModule]): The loss functions.
        dataloader (torch.utils.data.DataLoader): The data loader.
        m_iters (int): The number of iterations.
        device (torch.device): The device to use.
        sup_loss_weight (float): The weight for the supervised loss.
            Defaults to 1.0.
        kd_loss_weight (float): The weight for the knowledge distillation loss.
            Defaults to 1.0.
        unsup_loss_weight (float): The weight for the unsupervised loss.
            Defaults to 1e-3.
        log_every (Optional[int]): The logging frequency.
        use_amp (bool): Whether to use mixed precision.
            Defaults to True.

    Returns:
        Dict[str, float]: The final metrics.
    """

    # Initial log
    log(INFO, "Beginning JA distillation step...")

    # Aggregate the client models
    aggregated_params = aggregate(weights)
    set_weights({"model": model, "head": head}, aggregated_params)

    # Move the models to the device
    model.to(device)
    head.to(device)
    s_model.to(device)
    s_head.to(device)

    # Set the correct module in training mode
    model.train()
    head.train()
    s_model.eval()
    s_head.eval()

    # Define the scaler
    scaler = torch.GradScaler(enabled=use_amp)

    # Initialize the losses dict
    losses = {
        client_type: {
            loss_type: torch.zeros(len(dataloader)) for loss_type in criterions
        }
        for client_type in ["client", "server"]
    }
    del losses["client"]["kd"]

    # Perform the training loop
    for index, batch in enumerate(dataloader):
        # Check if the max iterations is reached
        if index >= m_iters:
            break

        # Zero the gradients
        optim.zero_grad()
        s_optim.zero_grad()

        # Get the data
        images = batch["image"].to(device)
        labels = batch["label"].to(device)

        # Set the mixed precision context
        with torch.autocast("cuda", enabled=use_amp):
            # Compute server features
            s_feats = s_model.forward(images, normalize=True)

            # Compute client features
            feats = model(images)

            # Perform the forward pass
            out_unsup = head(feats)
            out_sup = s_head(feats)
            s_out_unsup = head(s_feats)
            s_out_sup = s_head(s_feats)

            # Compute the losses
            supp_loss = criterions["supervised"](out_sup, labels) * sup_loss_weight
            unsup_loss = (
                criterions["unsupervised"](out_unsup, s_out_unsup.detach())
                * unsup_loss_weight
            )

            s_sup_loss = criterions["supervised"](s_out_sup, labels) * sup_loss_weight
            s_unsup_loss = (
                criterions["unsupervised"](s_out_unsup, out_unsup.detach())
                * unsup_loss_weight
            )
            s_kd_loss = criterions["kd"](feats, s_feats.detach()) * kd_loss_weight

        # Log the losses
        losses["client"]["supervised"][index] = supp_loss.item()
        losses["client"]["unsupervised"][index] = unsup_loss.item()

        losses["server"]["supervised"][index] = s_sup_loss.item()
        losses["server"]["unsupervised"][index] = s_unsup_loss.item()
        losses["server"]["kd"][index] = s_kd_loss.item()

        # Log the loss
        if log_every is not None and index % log_every == 0:
            log(
                INFO,
                "[Batch %03d/%03d] "
                + "Batch losses [client: supp - %.4e | unsupp - %.4e], "
                + "[server: supp - %.4e | unsupp - %.4e | kd - %.4e]",
                index + 1,
                m_iters,
                supp_loss.item(),
                unsup_loss.item(),
                s_sup_loss.item(),
                s_unsup_loss.item(),
                s_kd_loss.item(),
            )

        # Perform the backward pass
        scaler.scale(supp_loss).backward(retain_graph=True)
        scaler.scale(unsup_loss).backward(retain_graph=True)
        scaler.scale(s_sup_loss).backward(retain_graph=True)
        scaler.scale(s_unsup_loss).backward(retain_graph=True)
        scaler.scale(s_kd_loss).backward()

        # Clean the gradients
        scaler.unscale_(optim)
        scaler.unscale_(s_optim)

        for pg in optim.param_groups:
            for param in pg["params"]:
                if param.requires_grad and param.grad is not None:
                    param.grad = clean_grad(param.grad)
        for pg in s_optim.param_groups:
            for param in pg["params"]:
                if param.requires_grad and param.grad is not None:
                    param.grad = clean_grad(param.grad)

        # Perform the optimization step
        scaler.step(optim)
        scaler.step(s_optim)

        # Update the scaler
        scaler.update()

    # Define the metrics dict averaging the losses value
    local_metrics = {}
    for device in losses:  # noqa
        for loss_type in losses[device]:
            local_metrics[f"{device}_{loss_type}_loss"] = torch.mean(
                losses[device][loss_type][:m_iters]
            ).item()

    # Clean CUDA cache
    torch.cuda.empty_cache()

    return local_metrics

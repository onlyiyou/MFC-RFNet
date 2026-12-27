import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.distributions import LogisticNormal


def extract_hw(model_kwargs):
    """Compute the resolution from the spatial dimensions only."""
    # Force fp16 input to fp32 to avoid nan output
    for key in ["height", "width"]:
        if key in model_kwargs:
            if isinstance(model_kwargs[key], torch.Tensor) and model_kwargs[key].dtype == torch.float16:
                model_kwargs[key] = model_kwargs[key].float()

    if "height" in model_kwargs and "width" in model_kwargs:
        resolution = model_kwargs["height"] * model_kwargs["width"]
    else:
        resolution = torch.ones(1)
    
    return resolution


def timestep_transform_2d(
    t,
    model_kwargs=None,
    base_resolution=512 * 512,
    scale=1.0,
    num_timesteps=1,
    ret_ratio=False,
):
    """Transform timesteps for two-dimensional inputs."""
    t = t / num_timesteps

    if model_kwargs is not None:
        resolution = extract_hw(model_kwargs)
        ratio = (resolution / base_resolution).sqrt() * scale
    else:
        ratio = torch.tensor(scale)
    
    t = ratio * t / (1 + (ratio - 1) * t)
    t = t * num_timesteps
    
    if ret_ratio:
        return t, ratio
    return t


class TimeSampler2D:
    """Sample timesteps for two-dimensional inputs."""
    def __init__(
        self,
        sample_method="uniform",
        use_discrete_timesteps=False,
        use_timestep_transform=False,
        transform_scale=1.0,
        loc=0.0,
        scale=1.0,
    ):
        assert sample_method in ["uniform", "logit-normal"]
        assert (
            sample_method == "uniform" or not use_discrete_timesteps
        ), "Only uniform sampling is supported for discrete timesteps"

        self.sample_method = sample_method
        self.use_discrete_timesteps = use_discrete_timesteps
        self.use_timestep_transform = use_timestep_transform
        self.transform_scale = transform_scale
        
        if sample_method == "logit-normal":
            self.distribution = LogisticNormal(torch.tensor([loc]), torch.tensor([scale]))
            self.sample_t = lambda x: self.distribution.sample((x.shape[0],))[:, 0].to(x.device)

    def sample(self, x_start, num_timesteps, model_kwargs=None):
        """Draw one timestep per sample."""
        if self.use_discrete_timesteps:
            t = torch.randint(1, num_timesteps, (x_start.shape[0],), device=x_start.device)
        elif self.sample_method == "uniform":
            t = torch.rand((x_start.shape[0],), device=x_start.device) * num_timesteps
        elif self.sample_method == "logit-normal":
            t = self.sample_t(x_start) * num_timesteps

        if not self.use_timestep_transform:
            return t

        t = timestep_transform_2d(
            t,
            model_kwargs,
            scale=self.transform_scale,
            num_timesteps=num_timesteps,
        )

        return t

    def visualize(self, height=512, width=512, num_timesteps=16):
        """Plot the original and transformed timestep distributions."""
        bs = 1000
        x_start = torch.randn(bs)
        
        self.use_timestep_transform = False
        original_t_values = self.sample(x_start, num_timesteps)
        
        self.use_timestep_transform = True
        model_kwargs = {
            "height": torch.full((bs,), height),
            "width": torch.full((bs,), width),
        }
        
        transformed_t_values, ratio = timestep_transform_2d(
            original_t_values,
            model_kwargs,
            scale=self.transform_scale,
            num_timesteps=num_timesteps,
            ret_ratio=True,
        )

        fig, axes = plt.subplots(2, 1, figsize=(12, 10))
        
        axes[0].scatter(
            original_t_values.numpy(),
            transformed_t_values.numpy(),
            alpha=0.6,
            s=10,
        )
        axes[0].plot([0, num_timesteps], [0, num_timesteps], 'r--', alpha=0.5, label='y=x')
        axes[0].set_xlabel("Original t")
        axes[0].set_ylabel("Transformed t")
        axes[0].set_title(f"Time Transform (ratio={ratio[0].item():.3f})")
        axes[0].legend()
        axes[0].grid(True)

        bins = np.linspace(0, num_timesteps, 50)
        axes[1].hist(original_t_values.numpy(), bins=bins, alpha=0.6, label="Original", density=True)
        axes[1].hist(transformed_t_values.numpy(), bins=bins, alpha=0.6, label="Transformed", density=True)
        axes[1].set_xlabel("Time step")
        axes[1].set_ylabel("Density")
        axes[1].set_title("Time Distribution")
        axes[1].legend()
        axes[1].grid(True)

        plt.tight_layout()
        plt.savefig("./timestep_sampling_2d.png", dpi=150)
        print("Saved visualization to timestep_sampling_2d.png")
        
        return original_t_values, transformed_t_values


class SimpleTimeSampler:
    """Sample timesteps for sequences without resolution scaling."""
    def __init__(self, sample_method="uniform"):
        self.sample_method = sample_method
    
    def sample(self, batch_size, num_timesteps, device):
        """Sample timesteps directly."""
        if self.sample_method == "uniform":
            return torch.randint(0, num_timesteps, (batch_size,), device=device)
        elif self.sample_method == "continuous":
            return torch.rand(batch_size, device=device) * num_timesteps
        else:
            raise ValueError(f"Unknown sample_method: {self.sample_method}")


# if __name__ == "__main__":
#     time_sampler = TimeSampler2D(
#         use_timestep_transform=True,
#         sample_method="uniform",
#         use_discrete_timesteps=True,
#         transform_scale=1.0,
#     )
#     x_ = torch.rand(size=(4,4,32,32))
#     t = time_sampler.sample(x_start=x_,num_timesteps=16)
#     print(t)
#     original, transformed = time_sampler.visualize(num_timesteps=16)
#     print(f"Original range: [{original.min():.2f}, {original.max():.2f}]")
#     print(f"Transformed range: [{transformed.min():.2f}, {transformed.max():.2f}]")
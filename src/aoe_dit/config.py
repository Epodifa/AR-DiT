"""Pinned external artifacts and conservative single-GPU experiment profiles."""

from dataclasses import asdict, dataclass, replace

DIT_REPO = "acceptee/DiT4SR"
DIT_REVISION = "d8603cec2fee0e8d5a502840b09439f7b168c31c"
BASE_REPO = "stabilityai/stable-diffusion-3.5-medium"
BASE_REVISION = "b940f670f0eda2d07fbb75229e779da1ad11eb80"
SOURCE_REVISION = "fbd464067b5ab01a3fd5cde9e1439ef052d054e9"
BACKBONE_ID = f"{DIT_REPO}@{DIT_REVISION}/dit4sr_q/transformer"


@dataclass(frozen=True)
class Profile:
    name: str
    budget_gb: float
    reserve_gb: float
    rank: int
    microbatch: int
    accumulation: int
    hr_size: int = 512
    scale: int = 4
    steps: int = 40
    dtype: str = "bfloat16"
    checkpointing: bool = True

    def validate(self):
        if self.budget_gb <= self.reserve_gb or self.reserve_gb <= 0:
            raise ValueError("VRAM budget must exceed positive non-allocator reserve")
        if min(self.rank, self.microbatch, self.accumulation, self.steps, self.scale) < 1:
            raise ValueError("Rank, batch sizes, steps and scale must be positive")
        if self.hr_size < 32 or self.hr_size % 16 or self.hr_size % self.scale:
            raise ValueError("Square HR size must be >=32 and divisible by 16 and scale")
        # The pinned transformer's positional embedding is 384 patches across.
        if self.hr_size > 6144:
            raise ValueError("HR tile exceeds the backbone positional embedding capacity")
        return self

    def to_dict(self):
        return asdict(self)


PROFILES = {
    "32gb": Profile("32gb", 32, 2, rank=8, microbatch=1, accumulation=8),
    "80gb": Profile("80gb", 80, 4, rank=32, microbatch=2, accumulation=4),
}


def get_profile(name, **overrides):
    return replace(PROFILES[name], **{k: v for k, v in overrides.items() if v is not None}).validate()

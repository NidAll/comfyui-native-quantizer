"""Conversion requests independent of argparse."""
from __future__ import annotations

from dataclasses import dataclass, field, fields

from native_quantizer.errors import UsageError


@dataclass
class ConversionOptions:
    """The converter copies this request before normalizing execution options."""
    model: str | None = None
    output: str | None = None
    format: str = 'w4a8'
    components: str = 'auto'
    quantize_text_embeddings: bool = False
    codebook_mode: str = 'auto'
    optimizer: str = 'none'
    mse_objective: str = 'auto'
    mse_steps: int = 17
    mse_iterations: int = 3
    enable_w6a8: bool = False
    enable_int8_convrot: bool = False
    w6a8_group_size: int = 16
    profile: str = 'auto'
    kernel_costs: str | None = None
    mixed_objective: str = 'kitchen'
    quality_reference: str = 'none'
    target_runtime: str = 'auto'
    runtime_certificate: str | None = None
    require_runtime_certificate: bool = False
    strip_gpu_identity: bool = False
    quality_gate: float | None = None
    global_error_gate: float | None = None
    max_linear_bytes_per_param: float | None = None
    target_compression: float | None = None
    max_bf16_fraction: float | None = None
    w4a4_linear_dtype: str = 'int8'
    disable_w4a4: bool = False
    disable_w4a8: bool = False
    disable_int8: bool = False
    require_calibration: bool = False
    architecture: str = 'auto'
    device: str = 'auto'
    compute_dtype: str = 'auto'
    output_dtype: str = 'auto'
    group_size: int | None = None
    int8_convrot_groupsize: int | None = None
    min_quantized_byte_fraction: float | None = None
    fail_on_low_compression: bool = False
    calibration_source: str | None = None
    calibration_samples: int | None = None
    calibration_cache: str | None = None
    seed: int = 0
    include: list[str] = field(default_factory=list)
    exclude: list[str] = field(default_factory=list)
    keep_precision: list[str] = field(default_factory=list)
    sensitivity_threshold: float | None = None
    error_threshold: float | None = None
    max_memory: str | int = '2G'
    streaming: bool = True
    resume: bool = False
    allow_budget_change: bool = False
    overwrite: bool = False
    dry_run: bool = False
    inspect: bool = False
    validate: bool = False
    validation_only: bool = False
    metadata_only: bool = False
    report: str | None = None
    log_level: str = 'info'
    json_log: str | None = None
    events_jsonl: str | None = None
    trust_pickle: bool = False
    allow_extra_shard_tensors: bool = False
    nonfinite_policy: str = 'error'
    experimental: bool = False
    yes: bool = False
    architecture_policy: str | None = None
    reference_recipe: str | None = None
    key_map: str | None = None
    hf_repo: str | None = None
    hf_revision: str = 'main'
    hf_subfolder: str = ''
    hf_filename: str | None = None
    hf_cache: str | None = None
    offline: bool = False
    full_precision_matmul: bool = False
    progress: str = 'auto'
    rotation_backend: str = 'matrix'
    _hf_provenance: dict | None = None

    @classmethod
    def from_namespace(cls, namespace) -> ConversionOptions:
        values = vars(namespace)
        return cls(**{item.name: values[item.name] for item in fields(cls)
                      if item.name in values})


def validate_conversion_options(args) -> None:
    from native_quantizer.optimization import OptimizationConfig
    OptimizationConfig.from_options(args)
    from native_quantizer.formats import FORMAT_ALIASES, NATIVE_FORMATS, PLANNED_FORMATS
    from native_quantizer.config import DEFAULT_CHOICES

    choices = {**DEFAULT_CHOICES, 'components': ('auto', 'diffusion', 'text_encoder', 'all'),
               'output_dtype': ('auto', 'fp16', 'bf16'),
               'nonfinite_policy': ('error', 'keep'), 'w4a4_linear_dtype': ('int4', 'int8'),
               'profile': ('auto', 'balanced', 'conservative', 'size-first', 'throughput', 'adaptive')}
    for key, values in choices.items():
        if getattr(args, key) not in values:
            raise UsageError(f'--{key.replace("_", "-")} must be one of {", ".join(values)}')

    args.format = FORMAT_ALIASES.get(args.format, args.format)
    if getattr(args, 'reference_recipe', None) and args.format != 'int8-convrot':
        raise UsageError('--reference-recipe requires --format int8-convrot')
    if args.int8_convrot_groupsize is not None:
        if args.format != 'int8-convrot' or args.int8_convrot_groupsize not in (16, 64, 256):
            raise UsageError('--int8-convrot-groupsize requires int8-convrot and size 16, 64 or 256')
        if args.reference_recipe:
            raise UsageError('--reference-recipe owns ConvRot group sizes')
    if args.format not in PLANNED_FORMATS and args.format not in NATIVE_FORMATS:
        raise UsageError(f'unknown conversion format {args.format!r}')
    if args.resume and args.overwrite:
        raise UsageError("--resume and --overwrite are mutually exclusive")
    if args.allow_budget_change and not args.resume:
        raise UsageError("--allow-budget-change applies to --resume")
    if args.enable_w6a8 and args.format != "mixed":
        raise UsageError("--enable-w6a8 requires --format mixed")
    if args.enable_int8_convrot and args.format != 'mixed':
        raise UsageError('--enable-int8-convrot requires --format mixed')
    if args.target_compression is not None:
        import math
        if not math.isfinite(args.target_compression) or args.target_compression <= 1:
            raise UsageError('--target-compression must be finite and greater than 1')
        if args.format != 'mixed':
            raise UsageError('--target-compression requires --format mixed')
    if args.profile == 'adaptive':
        if args.format != 'mixed' or not args.calibration_source or not args.kernel_costs:
            raise UsageError('--profile adaptive requires mixed, --calibration-source and --kernel-costs')
        if args.output_dtype != 'auto':
            raise UsageError('adaptive planning preserves source precision; use --output-dtype auto')
    if args.quality_reference not in ('none', 'w6a8', 'int8'):
        raise UsageError('--quality-reference must be none, w6a8 or int8')
    if args.quality_reference != 'none':
        if args.profile != 'adaptive':
            raise UsageError('--quality-reference requires --profile adaptive')
        if args.quality_reference == 'w6a8' and not args.enable_w6a8:
            raise UsageError('--quality-reference w6a8 requires --enable-w6a8')
    if args.w6a8_group_size <= 0 or args.w6a8_group_size % 16:
        raise UsageError("--w6a8-group-size must be a positive multiple of 16")
    if args.group_size is not None and args.group_size != 16:
        raise UsageError(
            "--group-size must be 16: only the validated grouped configuration "
            "(group_size=16, convrot_groupsize=256) is supported by the "
            "production runtime")


def low_compression_threshold(args) -> float | None:
    """Minimum quantized byte fraction; --fail-on-low-compression means 10%."""
    threshold = args.min_quantized_byte_fraction
    if threshold is None and args.fail_on_low_compression:
        threshold = 0.10
    return threshold

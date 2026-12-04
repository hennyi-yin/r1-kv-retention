"""Record numerical execution settings; recording is not a CUDA determinism proof."""
import os
import platform
import torch


def execution_settings(device):
    return {'python': platform.python_version(), 'torch': str(torch.__version__),
            'device_type': torch.device(device).type,
            'deterministic_algorithms': torch.are_deterministic_algorithms_enabled(),
            'float32_matmul_precision': torch.get_float32_matmul_precision(),
            'matmul_allow_tf32': torch.backends.cuda.matmul.allow_tf32,
            'cudnn_benchmark': torch.backends.cudnn.benchmark,
            'cudnn_deterministic': torch.backends.cudnn.deterministic,
            'cublas_workspace_config': os.environ.get('CUBLAS_WORKSPACE_CONFIG')}

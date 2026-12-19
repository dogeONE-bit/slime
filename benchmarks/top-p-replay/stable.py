from torch.nn.attention import sdpa_kernel, SDPBackend
import benchmark
with sdpa_kernel(SDPBackend.MATH):
    benchmark.main()

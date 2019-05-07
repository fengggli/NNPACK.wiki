0. Note

* only supports inferences
* I am borrowing its vectorization operations


1. calculate sizes

| Data Type  | Size | Dim1 Limit| Dim2 Limit | Note
| ---------  | ---| --- | --- | --- |
| Image  | C\*HH\*WW x H'\*W'| x | x | Image is fit to L3 blk |
| Kernel | F x C\*HH\*WW | x | x |  kernel is fit to memory block |
| Output | Fx H'\*W'| x | x | x |

If using input image {3, 32, 32}, kernel {16,3, 32, 32}, stride 1, padding 1: (the first convolution in resnet-cifar)
```C++
	enum nnp_status status = nnp_status_success;
	void* memory_block = NULL;
	size_t memory_size = 0;
	const size_t simd_width = nnp_hwinfo.simd_width; // $ 8

	/* Calculate cache blocking parameters */
	const size_t cache_elements_l1 = nnp_hwinfo.blocking.l1 / sizeof(float); // $ 4096
	const size_t cache_elements_l2 = nnp_hwinfo.blocking.l2 / sizeof(float); // $32768
	const size_t cache_elements_l3 = nnp_hwinfo.blocking.l3 / sizeof(float); // $720896

	const size_t output_channels_subblock_max = nnp_hwinfo.sgemm.mr; // $4
	const size_t output_image_subblock_max = nnp_hwinfo.sgemm.nr; // $24

	const size_t reduction_size = input_channels * kernel_size.height * kernel_size.width; // $ 27
	const size_t output_image_size = output_size.height * output_size.width; // $ 1024
	const size_t reduction_block_max = // $146
		round_down(cache_elements_l1 / (output_channels_subblock_max + output_image_subblock_max), 2);
	const size_t output_channels_block_max = // $ 224
		round_down(cache_elements_l2 / reduction_block_max, output_channels_subblock_max);
	const size_t output_image_block_max = // 4926
		round_down(cache_elements_l3 / reduction_block_max, output_image_subblock_max);
```

2. operation



3. simd

* three backends: x86 64 is one of them, use neon?
* vectorization happens in here
* a test in test/sgemm/sgemm
```cmake
IF(NNPACK_BACKEND STREQUAL "x86-64")
  SET(NNPACK_BACKEND_SRCS
    # Transformations
    src/x86_64-fma/2d-fourier-8x8.py
    src/x86_64-fma/2d-fourier-16x16.py
    src/x86_64-fma/2d-winograd-8x8-3x3.py
    # Tuple GEMM
    src/x86_64-fma/blas/s8gemm.py
    src/x86_64-fma/blas/c8gemm.py
    src/x86_64-fma/blas/s4c6gemm.py
    # Direct convolution
    src/x86_64-fma/blas/conv1x1.py
    # BLAS microkernels
    src/x86_64-fma/blas/sgemm.py)
```
3. gemm
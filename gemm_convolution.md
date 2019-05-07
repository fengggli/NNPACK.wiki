0. Note

* only supports inferences
* I am borrowing its vectorization operations


1. calculate sizes

| Data Type  | Size | Dim1 Limit| Dim2 Limit | Note
| ---------  | ---| --- | --- | --- |
| Image  | C\*HH\*WW x H'\*W'| x | x | Image is fit to L3 blk |
| Kernel | F x C\*HH\*WW | x | x |  kernel is fit to memory block |
| Output | Fx H'\*W'| x | x | x |

* The test can be done by adding a test in test/convolution-inference/smoke.cc
```C++
TEST(IMPLICIT_GEMM, conv3x3_resnet) {
	ConvolutionTester()
		.multithreading(false)
		.batchSize(1)
		.inputChannels(3)
		.outputChannels(16)
		.errorLimit(1.0e-5)
	        .inputSize(32, 32)
	        .kernelSize(3, 3)
	        .inputPadding(1, 1, 1, 1)
		.iterations(3)
		.errorLimit(1.0e-5)
		.testInference(nnp_convolution_algorithm_implicit_gemm, nnp_activation_identity);
}
```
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

        /** $ Here reduction_size is small enough, all can fit into cache */
        /** output_channels[3]*reduction_size[27]*sizeof(float) [4]*/
        const size_t packed_kernel_size = output_channels * // $1728
				min(reduction_block_max, reduction_size) * sizeof(float);
        //$ 110592 =  output_image_size[1024]* reduction_size[27] *sizeof(float)[4]
        const size_t packed_input_size = min(output_image_block_max, round_up(output_image_size, simd_width)) * 
				min(reduction_block_max, reduction_size) * sizeof(float);
```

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

        /** $ Here reduction_size is small enough, all can fit into cache /
        const size_t packed_kernel_size = output_channels * // $1728
				min(reduction_block_max, reduction_size) * sizeof(float);
        const size_t packed_input_size = min(output_image_block_max, round_up(output_image_size, simd_width)) * //$ 110592
				min(reduction_block_max, reduction_size) * sizeof(float);
```

With 16 input channels, blocks are not used(32x32 image can always fit into image block, reduction_block_max is 4920, large enough reduction_size (16x32x32), but this will increase when network goes deeper, x2)
```C++
	enum nnp_status status = nnp_status_success;
	void* memory_block = NULL;
	size_t memory_size = 0;
	const size_t simd_width = nnp_hwinfo.simd_width; // $8

	/* Calculate cache blocking parameters */
	const size_t cache_elements_l1 = nnp_hwinfo.blocking.l1 / sizeof(float); // $ 4096
	const size_t cache_elements_l2 = nnp_hwinfo.blocking.l2 / sizeof(float); // $ 32768
	const size_t cache_elements_l3 = nnp_hwinfo.blocking.l3 / sizeof(float); // $720896

	const size_t output_channels_subblock_max = nnp_hwinfo.sgemm.mr; // $4
	const size_t output_image_subblock_max = nnp_hwinfo.sgemm.nr; // $24

	const size_t reduction_size = input_channels * kernel_size.height * kernel_size.width; // 144
	const size_t output_image_size = output_size.height * output_size.width; // 1024
	const size_t reduction_block_max = // $146
		round_down(cache_elements_l1 / (output_channels_subblock_max + output_image_subblock_max), 2);
	const size_t output_channels_block_max = // $ 224
		round_down(cache_elements_l2 / reduction_block_max, output_channels_subblock_max);
	const size_t output_image_block_max = // $ 4920
		round_down(cache_elements_l3 / reduction_block_max, output_image_subblock_max);

        /** 9216 = output_channles[16]* reduction_size[144]*sizeof(float)[4] */
	const size_t packed_kernel_size = output_channels * 
				min(reduction_block_max, reduction_size) * sizeof(float);
        /** 589824 = output_image_size[1024]* reduction_size[144]*sizeof(float)[4] */
	const size_t packed_input_size = min(output_image_block_max, round_up(output_image_size, simd_width)) *
				min(reduction_block_max, reduction_size) * sizeof(float);
```

Conclution is that blocking is not used in our convolution configurations.

all matrix multiplication is transferred to tiling:
```
				nnp_hwinfo.sgemm = (struct sgemm) {
					.mr = 4,
					.nr = 24,
					.only_mr_x_nr = nnp_sgemm_only_4x24__fma3,
					.upto_mr_x_nr = nnp_sgemm_upto_4x24__fma3,
				};
```

all sgemm is reduced to 4x24 with fma3:
```C++
				nnp_hwinfo.sgemm = (struct sgemm) {
					.mr = 4,
					.nr = 24,
					.only_mr_x_nr = nnp_sgemm_only_4x24__fma3,
					.upto_mr_x_nr = nnp_sgemm_upto_4x24__fma3,
				};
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
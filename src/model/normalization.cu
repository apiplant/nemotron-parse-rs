__device__ __forceinline__ float nemotron_bf16_to_float(unsigned short value) {
  return __uint_as_float(static_cast<unsigned int>(value) << 16);
}

__device__ __forceinline__ unsigned short nemotron_float_to_bf16_rn(float value) {
  unsigned int bits = __float_as_uint(value);
  const unsigned int magnitude = bits & 0x7fffffffU;
  if (magnitude > 0x7f800000U) {
    // Preserve a quiet NaN while retaining its sign and payload.
    bits |= 0x00010000U;
  } else {
    // Round to nearest, ties to even, matching the BF16 tensor conversion.
    bits += 0x7fffU + ((bits >> 16) & 1U);
  }
  return static_cast<unsigned short>(bits >> 16);
}

extern "C" __global__ void nemotron_layer_norm_bf16(
    const unsigned short* input,
    const unsigned short* weight,
    const unsigned short* bias,
    unsigned short* output,
    int hidden,
    float eps) {
  __shared__ float partial[256];
  const int lane = threadIdx.x;
  const int base = blockIdx.x * hidden;

  float sum = 0.0f;
  for (int column = lane; column < hidden; column += blockDim.x) {
    sum += nemotron_bf16_to_float(input[base + column]);
  }
  partial[lane] = sum;
  __syncthreads();
  for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (lane < stride) partial[lane] += partial[lane + stride];
    __syncthreads();
  }
  const float mean = partial[0] / static_cast<float>(hidden);

  float square_sum = 0.0f;
  for (int column = lane; column < hidden; column += blockDim.x) {
    const float centered = nemotron_bf16_to_float(input[base + column]) - mean;
    square_sum += centered * centered;
  }
  partial[lane] = square_sum;
  __syncthreads();
  for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (lane < stride) partial[lane] += partial[lane + stride];
    __syncthreads();
  }
  const float inverse_std = rsqrtf(partial[0] / static_cast<float>(hidden) + eps);

  for (int column = lane; column < hidden; column += blockDim.x) {
    const float centered = nemotron_bf16_to_float(input[base + column]) - mean;
    const float normalized = centered * inverse_std;
    const float scaled = normalized * nemotron_bf16_to_float(weight[column]);
    output[base + column] = nemotron_float_to_bf16_rn(
        scaled + nemotron_bf16_to_float(bias[column]));
  }
}

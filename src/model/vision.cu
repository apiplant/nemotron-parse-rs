extern "C" __global__ void nemotron_pack_conv2_windows_bf16(
    const unsigned short* input,
    unsigned short* output,
    int channels,
    int rows,
    int cols) {
  const int width_out = cols / 4;
  const int elements = rows * width_out * channels * 4;
  for (int index = blockIdx.x * blockDim.x + threadIdx.x;
       index < elements;
       index += blockDim.x * gridDim.x) {
    const int kernel_x = index % 4;
    const int channel = (index / 4) % channels;
    const int output_x = (index / (4 * channels)) % width_out;
    const int row = index / (4 * channels * width_out);
    const int input_index = (channel * rows + row) * cols + output_x * 4 + kernel_x;
    output[index] = input[input_index];
  }
}

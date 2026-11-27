// Fused NaViT 16x16 RGB patch packing and OpenAI CLIP normalization.
// One CUDA thread writes one normalized patch scalar in [patch, channel, y, x] order.
extern "C" __global__ void nemotron_patchify_rgb(
    const unsigned char *__restrict__ rgb,
    float *__restrict__ patches,
    int width,
    int height,
    int total) {
    const int index = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x)
                    + static_cast<int>(threadIdx.x);
    if (index >= total) return;

    const int patch_columns = width / 16;
    const int patch = index / 768;
    const int elem = index - patch * 768;
    const int channel = elem / 256;
    const int in_patch = elem - channel * 256;
    const int patch_y = patch / patch_columns;
    const int patch_x = patch - patch_y * patch_columns;
    const int y = patch_y * 16 + in_patch / 16;
    const int x = patch_x * 16 + in_patch % 16;
    const int pixel = (y * width + x) * 3 + channel;

    const float means[3] = {0.48145466f, 0.4578275f, 0.40821073f};
    const float stds[3] = {0.26862954f, 0.26130258f, 0.27577711f};
    const float value = static_cast<float>(rgb[pixel]) * (1.0f / 255.0f);
    patches[index] = (value - means[channel]) / stds[channel];
}

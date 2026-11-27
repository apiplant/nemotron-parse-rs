//! Image sizing and NaViT patch preparation compatible with the released processor.

use image::{Rgb, RgbImage, imageops::FilterType};

pub const PATCH_SIZE: u32 = 16;
pub const WIDTH_ALIGNMENT: u32 = 64;
const MEAN: [f32; 3] = [0.48145466, 0.4578275, 0.40821073];
const STD: [f32; 3] = [0.26862954, 0.26130258, 0.27577711];

/// Resize only when a page exceeds the checkpoint's longest-edge bounds.
pub fn resize_for_model(image: RgbImage) -> RgbImage {
    let (width, height) = image.dimensions();
    let (mut target_height, mut target_width) = (height, width);
    let aspect = width as f64 / height as f64;
    if height > crate::MAX_IMAGE_HEIGHT {
        target_height = crate::MAX_IMAGE_HEIGHT;
        target_width = (target_height as f64 * aspect).floor().max(1.0) as u32;
    }
    if target_width > crate::MAX_IMAGE_WIDTH {
        target_width = crate::MAX_IMAGE_WIDTH;
        target_height = (target_width as f64 / aspect).floor().max(1.0) as u32;
    }
    if (target_width, target_height) == (width, height) {
        image
    } else {
        image::imageops::resize(&image, target_width, target_height, FilterType::Triangle)
    }
}

/// Pad at top-left with white pixels to a 16-high / 64-wide patch grid.
pub fn pad_to_navit_grid(image: &RgbImage) -> RgbImage {
    pad_to_navit_grid_owned(image.clone())
}

pub(crate) fn pad_to_navit_grid_owned(image: RgbImage) -> RgbImage {
    let width = image.width().div_ceil(WIDTH_ALIGNMENT) * WIDTH_ALIGNMENT;
    let height = image.height().div_ceil(PATCH_SIZE) * PATCH_SIZE;
    if image.dimensions() == (width, height) {
        return image;
    }
    let mut padded = RgbImage::from_pixel(width, height, Rgb([255, 255, 255]));
    image::imageops::replace(&mut padded, &image, 0, 0);
    padded
}

/// CPU reference implementation of channel-first 16×16 patch packing and CLIP normalization.
pub fn patchify(image: &RgbImage) -> Vec<f32> {
    assert_eq!(image.width() % PATCH_SIZE, 0);
    assert_eq!(image.height() % PATCH_SIZE, 0);
    let patch_rows = image.height() / PATCH_SIZE;
    let patch_cols = image.width() / PATCH_SIZE;
    let mut output = Vec::with_capacity((patch_rows * patch_cols * 768) as usize);
    for patch_y in 0..patch_rows {
        for patch_x in 0..patch_cols {
            for channel in 0..3 {
                for y in 0..PATCH_SIZE {
                    for x in 0..PATCH_SIZE {
                        let pixel =
                            image.get_pixel(patch_x * PATCH_SIZE + x, patch_y * PATCH_SIZE + y);
                        let unit = pixel[channel] as f32 / 255.0;
                        output.push((unit - MEAN[channel]) / STD[channel]);
                    }
                }
            }
        }
    }
    output
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pads_with_white_and_packs_patch_channel_first() {
        let source = RgbImage::from_pixel(2, 3, Rgb([255, 0, 0]));
        let padded = pad_to_navit_grid(&source);
        assert_eq!(padded.dimensions(), (64, 16));
        assert_eq!(padded.get_pixel(0, 0), &Rgb([255, 0, 0]));
        assert_eq!(padded.get_pixel(3, 0), &Rgb([255, 255, 255]));
        let patches = patchify(&padded);
        assert_eq!(patches.len(), 4 * 768);
        assert!((patches[0] - ((1.0 - MEAN[0]) / STD[0])).abs() < 1e-6);
        assert!((patches[256] - ((0.0 - MEAN[1]) / STD[1])).abs() < 1e-6);
    }

    #[test]
    fn leaves_in_bounds_page_dimensions_unchanged_before_padding() {
        let source = RgbImage::from_pixel(100, 200, Rgb([7, 8, 9]));
        assert_eq!(resize_for_model(source).dimensions(), (100, 200));
    }

    #[test]
    fn keeps_an_already_aligned_canvas_allocation() {
        let source = RgbImage::from_pixel(64, 16, Rgb([7, 8, 9]));
        let source_ptr = source.as_raw().as_ptr();
        let padded = pad_to_navit_grid_owned(source);
        assert_eq!(padded.dimensions(), (64, 16));
        assert_eq!(padded.as_raw().as_ptr(), source_ptr);
    }
}

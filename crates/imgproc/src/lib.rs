//! Image operations used by the pipeline, written to match OpenCV's definitions so results stay
//! comparable with OpenCV's without linking it.
//!
//! Images are packed, row-major `u8` buffers with `C` interleaved channels (BGR for colour).

mod color;
mod filter;
mod resize;
mod stats;

pub use color::{Matrix, Plane, PlaneMut, YuvColour, bgr_to_yuv420, yuv420_to_bgr};
pub use filter::{erode_rect, fill_ellipse, gaussian_blur, gaussian_kernel};
pub use resize::{resize_area, resize_bilinear};
pub use stats::{GrayHistogram, laplacian_variance, mean, mean_abs_diff};

/// Errors from constructing images.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum ImageError {
    #[error("buffer holds {got} bytes, expected {expected} for {width}x{height}x{channels}")]
    Size { got: usize, expected: usize, width: u32, height: u32, channels: usize },
    #[error("image size must be positive, got {width}x{height}")]
    Empty { width: u32, height: u32 },
}

/// A packed `u8` image with `C` interleaved channels.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Image<const C: usize> {
    width: u32,
    height: u32,
    data: Vec<u8>,
}

/// Three-channel image in BGR order.
pub type Bgr = Image<3>;
/// Single-channel image.
pub type Gray = Image<1>;

impl<const C: usize> Image<C> {
    /// Wraps a buffer of `width * height * C` bytes.
    ///
    /// # Errors
    /// [`ImageError::Size`] if the buffer length does not match, [`ImageError::Empty`] for a zero size.
    pub fn from_vec(width: u32, height: u32, data: Vec<u8>) -> Result<Self, ImageError> {
        if width == 0 || height == 0 {
            return Err(ImageError::Empty { width, height });
        }
        let expected = width as usize * height as usize * C;
        if data.len() != expected {
            return Err(ImageError::Size { got: data.len(), expected, width, height, channels: C });
        }
        Ok(Self { width, height, data })
    }

    /// An image filled with zeros.
    ///
    /// # Errors
    /// [`ImageError::Empty`] for a zero size.
    pub fn zeros(width: u32, height: u32) -> Result<Self, ImageError> {
        Self::from_vec(width, height, vec![0; width as usize * height as usize * C])
    }

    /// Width in pixels.
    #[must_use]
    pub fn width(&self) -> u32 {
        self.width
    }

    /// Height in pixels.
    #[must_use]
    pub fn height(&self) -> u32 {
        self.height
    }

    /// The packed pixel bytes.
    #[must_use]
    pub fn as_bytes(&self) -> &[u8] {
        &self.data
    }

    /// The packed pixel bytes, mutable.
    pub fn as_bytes_mut(&mut self) -> &mut [u8] {
        &mut self.data
    }

    /// Consumes the image and returns its bytes.
    #[must_use]
    pub fn into_bytes(self) -> Vec<u8> {
        self.data
    }

    /// Copies out the region `[x0, x1) x [y0, y1)`, clipped to the image; `None` if it is empty.
    #[must_use]
    pub fn crop(&self, x0: u32, y0: u32, x1: u32, y1: u32) -> Option<Self> {
        let (x1, y1) = (x1.min(self.width), y1.min(self.height));
        if x0 >= x1 || y0 >= y1 {
            return None;
        }
        let row = (x1 - x0) as usize * C;
        let mut data = Vec::with_capacity(row * (y1 - y0) as usize);
        for y in y0..y1 {
            let start = (y as usize * self.width as usize + x0 as usize) * C;
            data.extend_from_slice(&self.data[start..start + row]);
        }
        Some(Self { width: x1 - x0, height: y1 - y0, data })
    }

    /// Writes `patch` with its top-left corner at `(x0, y0)`; parts outside the image are skipped.
    pub fn paste(&mut self, patch: &Self, x0: u32, y0: u32) {
        let w = patch.width.min(self.width.saturating_sub(x0)) as usize;
        for py in 0..patch.height.min(self.height.saturating_sub(y0)) {
            let dst = ((y0 + py) as usize * self.width as usize + x0 as usize) * C;
            let src = py as usize * patch.width as usize * C;
            self.data[dst..dst + w * C].copy_from_slice(&patch.data[src..src + w * C]);
        }
    }
}

impl Bgr {
    /// Converts to grey with OpenCV's fixed-point BT.601 weights (`COLOR_BGR2GRAY`).
    #[must_use]
    pub fn to_gray(&self) -> Gray {
        let data = self
            .data
            .as_chunks::<3>()
            .0
            .iter()
            .map(|p| {
                let y = u32::from(p[0]) * 1868 + u32::from(p[1]) * 9617 + u32::from(p[2]) * 4899 + 8192;
                #[expect(clippy::cast_possible_truncation, reason = "weights sum to 2^14, so y >> 14 <= 255")]
                let v = (y >> 14) as u8;
                v
            })
            .collect();
        Gray { width: self.width, height: self.height, data }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_mismatched_buffers() {
        assert!(matches!(Bgr::from_vec(2, 2, vec![0; 11]), Err(ImageError::Size { .. })));
        assert!(matches!(Gray::zeros(0, 3), Err(ImageError::Empty { .. })));
    }

    #[test]
    fn gray_matches_opencv_weights() {
        let img = Bgr::from_vec(3, 1, vec![255, 0, 0, 0, 255, 0, 0, 0, 255]).expect("valid size");
        assert_eq!(img.to_gray().as_bytes(), &[29, 150, 76]);
    }

    #[test]
    fn crop_and_paste_round_trip() {
        let img = Gray::from_vec(4, 3, (0..12).collect()).expect("valid size");
        let patch = img.crop(1, 1, 3, 3).expect("inside the image");
        assert_eq!(patch.as_bytes(), &[5, 6, 9, 10]);
        let mut blank = Gray::zeros(4, 3).expect("valid size");
        blank.paste(&patch, 1, 1);
        assert_eq!(blank.as_bytes(), &[0, 0, 0, 0, 0, 5, 6, 0, 0, 9, 10, 0]);
        assert!(img.crop(3, 0, 3, 2).is_none());
    }
}

use std::fmt::Write as _;
use std::io::Cursor;

use desktop_core::{
    AnnotateBox, RawFrame, RawScreenshot, VisualSample, VisualSource, draw_annotations_rgba,
};
use desktop_proto::{
    DEFAULT_JPEG_QUALITY, ErrorCode, ImageFormat, Rect, RpcError, fit_screenshot_for,
};
use image::codecs::jpeg::JpegEncoder;
use image::codecs::png::PngEncoder;
use image::imageops::FilterType;
use image::{ColorType, ImageEncoder as _, RgbaImage};
use sha2::{Digest, Sha256};

/// Pixel layout parameters for an X11 `ZPixmap` buffer.
#[derive(Debug, Clone, Copy)]
pub struct ZPixmapFormat {
    pub width: u32,
    pub height: u32,
    pub bits_per_pixel: u8,
    pub red_mask: u32,
    pub green_mask: u32,
    pub blue_mask: u32,
    pub msb_first: bool,
}

/// Convert an X11 `ZPixmap` pixel buffer (24-bit or 32-bit true color) into tight RGBA8 bytes.
pub fn zpixmap_to_rgba(raw: &[u8], fmt: ZPixmapFormat) -> Result<Vec<u8>, RpcError> {
    let bpp = usize::from(fmt.bits_per_pixel / 8);
    if bpp != 3 && bpp != 4 {
        return Err(RpcError::new(
            ErrorCode::BackendError,
            format!(
                "unsupported X11 ZPixmap bits_per_pixel={}",
                fmt.bits_per_pixel
            ),
        ));
    }
    let px_count = (fmt.width as usize).saturating_mul(fmt.height as usize);
    let expected = px_count.saturating_mul(bpp);
    if raw.len() < expected {
        return Err(RpcError::new(
            ErrorCode::BackendError,
            format!(
                "short X11 image buffer: got {} bytes, expected at least {expected}",
                raw.len()
            ),
        ));
    }

    // Default to standard X11 24/32-bit BGRX masks if visual masks were not provided.
    let (rm, gm, bm) = if fmt.red_mask == 0 && fmt.green_mask == 0 && fmt.blue_mask == 0 {
        (0x00ff_0000, 0x0000_ff00, 0x0000_00ff)
    } else {
        (fmt.red_mask, fmt.green_mask, fmt.blue_mask)
    };
    let r_shift = rm.trailing_zeros();
    let g_shift = gm.trailing_zeros();
    let b_shift = bm.trailing_zeros();

    let mut out = Vec::with_capacity(px_count * 4);
    for chunk in raw[..expected].chunks_exact(bpp) {
        let pixel: u32 = match (bpp, fmt.msb_first) {
            (4, false) => u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]),
            (4, true) => u32::from_be_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]),
            (3, false) => u32::from_le_bytes([chunk[0], chunk[1], chunk[2], 0]),
            (3, true) => u32::from_be_bytes([0, chunk[0], chunk[1], chunk[2]]),
            _ => unreachable!(),
        };
        let r = ((pixel & rm) >> r_shift) as u8;
        let g = ((pixel & gm) >> g_shift) as u8;
        let b = ((pixel & bm) >> b_shift) as u8;
        out.extend_from_slice(&[r, g, b, 255]);
    }
    Ok(out)
}

/// Unannotated Linux RGBA8 frame awaiting Set-of-Marks drawing and JPEG/PNG encoding.
pub struct LinuxRawFrame {
    pub rgba: Vec<u8>,
    pub width: u32,
    pub height: u32,
    pub display_bounds: Rect,
}

impl LinuxRawFrame {
    /// Compute a lightweight [`VisualSample`] directly from the raw RGBA8 buffer without resizing
    /// or JPEG/PNG encoding, falling back to a 16-hex-char SHA-256 digest of the raw RGBA bytes
    /// only when `visual_sig` cannot be formed (frames smaller than 8x8 pixels).
    #[must_use]
    pub fn into_visual_sample(self) -> VisualSample {
        let width = self.width as usize;
        let height = self.height as usize;
        let visual_sig = width.checked_mul(4).and_then(|bpr| {
            desktop_core::visual_signature_from_pixels(&self.rgba, width, height, bpr, false)
        });
        let sha = if visual_sig.is_none() {
            let digest = Sha256::digest(&self.rgba);
            let mut hex = String::with_capacity(16);
            for b in &digest[..8] {
                let _ = write!(hex, "{b:02x}");
            }
            Some(hex)
        } else {
            None
        };
        VisualSample {
            sha,
            visual_sig,
            source: VisualSource::OneShot,
            bounds: self
                .display_bounds
                .is_finite()
                .then_some(self.display_bounds),
        }
    }
}

impl RawFrame for LinuxRawFrame {
    fn finalize(
        self: Box<Self>,
        format: ImageFormat,
        annotate: &[AnnotateBox],
        max_width: Option<u32>,
    ) -> Result<RawScreenshot, RpcError> {
        encode_rgba_screenshot(
            self.rgba,
            self.width,
            self.height,
            self.display_bounds,
            format,
            annotate,
            max_width,
        )
    }
}

/// Resize according to `(format, max_width)`, draw Set-of-Marks annotations at the final image
/// dimensions, and encode JPEG/PNG in memory.
pub fn encode_rgba_screenshot(
    rgba: Vec<u8>,
    src_w: u32,
    src_h: u32,
    display_bounds: Rect,
    format: ImageFormat,
    annotate: &[AnnotateBox],
    max_width: Option<u32>,
) -> Result<RawScreenshot, RpcError> {
    let img = RgbaImage::from_raw(src_w, src_h, rgba).ok_or_else(|| {
        RpcError::new(
            ErrorCode::BackendError,
            format!("invalid RGBA buffer for {src_w}x{src_h}"),
        )
    })?;

    let (out_w, out_h) = fit_screenshot_for(src_w, src_h, format, max_width);
    let mut final_img = if out_w != src_w || out_h != src_h {
        image::imageops::resize(&img, out_w, out_h, FilterType::Triangle)
    } else {
        img
    };

    let visual_sig = desktop_core::visual_signature_from_pixels(
        final_img.as_raw(),
        out_w as usize,
        out_h as usize,
        out_w as usize * 4,
        false,
    );

    if !annotate.is_empty() {
        let w = final_img.width() as usize;
        let h = final_img.height() as usize;
        draw_annotations_rgba(final_img.as_mut(), w, h, w * 4, display_bounds, annotate);
    }

    let bytes = match format {
        ImageFormat::Jpeg => {
            let rgb = image::DynamicImage::ImageRgba8(final_img).to_rgb8();
            let mut buf = Cursor::new(Vec::new());
            let mut enc = JpegEncoder::new_with_quality(&mut buf, DEFAULT_JPEG_QUALITY);
            enc.encode(rgb.as_raw(), out_w, out_h, ColorType::Rgb8.into())
                .map_err(|e| {
                    RpcError::new(ErrorCode::BackendError, format!("JPEG encode failed: {e}"))
                })?;
            buf.into_inner()
        }
        ImageFormat::Png => {
            let mut buf = Cursor::new(Vec::new());
            let enc = PngEncoder::new(&mut buf);
            enc.write_image(final_img.as_raw(), out_w, out_h, ColorType::Rgba8.into())
                .map_err(|e| {
                    RpcError::new(ErrorCode::BackendError, format!("PNG encode failed: {e}"))
                })?;
            buf.into_inner()
        }
    };

    Ok(RawScreenshot {
        width: out_w,
        height: out_h,
        display_bounds,
        mime_type: format.mime_type().to_string(),
        bytes,
        visual_sig,
    })
}

/// Decode encoded PNG/JPEG bytes (e.g. from Wayland `grim` or XDG Screenshot portal) into RGBA8.
pub fn decode_to_rgba(bytes: &[u8]) -> Result<(Vec<u8>, u32, u32), RpcError> {
    let dyn_img = image::load_from_memory(bytes).map_err(|e| {
        RpcError::new(
            ErrorCode::BackendError,
            format!("failed to decode captured image: {e}"),
        )
    })?;
    let rgba = dyn_img.to_rgba8();
    let (w, h) = rgba.dimensions();
    Ok((rgba.into_raw(), w, h))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn converts_bgrx_zpixmap_and_encodes_jpeg_png_with_annotations() {
        // 4x2 little-endian BGRX pixels: B=10, G=20, R=30, X=0
        let mut raw = Vec::new();
        for _ in 0..8 {
            raw.extend_from_slice(&[10, 20, 30, 0]);
        }
        let rgba = zpixmap_to_rgba(
            &raw,
            ZPixmapFormat {
                width: 4,
                height: 2,
                bits_per_pixel: 32,
                red_mask: 0x00ff_0000,
                green_mask: 0x0000_ff00,
                blue_mask: 0x0000_00ff,
                msb_first: false,
            },
        )
        .unwrap();
        assert_eq!(&rgba[..4], &[30, 20, 10, 255]);

        // Test JPEG + PNG + annotation round-trip on a 100x80 image.
        let solid = [20u8, 40, 80, 255].repeat(100 * 80);
        let bounds = Rect {
            x: 0.0,
            y: 0.0,
            width: 100.0,
            height: 80.0,
        };
        let jpeg =
            encode_rgba_screenshot(solid.clone(), 100, 80, bounds, ImageFormat::Jpeg, &[], None)
                .unwrap();
        assert_eq!(&jpeg.bytes[..3], &[0xFF, 0xD8, 0xFF]);

        let plain_png =
            encode_rgba_screenshot(solid.clone(), 100, 80, bounds, ImageFormat::Png, &[], None)
                .unwrap();
        assert_eq!(
            &plain_png.bytes[..8],
            &[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A]
        );

        let ann_png = encode_rgba_screenshot(
            solid,
            100,
            80,
            bounds,
            ImageFormat::Png,
            &[AnnotateBox {
                ref_id: "@e1".into(),
                bounds: Rect {
                    x: 10.0,
                    y: 12.0,
                    width: 30.0,
                    height: 20.0,
                },
            }],
            None,
        )
        .unwrap();
        assert_ne!(ann_png.bytes, plain_png.bytes);
    }

    #[test]
    fn retina_jpeg_downscaling_reduces_bytes_and_preserves_coords_and_annotations() {
        let src_w = 2880u32;
        let src_h = 1800u32;
        let bounds = Rect {
            x: 0.0,
            y: 0.0,
            width: 1440.0,
            height: 900.0,
        };
        let mut rgba = vec![0u8; (src_w * src_h * 4) as usize];
        for y in 0..src_h as usize {
            for x in 0..src_w as usize {
                let off = (y * src_w as usize + x) * 4;
                let stripe = ((x / 16) ^ (y / 12)) as u8;
                let grid = if x % 64 < 2 || y % 48 < 2 { 220u8 } else { 0u8 };
                rgba[off..off + 4].copy_from_slice(&[
                    ((y * 5 + x) % 241) as u8,
                    ((x * 3 + y) % 251) as u8,
                    stripe.wrapping_mul(19).saturating_add(grid),
                    255,
                ]);
            }
        }

        let default_jpeg = encode_rgba_screenshot(
            rgba.clone(),
            src_w,
            src_h,
            bounds,
            ImageFormat::Jpeg,
            &[],
            None,
        )
        .unwrap();
        let native_jpeg = encode_rgba_screenshot(
            rgba.clone(),
            src_w,
            src_h,
            bounds,
            ImageFormat::Jpeg,
            &[],
            Some(0),
        )
        .unwrap();
        assert_eq!((default_jpeg.width, default_jpeg.height), (1280, 800));
        assert_eq!((native_jpeg.width, native_jpeg.height), (2880, 1800));
        assert!(
            default_jpeg.bytes.len() * 2 < native_jpeg.bytes.len(),
            "1280px JPEG ({} B) should be less than half of 2880px JPEG ({} B)",
            default_jpeg.bytes.len(),
            native_jpeg.bytes.len()
        );

        let pt = desktop_proto::screenshot_to_global(
            default_jpeg.display_bounds,
            default_jpeg.width,
            default_jpeg.height,
            640.0,
            400.0,
        )
        .unwrap();
        assert!((pt.x - 720.0).abs() < 1e-6);
        assert!((pt.y - 450.0).abs() < 1e-6);

        // PNG default keeps fit_screenshot bounds; explicit max_width caps PNG and aligns SoM boxes.
        let png_capped = encode_rgba_screenshot(
            rgba,
            src_w,
            src_h,
            bounds,
            ImageFormat::Png,
            &[AnnotateBox {
                ref_id: "@e1".into(),
                bounds: Rect {
                    x: 144.0,
                    y: 90.0,
                    width: 288.0,
                    height: 180.0,
                },
            }],
            Some(1280),
        )
        .unwrap();
        assert_eq!((png_capped.width, png_capped.height), (1280, 800));
        let (decoded, dw, dh) = decode_to_rgba(&png_capped.bytes).unwrap();
        assert_eq!((dw, dh), (1280, 800));
        let off = (80 * 1280 + 128) * 4;
        assert_eq!(&decoded[off..off + 4], &[255, 68, 58, 255]);
    }

    #[test]
    fn into_visual_sample_computes_signature_and_detects_localized_change() {
        let w = 64u32;
        let h = 64u32;
        let bounds = Rect {
            x: 10.0,
            y: 20.0,
            width: 64.0,
            height: 64.0,
        };
        let base_rgba = [24u8, 32, 40, 255].repeat((w * h) as usize);

        let expected_sig = desktop_core::visual_signature_from_pixels(
            &base_rgba,
            w as usize,
            h as usize,
            (w as usize) * 4,
            false,
        )
        .unwrap();

        let sample_a = LinuxRawFrame {
            rgba: base_rgba.clone(),
            width: w,
            height: h,
            display_bounds: bounds,
        }
        .into_visual_sample();
        let sample_b = LinuxRawFrame {
            rgba: base_rgba.clone(),
            width: w,
            height: h,
            display_bounds: bounds,
        }
        .into_visual_sample();

        assert_eq!(sample_a.visual_sig, Some(expected_sig));
        assert_eq!(sample_a.sha, None);
        assert_eq!(sample_a.source, VisualSource::OneShot);
        assert_eq!(sample_a.bounds, Some(bounds));
        assert_eq!(
            desktop_core::max_visual_delta(
                &sample_a.visual_sig.unwrap(),
                &sample_b.visual_sig.unwrap()
            ),
            0
        );

        // Mutate a localized 8x8 tile (tile (1, 1): x in 8..16, y in 8..16).
        let mut changed_rgba = base_rgba;
        for y in 8..16usize {
            for x in 8..16usize {
                let off = (y * (w as usize) + x) * 4;
                changed_rgba[off..off + 4].copy_from_slice(&[240, 240, 240, 255]);
            }
        }
        let sample_changed = LinuxRawFrame {
            rgba: changed_rgba,
            width: w,
            height: h,
            display_bounds: bounds,
        }
        .into_visual_sample();

        assert_eq!(sample_changed.sha, None);
        assert_eq!(sample_changed.source, VisualSource::OneShot);
        let sig_a = sample_a.visual_sig.unwrap();
        let sig_changed = sample_changed.visual_sig.unwrap();
        let delta = desktop_core::max_visual_delta(&sig_a, &sig_changed);
        assert!(
            delta >= desktop_core::frame_ring::DEFAULT_VISUAL_DIFF_THRESHOLD,
            "localized tile change should exceed threshold, got delta={delta}"
        );
        // Untouched tile (0, 0) stays identical while tile (1, 1) reflects the bright patch.
        assert_eq!(sig_a[0], sig_changed[0]);
        assert_ne!(sig_a[9], sig_changed[9]);
    }

    #[test]
    fn into_visual_sample_falls_back_to_sha_for_small_frames() {
        let bounds = Rect {
            x: 0.0,
            y: 0.0,
            width: 4.0,
            height: 4.0,
        };
        let rgba_a = [10u8, 20, 30, 255].repeat(4 * 4);
        let mut rgba_b = rgba_a.clone();
        rgba_b[0] = 200;

        let sample_a1 = LinuxRawFrame {
            rgba: rgba_a.clone(),
            width: 4,
            height: 4,
            display_bounds: bounds,
        }
        .into_visual_sample();
        let sample_a2 = LinuxRawFrame {
            rgba: rgba_a.clone(),
            width: 4,
            height: 4,
            display_bounds: bounds,
        }
        .into_visual_sample();
        let sample_b = LinuxRawFrame {
            rgba: rgba_b,
            width: 4,
            height: 4,
            display_bounds: bounds,
        }
        .into_visual_sample();

        assert_eq!(sample_a1.visual_sig, None);
        assert_eq!(sample_a1.source, VisualSource::OneShot);
        assert_eq!(sample_a1.bounds, Some(bounds));

        let sha_a = sample_a1.sha.as_deref().expect("small frame must set sha");
        assert_eq!(sha_a.len(), 16);
        assert!(
            sha_a
                .bytes()
                .all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')),
            "sha should be 16 lowercase hex chars, got {sha_a:?}"
        );
        let digest = Sha256::digest(&rgba_a);
        let mut expected_hex = String::with_capacity(16);
        for b in &digest[..8] {
            let _ = write!(expected_hex, "{b:02x}");
        }
        assert_eq!(sha_a, expected_hex);
        assert_eq!(sample_a1.sha, sample_a2.sha);
        assert_ne!(sample_a1.sha, sample_b.sha);

        // One dimension < 8 (e.g. 8x4) also falls back to SHA-256.
        let strip = LinuxRawFrame {
            rgba: [5u8, 15, 25, 255].repeat(8 * 4),
            width: 8,
            height: 4,
            display_bounds: Rect {
                x: 0.0,
                y: 0.0,
                width: 8.0,
                height: 4.0,
            },
        }
        .into_visual_sample();
        assert_eq!(strip.visual_sig, None);
        assert_eq!(strip.sha.as_deref().map(str::len), Some(16));
    }

    #[test]
    fn into_visual_sample_gates_non_finite_display_bounds() {
        let rgba = [128u8, 128, 128, 255].repeat(16 * 16);
        let finite = Rect {
            x: 1.0,
            y: 2.0,
            width: 16.0,
            height: 16.0,
        };
        let ok_sample = LinuxRawFrame {
            rgba: rgba.clone(),
            width: 16,
            height: 16,
            display_bounds: finite,
        }
        .into_visual_sample();
        assert_eq!(ok_sample.bounds, Some(finite));

        for bad in [
            Rect {
                x: f64::NAN,
                y: 0.0,
                width: 16.0,
                height: 16.0,
            },
            Rect {
                x: 0.0,
                y: f64::INFINITY,
                width: 16.0,
                height: 16.0,
            },
            Rect {
                x: 0.0,
                y: 0.0,
                width: f64::NEG_INFINITY,
                height: 16.0,
            },
            Rect {
                x: 0.0,
                y: 0.0,
                width: 16.0,
                height: f64::NAN,
            },
        ] {
            let sample = LinuxRawFrame {
                rgba: rgba.clone(),
                width: 16,
                height: 16,
                display_bounds: bad,
            }
            .into_visual_sample();
            assert!(sample.visual_sig.is_some());
            assert_eq!(
                sample.bounds, None,
                "non-finite bounds {bad:?} must be None"
            );
        }
    }
}

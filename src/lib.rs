#![cfg_attr(all(feature = "bench", test), feature(test))]

//! RustFFT allows users to compute arbitrary-sized FFTs in O(nlogn) time.
//!
//! The recommended way to use RustFFT is to create a [`FFTplanner`](struct.FFTplanner.html) instance and then call its
//! `plan_fft` method. This method will automatically choose which FFT algorithms are best
//! for a given size and initialize the required buffers and precomputed data.
//!
//! ```
//! // Perform a forward FFT of size 1234
//! use std::sync::Arc;
//! use rustfft::FFTplanner;
//! use rustfft::num_complex::Complex;
//! use rustfft::num_traits::Zero;
//!
//! let mut input:  Vec<Complex<f32>> = vec![Complex::zero(); 1234];
//! let mut output: Vec<Complex<f32>> = vec![Complex::zero(); 1234];
//!
//! let mut planner = FFTplanner::new(false);
//! let fft = planner.plan_fft(1234);
//! fft.process(&mut input, &mut output);
//! 
//! // The fft instance returned by the planner is stored behind an `Arc`, so it's cheap to clone
//! let fft_clone = Arc::clone(&fft);
//! ```
//! The planner returns trait objects of the [`FFT`](trait.FFT.html) trait, allowing for FFT sizes that aren't known
//! until runtime.
//! 
//! RustFFT also exposes individual FFT algorithms. If you know beforehand that you need a power-of-two FFT, you can
//! avoid the overhead of the planner and trait object by directly creating instances of the Radix4 algorithm:
//!
//! ```
//! // Computes a forward FFT of size 4096
//! use rustfft::algorithm::Radix4;
//! use rustfft::FFT;
//! use rustfft::num_complex::Complex;
//! use rustfft::num_traits::Zero;
//!
//! let mut input:  Vec<Complex<f32>> = vec![Complex::zero(); 4096];
//! let mut output: Vec<Complex<f32>> = vec![Complex::zero(); 4096];
//!
//! let fft = Radix4::new(4096, false);
//! fft.process(&mut input, &mut output);
//! ```
//!
//! For the vast majority of situations, simply using the [`FFTplanner`](struct.FFTplanner.html) will be enough, but
//! advanced users may have better insight than the planner into which algorithms are best for a specific size. See the
//! [`algorithm`](algorithm/index.html) module for a complete list of algorithms implemented by RustFFT.
//!
//! ### Normalization
//!
//! RustFFT does not normalize outputs. Callers must manually normalize the results by scaling each element by
//! `1/len().sqrt()`. Multiple normalization steps can be merged into one via pairwise multiplication, so when
//! doing a forward FFT followed by an inverse FFT, callers can normalize once by scaling each element by `1/len()`
//!
//! ### Output Order
//!
//! Elements in the output are ordered by ascending frequency, with the first element corresponding to frequency 0.
//!
//! ### Real FFTs
//!
//! For real-valued signals, RustFFT provides real-to-complex forward FFTs and complex-to-real
//! inverse FFTs via [`RealToComplex`](trait.RealToComplex.html) and
//! [`ComplexToReal`](trait.ComplexToReal.html). These are roughly twice as fast as complex FFTs
//! of the same size, and accept real (`f32`/`f64`) buffers directly. Only even sizes are
//! supported.
//!
//! Because the spectrum of a real signal has conjugate symmetry (`X[k] == conj(X[len - k])`),
//! only the first `len / 2 + 1` bins are computed. Like the complex FFTs, real FFTs are not
//! normalized: a forward FFT followed by an inverse FFT scales the signal by `len`.
//!
//! ```
//! // Perform a forward real FFT of size 1234, and invert it
//! use rustfft::{FFTplanner, RealToComplex, ComplexToReal};
//! use rustfft::num_complex::Complex;
//! use rustfft::num_traits::Zero;
//!
//! let mut input:    Vec<f32>          = vec![0.0; 1234];
//! let mut spectrum: Vec<Complex<f32>> = vec![Zero::zero(); 618];
//! let mut restored: Vec<f32>          = vec![0.0; 1234];
//!
//! let mut forward_planner = FFTplanner::new(false);
//! let fft = forward_planner.plan_real_fft(1234);
//! let mut scratch: Vec<Complex<f32>> = vec![Zero::zero(); fft.scratch_len()];
//! fft.process(&mut input, &mut spectrum, &mut scratch);
//!
//! let mut inverse_planner = FFTplanner::new(true);
//! let ifft = inverse_planner.plan_real_inverse_fft(1234);
//! ifft.process(&mut spectrum, &mut restored, &mut scratch);
//! // `restored` now contains the original signal, scaled by 1234
//! ```

#![allow(unknown_lints)] // The "bare trait objects" lint is unknown on rustc 1.26
#![allow(bare_trait_objects)]

pub extern crate num_complex;
pub extern crate num_traits;
extern crate num_integer;
extern crate strength_reduce;
extern crate transpose;



/// Individual FFT algorithms
pub mod algorithm;
mod math_utils;
mod array_utils;
mod plan;
mod twiddles;
mod common;

use num_complex::Complex;

pub use plan::FFTplanner;
pub use common::FFTnum;



/// A trait that allows FFT algorithms to report their expected input/output size
pub trait Length {
    /// The FFT size that this algorithm can process
    fn len(&self) -> usize;
}

/// A trait that allows FFT algorithms to report whether they compute forward FFTs or inverse FFTs
pub trait IsInverse {
    /// Returns false if this instance computes forward FFTs, true for inverse FFTs
    fn is_inverse(&self) -> bool;
}

/// An umbrella trait for all available FFT algorithms
pub trait FFT<T: FFTnum>: Length + IsInverse + Sync + Send {
    /// Computes an FFT on the `input` buffer and places the result in the `output` buffer.
    ///
    /// The output is not normalized. Callers must manually normalize the results by scaling each element by
    /// `1/len().sqrt()`. Multiple normalization steps can be merged into one via pairwise multiplication, so when
    /// doing a forward FFT followed by an inverse FFT, callers can normalize once by scaling each element by `1/len()`
    ///
    /// This method uses the `input` buffer as scratch space, so the contents of `input` should be considered garbage
    /// after calling
    fn process(&self, input: &mut [Complex<T>], output: &mut [Complex<T>]);

    /// Divides the `input` and `output` buffers into chunks of length self.len(), then computes an FFT on each chunk.
    ///
    /// The output is not normalized. Callers must manually normalize the results by scaling each element by
    /// `1/len().sqrt()`. Multiple normalization steps can be merged into one via pairwise multiplication, so when
    /// doing a forward FFT followed by an inverse FFT, callers can normalize once by scaling each element by `1/len()`
    ///
    /// This method uses the `input` buffer as scratch space, so the contents of `input` should be considered garbage
    /// after calling
    fn process_multi(&self, input: &mut [Complex<T>], output: &mut [Complex<T>]);
}

/// A trait for FFT algorithms which take real input and produce complex output.
///
/// Because the FFT of a real signal has conjugate symmetry (`X[k] == conj(X[len - k])`),
/// only the first `len / 2 + 1` output bins are computed; the rest are redundant.
/// Only even lengths are supported.
pub trait RealToComplex<T: FFTnum>: Length + IsInverse + Sync + Send {
    /// Computes the FFT of the real-valued `input` buffer, placing the first
    /// `self.len() / 2 + 1` bins of the spectrum in `output`.
    ///
    /// `input` must have length `self.len()`, `output` must have length `self.len() / 2 + 1`,
    /// and `scratch` must have length `self.scratch_len()`.
    ///
    /// The output is not normalized. This method uses the `input` and `scratch` buffers as
    /// scratch space, so their contents should be considered garbage after calling.
    fn process(&self, input: &mut [T], output: &mut [Complex<T>], scratch: &mut [Complex<T>]);

    /// Returns the length that `process` requires the `scratch` buffer to be
    /// (equal to `self.len() / 2`)
    fn scratch_len(&self) -> usize;
}

/// A trait for FFT algorithms which take the spectrum of a real signal as input,
/// and produce real output.
///
/// The input is the first `len / 2 + 1` bins of the spectrum, as produced by
/// [`RealToComplex`](trait.RealToComplex.html). The imaginary parts of `input[0]` and
/// `input[len / 2]` are assumed to be zero and are ignored. Only even lengths are supported.
pub trait ComplexToReal<T: FFTnum>: Length + IsInverse + Sync + Send {
    /// Computes the inverse FFT of the `input` spectrum, placing the real-valued result
    /// in `output`.
    ///
    /// `input` must have length `self.len() / 2 + 1`, `output` must have length `self.len()`,
    /// and `scratch` must have length `self.scratch_len()`.
    ///
    /// The output is not normalized: a `RealToComplex` FFT followed by a `ComplexToReal`
    /// inverse FFT scales the signal by `self.len()`. This method uses the `input` and
    /// `scratch` buffers as scratch space, so their contents should be considered garbage
    /// after calling.
    fn process(&self, input: &mut [Complex<T>], output: &mut [T], scratch: &mut [Complex<T>]);

    /// Returns the length that `process` requires the `scratch` buffer to be
    /// (equal to `self.len() / 2`)
    fn scratch_len(&self) -> usize;
}

#[cfg(test)]
extern crate rand;
#[cfg(test)]
mod test_utils;

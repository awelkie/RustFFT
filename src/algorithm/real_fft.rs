use std::sync::Arc;

use num_complex::Complex;
use num_traits::{Zero, FromPrimitive};

use common::{FFTnum, verify_length_real_to_complex};

use ::{Length, IsInverse, FFT, RealToComplex};
use twiddles;

/// FFT algorithm which takes real input, computing the spectrum via an inner
/// complex FFT of half the size
///
/// The forward FFT of a real signal has conjugate symmetry, so this algorithm packs
/// pairs of real inputs into complex values, computes a complex FFT of half the size,
/// and then applies an O(n) "split" step to recover the first `len / 2 + 1` bins of
/// the spectrum. This makes it roughly twice as fast as a complex FFT of the same size.
///
/// ~~~
/// // Computes a forward real FFT of size 1234
/// use std::sync::Arc;
/// use rustfft::algorithm::{RealFFT, DFT};
/// use rustfft::{FFT, RealToComplex};
/// use rustfft::num_complex::Complex;
/// use rustfft::num_traits::Zero;
///
/// // the inner FFT has half the size of the real FFT
/// let inner_fft = Arc::new(DFT::new(617, false)) as Arc<FFT<f32>>;
/// let fft = RealFFT::new(inner_fft);
///
/// let mut input:   Vec<f32>          = vec![0.0; 1234];
/// let mut output:  Vec<Complex<f32>> = vec![Zero::zero(); 618];
/// let mut scratch: Vec<Complex<f32>> = vec![Zero::zero(); fft.scratch_len()];
/// fft.process(&mut input, &mut output, &mut scratch);
/// ~~~
pub struct RealFFT<T> {
    inner_fft: Arc<FFT<T>>,
    twiddles: Vec<Complex<T>>,
}

impl<T: FFTnum> RealFFT<T> {
    /// Creates a real FFT instance which will process inputs of size `2 * inner_fft.len()`.
    ///
    /// `inner_fft` must be a forward FFT with a nonzero length.
    pub fn new(inner_fft: Arc<FFT<T>>) -> Self {
        assert!(!inner_fft.is_inverse(),
            "RealFFT requires a forward inner FFT, but the provided inner FFT computes inverse FFTs");
        assert!(inner_fft.len() > 0, "RealFFT requires an inner FFT of nonzero length");

        let half_len = inner_fft.len();
        let twiddles: Vec<Complex<T>> = (0..half_len / 2 + 1)
            .map(|k| twiddles::single_twiddle(k, half_len * 2, false))
            .collect();

        RealFFT {
            inner_fft: inner_fft,
            twiddles: twiddles,
        }
    }

    fn perform_fft(&self, input: &mut [T], output: &mut [Complex<T>], scratch: &mut [Complex<T>]) {
        let half_len = self.inner_fft.len();

        // STEP 1: pack pairs of real inputs into the complex scratch buffer:
        // even-indexed samples become real parts, odd-indexed samples become imaginary parts
        for (packed, pair) in scratch.iter_mut().zip(input.chunks(2)) {
            *packed = Complex::new(pair[0], pair[1]);
        }

        // STEP 2: compute a complex FFT of half the size. The result Z lands in
        // output[..half_len]; the inner FFT uses `scratch` as its scratch space
        self.inner_fft.process(scratch, &mut output[..half_len]);

        // STEP 3: "split" step. With Z the FFT we just computed and W = e^(-2pi*i/len):
        //   Xeven[k] = (Z[k] + conj(Z[half_len - k])) / 2       (spectrum of even samples)
        //   Xodd[k]  = -i * (Z[k] - conj(Z[half_len - k])) / 2  (spectrum of odd samples)
        //   X[k]              = Xeven[k] + W^k * Xodd[k]
        //   X[half_len - k]   = conj(Xeven[k] - W^k * Xodd[k])
        // Each (k, half_len - k) pair is read before either is written, so the
        // in-place update is safe. The self-paired middle bin (k == half_len - k)
        // computes the same value through both formulas.
        let half: T = FromPrimitive::from_f64(0.5).unwrap();

        let first_value = output[0];
        output[0] = Complex::new(first_value.re + first_value.im, Zero::zero());
        output[half_len] = Complex::new(first_value.re - first_value.im, Zero::zero());

        for k in 1..half_len / 2 + 1 {
            let below = output[k];
            let above = output[half_len - k];

            let x_even = (below + above.conj()).scale(half);
            let half_diff = (below - above.conj()).scale(half);
            let x_odd = Complex::new(half_diff.im, -half_diff.re); // -i * half_diff
            let twiddled = x_odd * self.twiddles[k];

            output[k] = x_even + twiddled;
            output[half_len - k] = (x_even - twiddled).conj();
        }
    }
}

impl<T: FFTnum> RealToComplex<T> for RealFFT<T> {
    fn process(&self, input: &mut [T], output: &mut [Complex<T>], scratch: &mut [Complex<T>]) {
        verify_length_real_to_complex(input, output, scratch, self.len());

        self.perform_fft(input, output, scratch);
    }

    fn scratch_len(&self) -> usize {
        self.inner_fft.len()
    }
}

impl<T> Length for RealFFT<T> {
    #[inline(always)]
    fn len(&self) -> usize {
        2 * self.inner_fft.len()
    }
}

impl<T> IsInverse for RealFFT<T> {
    #[inline(always)]
    fn is_inverse(&self) -> bool {
        false
    }
}

#[cfg(test)]
mod unit_tests {
    use super::*;
    use std::sync::Arc;
    use test_utils::check_real_fft_algorithm;
    use algorithm::DFT;

    #[test]
    fn test_real_fft_known_len_4() {
        // hand-computed: DFT of [1, 2, 3, 4] is [10, -2+2i, -2, -2-2i];
        // the real FFT returns the first 3 bins
        let fft = RealFFT::new(Arc::new(DFT::new(2, false)) as Arc<FFT<f32>>);

        let mut input = vec![1f32, 2f32, 3f32, 4f32];
        let mut output = vec![Zero::zero(); 3];
        let mut scratch = vec![Zero::zero(); 2];
        fft.process(&mut input, &mut output, &mut scratch);

        let expected = [
            Complex { re: 10f32, im: 0f32 },
            Complex { re: -2f32, im: 2f32 },
            Complex { re: -2f32, im: 0f32 },
        ];
        for (&actual, &expected) in output.iter().zip(expected.iter()) {
            assert!((actual - expected).norm() < 0.0001f32,
                "expected {:?}, got {:?}", expected, actual);
        }
    }

    #[test]
    fn test_real_fft_matches_dft() {
        // every even size from 2 to 64, covering the self-paired middle bin
        // (even half_len) and the empty pair loop (half_len == 1)
        for half_len in 1..33 {
            let inner = Arc::new(DFT::new(half_len, false)) as Arc<FFT<f32>>;
            let fft = RealFFT::new(inner);
            check_real_fft_algorithm(&fft, 2 * half_len);
        }

        // prime halves (22 = 2*11, 26 = 2*13) and larger composites (120, 960)
        for &half_len in &[11, 13, 60, 480] {
            let inner = Arc::new(DFT::new(half_len, false)) as Arc<FFT<f32>>;
            let fft = RealFFT::new(inner);
            check_real_fft_algorithm(&fft, 2 * half_len);
        }
    }

    #[test]
    #[should_panic]
    fn test_real_fft_rejects_inverse_inner() {
        RealFFT::new(Arc::new(DFT::new(4, true)) as Arc<FFT<f32>>);
    }

    #[test]
    #[should_panic]
    fn test_real_fft_rejects_empty_inner() {
        RealFFT::new(Arc::new(DFT::new(0, false)) as Arc<FFT<f32>>);
    }

    #[test]
    #[should_panic]
    fn test_real_fft_wrong_input_length() {
        let fft = RealFFT::new(Arc::new(DFT::new(4, false)) as Arc<FFT<f32>>);
        let mut input = vec![0f32; 7]; // should be 8
        let mut output = vec![Zero::zero(); 5];
        let mut scratch = vec![Zero::zero(); 4];
        fft.process(&mut input, &mut output, &mut scratch);
    }

    #[test]
    #[should_panic]
    fn test_real_fft_wrong_output_length() {
        let fft = RealFFT::new(Arc::new(DFT::new(4, false)) as Arc<FFT<f32>>);
        let mut input = vec![0f32; 8];
        let mut output = vec![Zero::zero(); 4]; // should be 5
        let mut scratch = vec![Zero::zero(); 4];
        fft.process(&mut input, &mut output, &mut scratch);
    }

    #[test]
    #[should_panic]
    fn test_real_fft_wrong_scratch_length() {
        let fft = RealFFT::new(Arc::new(DFT::new(4, false)) as Arc<FFT<f32>>);
        let mut input = vec![0f32; 8];
        let mut output = vec![Zero::zero(); 5];
        let mut scratch = vec![Zero::zero(); 3]; // should be 4
        fft.process(&mut input, &mut output, &mut scratch);
    }
}

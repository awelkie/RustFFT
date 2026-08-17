use num_complex::Complex;
use num_traits::Zero;

use std::sync::Arc;

use rand::{StdRng, SeedableRng};
use rand::distributions::{Normal, Distribution};

use algorithm::{DFT, butterflies};
use {FFT, RealToComplex, ComplexToReal};


/// The seed for the random number generator used to generate
/// random signals. It's defined here so that we have deterministic
/// tests
const RNG_SEED: [u8; 32] = [1, 9, 1, 0, 1, 1, 4, 3, 1, 4, 9, 8,
    4, 1, 4, 8, 2, 8, 1, 2, 2, 2, 6, 1, 2, 3, 4, 5, 6, 7, 8, 9];

pub fn random_signal(length: usize) -> Vec<Complex<f32>> {
    let mut sig = Vec::with_capacity(length);
    let normal_dist = Normal::new(0.0, 10.0);
    let mut rng: StdRng = SeedableRng::from_seed(RNG_SEED);
    for _ in 0..length {
        sig.push(Complex{re: (normal_dist.sample(&mut rng) as f32),
                         im: (normal_dist.sample(&mut rng) as f32)});
    }
    return sig;
}

pub fn compare_vectors(vec1: &[Complex<f32>], vec2: &[Complex<f32>]) -> bool {
    assert_eq!(vec1.len(), vec2.len());
    let mut sse = 0f32;
    for (&a, &b) in vec1.iter().zip(vec2.iter()) {
        sse = sse + (a - b).norm();
    }
    return (sse / vec1.len() as f32) < 0.1f32;
}

pub fn check_fft_algorithm(fft: &FFT<f32>, size: usize, inverse: bool) {
    assert_eq!(fft.len(), size, "Algorithm reported incorrect size");
    assert_eq!(fft.is_inverse(), inverse, "Algorithm reported incorrect inverse value");

    let n = 5;

    //test the forward direction
    let dft = DFT::new(size, inverse);

    // set up buffers
    let mut expected_input = random_signal(size * n);
    let mut actual_input = expected_input.clone();
    let mut multi_input = expected_input.clone();

    let mut expected_output = vec![Zero::zero(); size * n];
    let mut actual_output = expected_output.clone();
    let mut multi_output = expected_output.clone();

    // perform the test
    dft.process_multi(&mut expected_input, &mut expected_output);
    fft.process_multi(&mut multi_input, &mut multi_output);

    for (input_chunk, output_chunk) in actual_input.chunks_mut(size).zip(actual_output.chunks_mut(size)) {
        fft.process(input_chunk, output_chunk);
    }

    //assert!(compare_vectors(&expected_output, &actual_output), "process() failed, length = {}, inverse = {}", size, inverse);
    assert!(compare_vectors(&expected_output, &multi_output), "process_multi() failed, length = {}, inverse = {}", size, inverse);
}

pub fn make_butterfly(len: usize, inverse: bool) -> Arc<butterflies::FFTButterfly<f32>> {
    match len {
        2 => Arc::new(butterflies::Butterfly2::new(inverse)),
        3 => Arc::new(butterflies::Butterfly3::new(inverse)),
        4 => Arc::new(butterflies::Butterfly4::new(inverse)),
        5 => Arc::new(butterflies::Butterfly5::new(inverse)),
        6 => Arc::new(butterflies::Butterfly6::new(inverse)),
        7 => Arc::new(butterflies::Butterfly7::new(inverse)),
        8 => Arc::new(butterflies::Butterfly8::new(inverse)),
        16 => Arc::new(butterflies::Butterfly16::new(inverse)),
        _ => panic!("Invalid butterfly size: {}", len),
    }
}

pub fn random_real_signal(length: usize) -> Vec<f32> {
    let mut sig = Vec::with_capacity(length);
    let normal_dist = Normal::new(0.0, 10.0);
    let mut rng: StdRng = SeedableRng::from_seed(RNG_SEED);
    for _ in 0..length {
        sig.push(normal_dist.sample(&mut rng) as f32);
    }
    return sig;
}

pub fn compare_real_vectors(vec1: &[f32], vec2: &[f32]) -> bool {
    assert_eq!(vec1.len(), vec2.len());
    let mut sse = 0f32;
    for (&a, &b) in vec1.iter().zip(vec2.iter()) {
        sse = sse + (a - b).abs();
    }
    return (sse / vec1.len() as f32) < 0.1f32;
}

/// Verifies a RealToComplex algorithm by comparing its output against the
/// complex DFT of the same signal with zero imaginary parts
pub fn check_real_fft_algorithm(fft: &RealToComplex<f32>, len: usize) {
    assert_eq!(fft.len(), len, "Algorithm reported incorrect size");
    assert!(!fft.is_inverse(), "RealToComplex algorithm reported incorrect inverse value");
    assert_eq!(fft.scratch_len(), len / 2, "Algorithm reported incorrect scratch length");

    let real_signal = random_real_signal(len);

    // compute the expected spectrum with the DFT algorithm, using zero imaginary parts
    let mut complex_signal: Vec<Complex<f32>> = real_signal.iter().map(|&x| Complex::new(x, 0.0)).collect();
    let mut expected_spectrum = vec![Zero::zero(); len];
    let dft = DFT::new(len, false);
    dft.process(&mut complex_signal, &mut expected_spectrum);

    let mut input = real_signal.clone();
    let mut output = vec![Zero::zero(); len / 2 + 1];
    let mut scratch = vec![Zero::zero(); fft.scratch_len()];
    fft.process(&mut input, &mut output, &mut scratch);

    assert!(compare_vectors(&expected_spectrum[..len / 2 + 1], &output), "process() failed, length = {}", len);
}

/// Verifies a ComplexToReal algorithm by building a valid real-signal spectrum
/// with the DFT algorithm, and checking that the inverse returns len * signal
pub fn check_real_inverse_fft_algorithm(fft: &ComplexToReal<f32>, len: usize) {
    assert_eq!(fft.len(), len, "Algorithm reported incorrect size");
    assert!(fft.is_inverse(), "ComplexToReal algorithm reported incorrect inverse value");
    assert_eq!(fft.scratch_len(), len / 2, "Algorithm reported incorrect scratch length");

    let real_signal = random_real_signal(len);

    let mut complex_signal: Vec<Complex<f32>> = real_signal.iter().map(|&x| Complex::new(x, 0.0)).collect();
    let mut spectrum = vec![Zero::zero(); len];
    let dft = DFT::new(len, false);
    dft.process(&mut complex_signal, &mut spectrum);

    let mut input: Vec<Complex<f32>> = spectrum[..len / 2 + 1].to_vec();
    let mut output = vec![0f32; len];
    let mut scratch = vec![Zero::zero(); fft.scratch_len()];
    fft.process(&mut input, &mut output, &mut scratch);

    // the unnormalized round trip scales by len
    let expected: Vec<f32> = real_signal.iter().map(|&x| x * len as f32).collect();
    assert!(compare_real_vectors(&expected, &output), "process() failed, length = {}", len);
}

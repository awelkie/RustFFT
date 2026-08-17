use num_traits::{FromPrimitive, Signed};

/// Generic floating point number, implemented for f32 and f64
pub trait FFTnum: Copy + FromPrimitive + Signed + Sync + Send + 'static {}

impl FFTnum for f32 {}
impl FFTnum for f64 {}


#[inline(always)]
pub fn verify_length<T>(input: &[T], output: &[T], expected: usize) {
	assert_eq!(input.len(), expected, "Input is the wrong length. Expected {}, got {}", expected, input.len());
	assert_eq!(output.len(), expected, "Output is the wrong length. Expected {}, got {}", expected, output.len());
}


#[inline(always)]
pub fn verify_length_divisible<T>(input: &[T], output: &[T], expected: usize) {
	assert_eq!(input.len() % expected, 0, "Input is the wrong length. Expected multiple of {}, got {}", expected, input.len());
	assert_eq!(input.len(), output.len(), "Input and output must have the same length. Expected {}, got {}", input.len(), output.len());
}

#[inline(always)]
pub fn verify_length_real_to_complex<T, U>(input: &[T], output: &[U], scratch: &[U], len: usize) {
	assert_eq!(input.len(), len, "Input is the wrong length. Expected {}, got {}", len, input.len());
	assert_eq!(output.len(), len / 2 + 1, "Output is the wrong length. Expected {}, got {}", len / 2 + 1, output.len());
	assert_eq!(scratch.len(), len / 2, "Scratch is the wrong length. Expected {}, got {}", len / 2, scratch.len());
}

#[inline(always)]
pub fn verify_length_complex_to_real<T, U>(input: &[T], output: &[U], scratch: &[T], len: usize) {
	assert_eq!(input.len(), len / 2 + 1, "Input is the wrong length. Expected {}, got {}", len / 2 + 1, input.len());
	assert_eq!(output.len(), len, "Output is the wrong length. Expected {}, got {}", len, output.len());
	assert_eq!(scratch.len(), len / 2, "Scratch is the wrong length. Expected {}, got {}", len / 2, scratch.len());
}

//! Scalar types of the loss. `Real` plays the part of the C++ template parameter `T`:
//! `f64` for a cost-only evaluation, `Dual` (the form of `ceres::Jet<double, 12>`) for Jacobians.
//! Every operation of `Dual` uses the formula and the order of ceres 2.2 `jet.h`.

use std::ops::{Add, Div, Mul, Neg, Sub};

pub const N: usize = 12;

pub trait Real:
    Copy + Add<Output = Self> + Sub<Output = Self> + Mul<Output = Self> + Div<Output = Self> + Neg<Output = Self>
{
    fn c(v: f64) -> Self;
    fn a(self) -> f64;
    fn sqrt(self) -> Self;
    fn abs(self) -> Self;
}

impl Real for f64 {
    #[inline]
    fn c(v: f64) -> Self {
        v
    }
    #[inline]
    fn a(self) -> f64 {
        self
    }
    #[inline]
    fn sqrt(self) -> Self {
        f64::sqrt(self)
    }
    #[inline]
    fn abs(self) -> Self {
        f64::abs(self)
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Dual {
    pub a: f64,
    pub v: [f64; N],
}

impl Dual {
    /// The k-th input variable: value `a`, derivative 1 in direction k.
    #[inline]
    pub fn var(a: f64, k: usize) -> Self {
        let mut v = [0.0; N];
        v[k] = 1.0;
        Dual { a, v }
    }
}

impl Real for Dual {
    #[inline]
    fn c(v: f64) -> Self {
        Dual { a: v, v: [0.0; N] }
    }
    #[inline]
    fn a(self) -> f64 {
        self.a
    }
    #[inline]
    fn sqrt(self) -> Self {
        let tmp = self.a.sqrt();
        let two_a_inverse = 1.0 / (2.0 * tmp);
        let mut v = [0.0; N];
        for i in 0..N {
            v[i] = self.v[i] * two_a_inverse;
        }
        Dual { a: tmp, v }
    }
    #[inline]
    fn abs(self) -> Self {
        let s = 1.0f64.copysign(self.a);
        let mut v = [0.0; N];
        for i in 0..N {
            v[i] = s * self.v[i];
        }
        Dual { a: self.a.abs(), v }
    }
}

impl Add for Dual {
    type Output = Dual;
    #[inline]
    fn add(self, g: Dual) -> Dual {
        let mut v = [0.0; N];
        for i in 0..N {
            v[i] = self.v[i] + g.v[i];
        }
        Dual { a: self.a + g.a, v }
    }
}

impl Sub for Dual {
    type Output = Dual;
    #[inline]
    fn sub(self, g: Dual) -> Dual {
        let mut v = [0.0; N];
        for i in 0..N {
            v[i] = self.v[i] - g.v[i];
        }
        Dual { a: self.a - g.a, v }
    }
}

impl Neg for Dual {
    type Output = Dual;
    #[inline]
    fn neg(self) -> Dual {
        let mut v = [0.0; N];
        for i in 0..N {
            v[i] = -self.v[i];
        }
        Dual { a: -self.a, v }
    }
}

impl Mul for Dual {
    type Output = Dual;
    #[inline]
    fn mul(self, g: Dual) -> Dual {
        let mut v = [0.0; N];
        for i in 0..N {
            v[i] = self.a * g.v[i] + self.v[i] * g.a;
        }
        Dual { a: self.a * g.a, v }
    }
}

impl Div for Dual {
    type Output = Dual;
    #[inline]
    fn div(self, g: Dual) -> Dual {
        let g_a_inverse = 1.0 / g.a;
        let f_a_by_g_a = self.a * g_a_inverse;
        let mut v = [0.0; N];
        for i in 0..N {
            v[i] = (self.v[i] - f_a_by_g_a * g.v[i]) * g_a_inverse;
        }
        Dual { a: f_a_by_g_a, v }
    }
}

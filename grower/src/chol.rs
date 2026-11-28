//! Cholesky factorisation of a symmetric positive definite matrix stored by its envelope: row `i` holds the columns
//! `first[i] ..= i`. The unknowns of a local solve are ordered row by row over the grid, so the envelope is narrow.

pub struct Envelope {
    pub n: usize,
    pub first: Vec<usize>,
    pub start: Vec<usize>,
    pub a: Vec<f64>,
}

impl Envelope {
    pub fn new(first: Vec<usize>) -> Envelope {
        let n = first.len();
        let mut start = Vec::with_capacity(n + 1);
        let mut total = 0;
        for i in 0..n {
            start.push(total);
            total += i - first[i] + 1;
        }
        start.push(total);
        Envelope { n, first, start, a: vec![0.0; total] }
    }
    #[inline]
    pub fn at(&mut self, i: usize, j: usize) -> &mut f64 {
        debug_assert!(j <= i && j >= self.first[i]);
        let k = self.start[i] + (j - self.first[i]);
        &mut self.a[k]
    }
    #[inline]
    fn row(&self, i: usize) -> &[f64] {
        &self.a[self.start[i]..self.start[i + 1]]
    }
    /// In place: A = L Lᵀ. Returns false when the matrix is not positive definite.
    pub fn factor(&mut self) -> bool {
        for i in 0..self.n {
            let fi = self.first[i];
            for j in fi..=i {
                let fj = self.first[j];
                let k0 = fi.max(fj);
                let mut s = self.a[self.start[i] + (j - fi)];
                {
                    let ri = &self.a[self.start[i] + (k0 - fi)..self.start[i] + (j - fi)];
                    let rj = &self.a[self.start[j] + (k0 - fj)..self.start[j] + (j - fj)];
                    for k in 0..ri.len() {
                        s -= ri[k] * rj[k];
                    }
                }
                if j < i {
                    let d = self.a[self.start[j] + (j - fj)];
                    self.a[self.start[i] + (j - fi)] = s / d;
                } else {
                    if !(s > 0.0) || !s.is_finite() {
                        return false;
                    }
                    self.a[self.start[i] + (j - fi)] = s.sqrt();
                }
            }
        }
        true
    }
    /// Solves L Lᵀ x = b in place.
    pub fn solve(&self, b: &mut [f64]) {
        for i in 0..self.n {
            let fi = self.first[i];
            let row = self.row(i);
            let mut s = b[i];
            for (k, j) in (fi..i).enumerate() {
                s -= row[k] * b[j];
            }
            b[i] = s / row[i - fi];
        }
        for i in (0..self.n).rev() {
            let fi = self.first[i];
            let row = self.row(i);
            let x = b[i] / row[i - fi];
            b[i] = x;
            for (k, j) in (fi..i).enumerate() {
                b[j] -= row[k] * x;
            }
        }
    }
}

//! Target-portable parallelism shim: uses `rayon` on native targets and zero-cost
//! sequential execution on `wasm32`.

#[cfg(not(target_arch = "wasm32"))]
pub use rayon::join;
#[cfg(not(target_arch = "wasm32"))]
pub use rayon::prelude::*;

#[cfg(target_arch = "wasm32")]
#[inline]
pub fn join<A, B, RA, RB>(oper_a: A, oper_b: B) -> (RA, RB)
where
    A: FnOnce() -> RA,
    B: FnOnce() -> RB,
{
    (oper_a(), oper_b())
}

#[cfg(target_arch = "wasm32")]
pub trait ParSliceExt<T> {
    fn par_iter(&self) -> std::slice::Iter<'_, T>;
}

#[cfg(target_arch = "wasm32")]
impl<T> ParSliceExt<T> for [T] {
    #[inline]
    fn par_iter(&self) -> std::slice::Iter<'_, T> {
        self.iter()
    }
}

#[cfg(target_arch = "wasm32")]
impl<T> ParSliceExt<T> for Vec<T> {
    #[inline]
    fn par_iter(&self) -> std::slice::Iter<'_, T> {
        self.iter()
    }
}

#[cfg(target_arch = "wasm32")]
pub trait IntoParIterExt: IntoIterator + Sized {
    fn into_par_iter(self) -> Self::IntoIter;
}

#[cfg(target_arch = "wasm32")]
impl<T> IntoParIterExt for Vec<T> {
    #[inline]
    fn into_par_iter(self) -> std::vec::IntoIter<T> {
        self.into_iter()
    }
}
